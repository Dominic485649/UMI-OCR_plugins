"""从已核验的固定输入生成 PaddleVL 的独立适配器与本地运行包，不写入安装目录。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT.with_name('Umi-OCR')
PLUGIN = 'win32_PaddleOCRVL_1_6'
SOURCE = ROOT / PLUGIN
REL = Path('UmiOCR-data/plugins') / PLUGIN
WINML_REL = Path('UmiOCR-data/plugins/win32_PaddleOCRv6_WinML')
VERSION = '3.2.0'
CODE = {'__init__.py', 'api.py', 'asset_paths.py', 'budgets.py', 'checks.py', 'cuda_runtime_check.py',
        'health.py', 'i18n.csv', 'ocr_api.py', 'page.py', 'runtime.py', 'runtime_archive_bootstrap.py',
        'service.py', 'StructuredDocument.qml', 'winml_engine.py', 'winml_job.py', 'winml_layout.py',
        'winml_runtime.py', 'worker.py'}


def module(name):
    spec = importlib.util.spec_from_file_location('_umi_' + name, SOURCE / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def plain(path):
    path = Path(path).absolute()
    if '..' in path.parts or str(path).startswith('\\\\'):
        raise ValueError(f'不接受网络目录或越界路径：{path}')
    for p in (path, *path.parents):
        try:
            info = p.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError(f'拒绝通过重解析路径构建：{p}')
    return path


def record(path):
    path = plain(path)
    if not path.is_file():
        raise ValueError(f'缺少封存输入：{path}')
    with path.open('rb') as stream:
        return {'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(stream, 'sha256').hexdigest()}


def read_json(path, max_bytes=4 * 1024**2):
    with plain(path).open('rb') as stream:
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f'构建输入清单过大：{path.name}')
    return json.loads(raw)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode('utf-8')


def inside(path):
    return path.is_relative_to(ROOT) or path.is_relative_to(HOST)


def removed_package(name):
    name = name.casefold()
    return (name in {'nvidia', 'paddle', 'paddleocr', 'paddle.libs'} or name.startswith(('paddleocr-', 'paddlepaddle_', 'paddlepaddle-', 'nvidia_')))


def paths_from_legacy(seed, lock_sha, runtime):
    original = seed / 'runtime.lock.json'
    if record(original)['sha256'] != lock_sha:
        raise ValueError('旧包运行锁与已核对的固定输入不符。')
    if read_json(seed / 'umi-plugin.json')['id'] != PLUGIN or seed.name != PLUGIN:
        raise ValueError('只接受固定旧 PaddleVL 同组件闭包作种子。')
    originals, names = {}, set()
    for row in read_json(original)['files']:
        raw = row['path']
        p = PurePosixPath(raw)
        if p.as_posix() != raw or p.is_absolute() or '..' in p.parts or '\\' in raw or ':' in raw:
            raise ValueError('旧包运行锁含越界目录。')
        if len(p.parts) > 1 and p.parts[0] == 'vendor' and removed_package(p.parts[1]):
            continue
        if raw == '.runtime-archive-candidate.json' and not (seed / p).exists():
            # 固定安装不需要构建期完成标记；实际 vendor.zip 及其声明仍逐项确认。
            continue
        if (raw in runtime.SINGLE_FILES or raw.startswith(('vendor/', 'resources/llama.cpp/'))):
            info = record(seed / p)
            if info['sha256'] != row['sha256'] or raw.casefold() in names:
                raise ValueError(f'旧包中的复用文件与运行锁不符：{raw}')
            names.add(raw.casefold())
            originals[raw] = (seed / p, info)
    if not runtime.ARCHIVE_FILES <= set(originals):
        raise ValueError('当前构建只接受已封存的旧版 Python 容器。')
    with zipfile.ZipFile(seed / 'vendor.zip') as archive:
        if any(removed_package(name.split('/')[0]) for name in archive.namelist()):
            raise ValueError('旧 Python 容器仍含 Paddle 或 NVIDIA 模块。')
    if not any(path.startswith('vendor/paddlex/') for path in originals):
        raise ValueError('缺少保留版面后处理及文档重组的锁定 PaddleX。')
    return originals


def new_manifest(runtime_sha, layout):
    manifest = read_json(SOURCE / 'umi-plugin.json')
    runtime = manifest['runtime']
    if ((ROOT / 'VERSION').read_text(encoding='utf-8').strip() != VERSION
            or manifest['id'] != PLUGIN or manifest['version'] != VERSION or manifest['host_api'] != '>=2.10,<3.0'
            or runtime.get('vl_pipeline') != 'winml-ort-v1' or runtime.get('closure_lock') != 'winml-runtime.json'
            or runtime.get('winml_bundle_sha256') != runtime_sha or 'shared_runtime' in runtime):
        raise ValueError('PaddleVL 版本、清单或运行包绑定不匹配。')
    files = manifest['model_downloads']['paddlevl-layout']['files']
    if files != [{'name': f'{layout.ROLE}/inference.onnx',
                  'url': f'https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_onnx/resolve/{layout.LAYOUT_REVISION}/inference.onnx',
                  'bytes': layout.LAYOUT_BYTES, 'sha256': layout.LAYOUT_SHA256}]:
        raise ValueError('版面模型下载声明与锁定输入不一致。')
    return manifest


def seal_adapter(archive, winml, output, allocated):
    """以已验 3.2.0 运行归档为独立输入，不读取旧安装、旧 Paddle 或其锁。"""
    archive, winml, output = map(plain, (archive, winml, output))
    output.relative_to(ROOT / 'build/staging')
    winml.relative_to(HOST / 'build/staging')
    if (output.exists() or not output.parent.is_dir() or not 0 < allocated < 300 * 1024**3 - 16 * 1024**2
            or shutil.disk_usage(output.parent).free < 10 * 1024**3 + 16 * 1024**2):
        raise ValueError('请提供全新适配器暂存目录及有效容量上界。')
    if not inside(archive) or archive.suffixes[-2:] != ['.tar', '.xz']:
        raise ValueError('运行包必须是双仓内的 3.2.0 封存归档。')
    lock = read_json(ROOT / 'tools/winml-paddlevl-runtime.lock.json')
    expected = {name: lock[name] for name in ('bytes', 'sha256')}
    if lock.get('version') != VERSION or record(archive) != expected:
        raise ValueError('只复用逐字节匹配的 3.2.0 WinML 运行包。')
    runtime = module('winml_runtime')
    manifest = new_manifest(lock['inventorySha256'], module('winml_layout'))
    root_member = (REL / runtime.INVENTORY).as_posix()
    metadata = {}
    with tarfile.open(archive, 'r|xz') as bundle:
        for member in bundle:
            if member.name not in (root_member, 'VERSION'):
                continue
            if not member.isfile() or member.name in metadata or not 0 < member.size <= 8 * 1024**2:
                raise ValueError('运行归档的绑定声明无效。')
            metadata[member.name] = bundle.extractfile(member).read()
            if len(metadata) == 2:
                break
    if (set(metadata) != {root_member, 'VERSION'} or metadata['VERSION'].decode('utf-8').strip() != VERSION
            or hashlib.sha256(metadata[root_member]).hexdigest() != lock['inventorySha256']):
        raise ValueError('归档版本或运行清单与当前适配器不符。')
    native = json.loads(metadata[root_member])['files']
    pp_manifest = read_json(winml / 'winml-candidate.json')
    if pp_manifest.get('version') != VERSION or pp_manifest.get('public_release_allowed') is not False:
        raise ValueError('须使用同版的 PP-OCR WinML 本地候选。')
    adapter = output / 'adapter' / REL
    client = winml / WINML_REL / 'native_runtime.py'
    for name in sorted(runtime.NATIVE_FILES):
        relative = WINML_REL / 'runtime' / name
        facts = record(winml / relative)
        if facts != pp_manifest['files'][relative.as_posix()] or facts != native[f'{runtime.NATIVE_DIR}/{name}']:
            raise ValueError(f'运行包与已封存原生载荷不匹配：{name}')
    code = {name: (SOURCE / name, record(SOURCE / name)) for name in CODE}
    client_facts = record(client)
    if pp_manifest['files'][(WINML_REL / 'native_runtime.py').as_posix()] != client_facts:
        raise ValueError('IPC 客户端与封存清单不一致。')
    code['winml_native.py'] = client, client_facts
    output.mkdir()
    copy_verified(code, adapter)
    (adapter / 'umi-plugin.json').write_bytes(json_bytes(manifest))
    (output / 'adapter/VERSION').write_text(VERSION + '\n', encoding='utf-8')
    copy_verified({'COPYING': (ROOT / 'COPYING', record(ROOT / 'COPYING'))}, output / 'adapter')
    receipt = {'format': 'umi-vl-winml-adapter-seal-v2', 'pluginVersion': VERSION,
               'runtimeArchive': {'path': str(archive), **expected}, 'runtimeSha256': lock['inventorySha256'],
               'winmlCandidateSha256': record(winml / 'winml-candidate.json')['sha256'],
               'adapterFiles': {name: row[1] for name, row in code.items()},
               'adapterManifest': record(adapter / 'umi-plugin.json'), 'public_release_allowed': False}
    (output / 'projection.json').write_bytes(json_bytes(receipt))
    print(json.dumps({key: value for key, value in receipt.items() if key != 'adapterFiles'}, ensure_ascii=False))


def audit_adapter(staging):
    """核对新适配器和独立运行归档，不启动或重新评价上游。"""
    staging = plain(staging)
    staging.relative_to(ROOT / 'build/staging')
    receipt_path = plain(staging / 'projection.json')
    proof = read_json(receipt_path)
    lock = read_json(ROOT / 'tools/winml-paddlevl-runtime.lock.json')
    if (proof.get('format') != 'umi-vl-winml-adapter-seal-v2' or proof.get('pluginVersion') != VERSION
            or lock.get('format') != 'umi-vl-winml-runtime-archive-v1' or lock.get('version') != VERSION
            or proof.get('runtimeSha256') != lock['inventorySha256'] or proof.get('public_release_allowed') is not False):
        raise ValueError('不是 3.2.0 独立 PaddleVL 适配器回执。')
    row = proof['runtimeArchive']
    archive = plain(Path(row['path']))
    expected = {key: lock[key] for key in ('bytes', 'sha256')}
    if not inside(archive) or {key: row[key] for key in expected} != expected or record(archive) != expected:
        raise ValueError('PaddleVL 适配器引用的不是封存运行归档。')
    adapter = plain(staging / 'adapter' / REL)
    manifest = adapter / 'umi-plugin.json'
    source_config = new_manifest(lock['inventorySha256'], module('winml_layout'))
    files = proof['adapterFiles']
    if (set(files) != CODE | {'winml_native.py'}
            or {path.name for path in adapter.iterdir()} != set(files) | {'umi-plugin.json'}
            or proof['adapterManifest'] != record(manifest) or manifest.read_bytes() != json_bytes(source_config)
            or any(record(adapter / name) != info for name, info in files.items())
            or any(files[name] != record(SOURCE / name) for name in CODE)
            or files['winml_native.py'] != record(HOST / WINML_REL / 'native_runtime.py')
            or (staging / 'adapter/VERSION').read_text(encoding='utf-8').strip() != VERSION
            or record(staging / 'adapter/COPYING') != record(ROOT / 'COPYING')):
        raise ValueError('实际适配器含未声明文件，或与本次源码不一致。')
    return {'artifact_kind': 'winml-vl', 'version': VERSION, 'capsuleVerified': True,
            'manifestSha256': proof['adapterManifest']['sha256'], 'projectionSha256': record(receipt_path)['sha256'],
            'runtimeArchive': {'path': str(archive), **expected}, 'runtimeInventorySha256': lock['inventorySha256'],
            'ppocrCandidateSha256': proof['winmlCandidateSha256'], 'current_source_e2e': 'NOT_RUN',
            'public_release_allowed': False, 'public_prerelease_allowed': False}


def copy_verified(rows, destination):
    for name, (source, facts) in sorted(rows.items()):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open('rb') as stream, target.open('xb') as out:
            shutil.copyfileobj(stream, out, 1024**2)
        if record(target) != facts:
            raise ValueError(f'复制后载荷不一致：{name}')


def build(args):
    seed, winml, output = map(plain, (args.legacy, args.winml, args.output))
    output.relative_to(ROOT / 'build/staging')
    finishing = args.finish_projection
    if (not inside(seed) or not winml.is_relative_to(HOST / 'build/staging') or not output.parent.is_dir()
            or output.exists() != finishing or finishing and (not output.is_dir()
                or set(path.name for path in output.iterdir()) != {'adapter', 'runtime'})):
        raise ValueError('请使用全新暂存目录，或明确指定本次只差封存声明的未完成投影。')
    if not 0 < args.allocated < 300 * 1024**3:
        raise ValueError('须提供本阶段开始前实测用量加未核算写入的保守上界。')
    runtime = module('winml_runtime')
    layout = module('winml_layout')
    native = read_json(HOST / 'build/winml-runtime-windows-x64.lock.json')
    winml_inventory = winml / 'winml-candidate.json'
    inventory = read_json(winml_inventory)
    if record(winml_inventory)['sha256'] != args.winml_sha256 or inventory.get('public_release_allowed') is not False:
        raise ValueError('WinML 原生输入必须与本轮已核对的本地候选绑定。')
    records = paths_from_legacy(seed, args.legacy_sha256, runtime)
    for name in runtime.NATIVE_FILES:
        relative = f'{WINML_REL.as_posix()}/runtime/{name}'
        src = winml / relative
        facts = record(src)
        if inventory['files'][relative] != facts or name != runtime.WORKER and native['runtimeFiles'][name] != facts:
            raise ValueError(f'Windows ML DLL 或已封存 worker 被更改：{name}')
        records[f'{runtime.NATIVE_DIR}/{name}'] = (src, facts)
    total = sum(item['bytes'] for _, item in records.values())
    reserve = 32 * 1024**2 + 4096 * len(records)
    new_bytes = reserve + (0 if finishing else total)
    if (total > runtime.MAX_BYTES or args.allocated + new_bytes >= 300 * 1024**3
            or shutil.disk_usage(output.parent).free - new_bytes < 10 * 1024**3):
        raise RuntimeError('PaddleVL 运行包超过双仓容量或 D 盘保留预算。')
    adapter_root, runtime_root = output / 'adapter', output / 'runtime'
    adapter, payload = adapter_root / REL, runtime_root / REL
    lock_bytes = json_bytes({'format': 'umi-vl-winml-runtime-v1', 'pluginVersion': VERSION,
                            'abi': 'cp313-win_amd64', 'winml': native['version'], 'onnxRuntime': '1.28.3',
                            'files': {name: facts for name, (_, facts) in records.items()}})
    runtime_sha = hashlib.sha256(lock_bytes).hexdigest()
    manifest = new_manifest(runtime_sha, layout)
    adapter_files = {name: (SOURCE / name, record(SOURCE / name)) for name in CODE}
    client = winml / WINML_REL / 'native_runtime.py'
    client_facts = record(client)
    if inventory['files'][f'{WINML_REL.as_posix()}/native_runtime.py'] != client_facts:
        raise ValueError('原生 IPC 对应源码不匹配。')
    adapter_files['winml_native.py'] = client, client_facts
    if finishing:
        if ({path.name for path in adapter.iterdir()} != set(adapter_files)
                or any(record(adapter / name) != facts for name, (_, facts) in adapter_files.items())):
            raise ValueError('未完成投影的适配器代码与本次输入不一致，不续写。')
        # 重新核对完整运行包，不复用上次执行的验收状态。
        runtime.read_runtime(payload, manifest)
    else:
        output.mkdir()
        copy_verified(records, payload)
        with (payload / runtime.INVENTORY).open('xb') as stream:
            stream.write(lock_bytes)
        copy_verified(adapter_files, adapter)
    with (adapter / 'umi-plugin.json').open('xb') as stream:
        stream.write(json_bytes(manifest))
    (adapter_root / 'VERSION').write_text(VERSION + '\n', encoding='utf-8')
    (adapter_root / 'COPYING').write_bytes((ROOT / 'COPYING').read_bytes())
    (runtime_root / 'VERSION').write_text(VERSION + '\n', encoding='utf-8')
    licenses = {}
    for name in ('COPYING', 'LICENSE', 'SOURCE.txt', 'THIRD_PARTY_NOTICES.txt'):
        file = seed / name
        if file.is_file():
            licenses[f'PaddleVL-legacy-notices/{name}'] = (file, record(file))
    for name in ('WindowsML-LICENSE', 'WindowsML-ThirdPartyNotices'):
        file = winml / 'LICENSES' / name
        facts = record(file)
        if facts != inventory['files'][f'LICENSES/{name}']:
            raise ValueError('Windows ML 原始许可发生变化。')
        licenses[name] = (file, facts)
    copy_verified(licenses, runtime_root / 'LICENSES')
    receipt = {'format': 'umi-vl-winml-local-candidate-v1', 'pluginVersion': VERSION, 'runtimeSha256': runtime_sha,
               'legacySeedRuntimeLockSha256': args.legacy_sha256, 'winmlCandidateSha256': args.winml_sha256,
               'runtimeFileBytes': total, 'runtimeFileCount': len(records), 'cpu_gpu_document': 'NOT_RUN',
               'runtimeSourceDelivery': 'REVIEW_PENDING', 'reinstall': 'NOT_RUN', 'public_release_allowed': False,
               'adapterFiles': {name: facts for name, (_, facts) in adapter_files.items()},
               'adapterManifest': record(adapter / 'umi-plugin.json')}
    runtime.read_runtime(payload, manifest)
    (output / 'projection.json').write_bytes(json_bytes(receipt))
    print(json.dumps({key: value for key, value in receipt.items() if key != 'adapterFiles'}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    seed = parser.add_mutually_exclusive_group(required=True)
    seed.add_argument('--runtime-archive', type=Path, help='本版独立封存的 WinML 运行归档')
    seed.add_argument('--legacy', type=Path, help='仅用于历史投影复现，不是 3.2.0 默认构建')
    for name in ('winml', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    for name in ('legacy-sha256', 'winml-sha256'):
        parser.add_argument('--' + name)
    parser.add_argument('--allocated', type=int, required=True)
    parser.add_argument('--finish-projection', action='store_true', help='仅补齐已按同一锁重验的未完成投影')
    args = parser.parse_args()
    if args.runtime_archive:
        if args.legacy_sha256 or args.winml_sha256 or args.finish_projection:
            parser.error('现行归档绑定不接受历史投影选项。')
        seal_adapter(args.runtime_archive, args.winml, args.output, args.allocated)
    else:
        if any(not re.fullmatch(r'[0-9a-f]{64}', value or '') for value in (args.legacy_sha256, args.winml_sha256)):
            parser.error('历史投影必须提供固定输入的完整小写 SHA-256')
        build(args)

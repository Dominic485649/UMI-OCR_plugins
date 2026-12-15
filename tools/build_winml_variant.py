"""从已核验的固定输入生成 PaddleVL 的独立适配器与本地运行包，不写入安装目录。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import stat
import tarfile


ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT.with_name('Umi-OCR')
PLUGIN = 'win32_PaddleOCRVL_1_6'
SOURCE = ROOT / PLUGIN
REL = Path('UmiOCR-data/plugins') / PLUGIN
WINML_REL = Path('UmiOCR-data/plugins/win32_PaddleOCRv6_WinML')
VERSION = '3.2.0'
CODE = {'__init__.py', 'api.py', 'asset_paths.py', 'budgets.py', 'checks.py', 'cuda_runtime_check.py', 'document_export.py',
        'health.py', 'i18n.csv', 'ocr_api.py', 'page.py', 'process_log.py', 'runtime.py', 'runtime_archive_bootstrap.py',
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





if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime-archive', 'winml', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--allocated', type=int, required=True)
    args = parser.parse_args()
    seal_adapter(args.runtime_archive, args.winml, args.output, args.allocated)

"""Import a SHA-reviewed external Windows llama runtime and its separately attested source; never compile it."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inspect_external_llama as inspection
from project_llama_source_delivery import files, plain, read_json, sha, write_new

bundle = inspection.bundle
FORMAT = 'umi-external-llama-input-v2'
# 精简的是分发二进制；不因此推定工具链或编入代码的许可不再适用。
LLAMA_LICENSES = frozenset(bundle.LICENSE_FILES)
INDEX = 'external-llama-input.json'
MANIFEST = 'runtime-manifest.json'
PLUGIN = 'win32_PaddleOCRVL_1_6'
REQUIRED_BUILD_OPTIONS = {'CMAKE_BUILD_TYPE': 'Release', 'GGML_NATIVE': 'OFF', 'GGML_CUDA': 'ON',
                          'GGML_BACKEND_DL': 'OFF', 'BUILD_SHARED_LIBS': 'ON', 'LLAMA_BUILD_SERVER': 'ON'}
SHA = re.compile('[0-9a-f]{64}')


def verify_rows(root, entries, *, ignored=()):
    if not isinstance(entries, dict) or not 1 <= len(entries) <= 256:
        raise ValueError('外部 llama 清单缺失、重复或超过预算')
    actual = files(root)
    if set(actual) - set(ignored) != set(entries):
        raise ValueError('外部 llama 文件清单出现额外或缺失成员')
    for name, entry in entries.items():
        path = actual[bundle.safe_relative(name)]
        if (not isinstance(entry, dict) or set(entry) != {'size', 'sha256'} or type(entry['size']) is not int
                or not 0 < entry['size'] <= 2 * 1024**3 or path.stat().st_size != entry['size']
                or not SHA.fullmatch(entry['sha256']) or sha(path) != entry['sha256']):
            raise ValueError('外部 llama 字节身份不符：' + name)


def verify_source_archive(path):
    seen, total = set(), 0
    with tarfile.open(path, mode='r:') as archive:
        for item in archive:
            name = bundle.safe_relative(item.name.rstrip('/'))
            total += item.size
            if (len(seen) >= 100000 or total > 512 * 1024**2 or name.casefold() in seen
                    or not (item.isfile() or item.isdir()) or name.lower().endswith(('.gguf', '.mmproj'))):
                raise ValueError('外部 llama 对应源码出现链接、模型、路径别名或超预算')
            seen.add(name.casefold())
    if not {'license', 'cmakelists.txt', 'ggml/include/ggml.h', 'tools/mtmd/mtmd.cpp'} <= seen:
        raise ValueError('外部 llama 源归档缺少构建和多模态源码入口')


def native_imports(runtime, native):
    graph = {name: bundle.pe_imports(runtime / name) for name in sorted(native)}
    seen, external = set(), set()
    pending = ['llama-server.exe']
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for dependency in graph[name]:
            if dependency in graph:
                pending.append(dependency)
            elif dependency in inspection.EXTERNAL_DLLS:
                external.add(dependency)
            elif not bundle.is_system(dependency):
                raise ValueError(f'PE 闭包含未知外部依赖：{name} -> {dependency}')
    if seen != native.keys():
        raise ValueError('PE 闭包含未被 llama-server 使用的二进制')
    return graph, sorted(external)


def verify_pair(runtime, source, index, expected_sha):
    index_raw, note = read_json(index)
    if (not SHA.fullmatch(expected_sha) or hashlib.sha256(index_raw).hexdigest() != expected_sha
            or set(note) != {'format', 'runtimeManifestSha256', 'sourceFiles'} or note['format'] != FORMAT):
        raise ValueError('必须提供审阅过的外部输入索引 SHA-256')
    run_raw, manifest = read_json(runtime / MANIFEST)
    if (manifest.get('schemaVersion') != 2 or hashlib.sha256(run_raw).hexdigest() != note['runtimeManifestSha256']
            or set(manifest) != {'schemaVersion', 'identity', 'files', 'externalDependencies'}):
        raise ValueError('外部运行清单与索引不符')
    identity = manifest['identity']
    commit = identity.get('commit', '')
    if (not re.fullmatch('[0-9a-f]{40}', commit) or not re.fullmatch(r'13\.\d+\.\d+', identity.get('cudaToolkit', ''))
            or any(identity.get('buildOptions', {}).get(key) != value for key, value in REQUIRED_BUILD_OPTIONS.items())):
        raise ValueError('外部源码与 CMake/CUDA 构建身份未通过约束')
    native = {}
    license_paths = set()
    rows = {}
    for info in manifest['files']:
        name = bundle.safe_relative(info['path'])
        if name.casefold() in {key.casefold() for key in rows} or set(info) != {'path', 'size', 'sha256'}:
            raise ValueError('外部运行清单有重复或未知条目')
        if '/' not in name and name.casefold().endswith(('.dll', '.exe')):
            native[name] = info['sha256']
        elif name.startswith('LICENSES/') and len(Path(name).parts) == 2 and Path(name).suffix.lower() in {'.txt', '.md', '.html', '.docx'}:
            license_paths.add(name)
        else:
            raise ValueError('外部运行目录只能有二进制和原许可：' + name)
        rows[name] = {key: info[key] for key in ('size', 'sha256')}
    if native.keys() != inspection.LLAMA_BINARIES:
        raise ValueError('外部运行时的二进制必须恰好为 llama.cpp 本体，不可附带 VC++、cuBLAS 或其它运行库')
    if not LLAMA_LICENSES <= license_paths:
        raise ValueError('外部运行时缺少原许可证')
    archive_name = f'llama.cpp-{commit}-runtime-source.tar'
    source_rows = note['sourceFiles']
    misc = {'build-provenance.json', 'original-build-result.json', 'CMakeCache.txt', 'build.ninja', 'provider-inspection.json'}
    if set(source_rows) != misc | {archive_name}:
        raise ValueError('外部来源缺少原始构建与实际机器码证明，不接纳仅有二进制的目录')
    verify_rows(runtime, rows, ignored={MANIFEST})
    verify_rows(source, source_rows, ignored={INDEX} if index.parent == source else ())
    _, proof = read_json(source / 'build-provenance.json')
    _, result = read_json(source / 'original-build-result.json')
    if (proof.get('status') != 'EXTERNAL_BUILD_PROVENANCE_REVIEWED'
            or proof.get('trackSourceCleanAtBuild') is not True
            or any(proof.get(key) != identity[key] for key in ('commit', 'cudaToolkit', 'buildOptions'))
            or proof.get('sourceArchiveSha256') != source_rows[archive_name]['sha256']
            or proof.get('nativeSha256') != native or result.get('exitCode') != 0
            or result.get('target') != 'llama-server' or result.get('commit') != commit):
        raise ValueError('外部成品、对应源码与原始成功构建记录不一致')
    verify_source_archive(source / archive_name)
    graph, external = native_imports(runtime, native)
    _, probe = read_json(source / 'provider-inspection.json')
    actual, observed = probe.get('actualProvider', {}), probe.get('binaryRows', {})
    if (manifest['externalDependencies'] != external or probe.get('status') != 'STATIC_PROBE_ONLY'
            or probe.get('observedHead') != commit or probe.get('missingPrivateImports') != external
            or probe.get('outsideServerImportGraph') != [] or probe.get('importGraph') != graph
            or set(observed) != native.keys()
            or any(observed[name].get('sha256') != digest or observed[name].get('bytes') != rows[name]['size']
                   for name, digest in native.items())
            or actual.get('sha256') != native['ggml-cuda.dll']):
        raise ValueError('PE 闭包、外部依赖声明或 CUDA 实际机器码检查与成品不符')
    for names in (actual.get('cubins'), actual.get('ptx')):
        if (not isinstance(names, dict) or len(names) > 64
                or any(not re.fullmatch(r'\d{2,4}[af]?', key) or type(value) is not int or value < 1 for key, value in names.items())):
            raise ValueError('无效的外部实际 GPU 目标记录')
    cubins, ptx = actual['cubins'], actual['ptx']
    if any(not inspection.proven(cap, cubins, ptx) for cap in inspection.REQUIRED_ORDINARY):
        raise ValueError('外部 llama 没有普通档所需的 Turing/Ampere/Ada 代码覆盖')
    if not inspection.proven(120, cubins, ptx) and '120a' not in cubins:
        raise ValueError('外部 llama 没有已知的 RTX 50 目标；实际可用性还需 GPU 验收')
    if not set(map(str, inspection.REQUIRED_ORDINARY)) <= set(identity.get('architectures', ())):
        raise ValueError('交付清单与已验证常规算力覆盖不一致')
    return index_raw, note, manifest


def install(root, stage, project, expected_sha, *, verify=False):
    root, stage, project = map(plain, (root, stage, project))
    base = project / 'build/staging'
    if not stage.is_relative_to(base) or stage == base or stage.is_relative_to(root) or root.is_relative_to(stage):
        raise ValueError('外部输入必须与独立插件暂存分离')
    runtime = plain(stage / 'UmiOCR-data/plugins' / PLUGIN / 'resources/llama.cpp')
    source = plain(stage / 'source/llama-runtime-source')
    if verify:
        return verify_pair(runtime, source, source / INDEX, expected_sha)
    if runtime.exists() or source.exists():
        raise FileExistsError('外部输入复制只允许新 llama 运行和对应源码路径')
    index_raw, note, manifest = verify_pair(root / 'runtime', root / 'source', root / INDEX, expected_sha)
    for origin, target, names in ((root / 'runtime', runtime, [row['path'] for row in manifest['files']] + [MANIFEST]),
                                  (root / 'source', source, note['sourceFiles'])):
        for name in names:
            path = plain(target / name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with plain(origin / name).open('rb') as source_stream, path.open('xb') as target_stream:
                shutil.copyfileobj(source_stream, target_stream, 1024**2)
    write_new(source / INDEX, index_raw)
    return verify_pair(runtime, source, source / INDEX, expected_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--index-sha256', required=True)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    _, _, manifest = install(args.input, args.stage, args.project, args.index_sha256, verify=args.verify)
    print(json.dumps({'status': 'EXTERNAL_LLAMA_BYTES_AND_SOURCE_BOUND', 'identity': manifest['identity'],
                      'externalDependencies': manifest['externalDependencies'],
                      'modelAcceptance': 'NOT_RUN_BY_IMPORTER', 'publicReleaseAuthorized': False}, ensure_ascii=False))


if __name__ == '__main__':
    main()

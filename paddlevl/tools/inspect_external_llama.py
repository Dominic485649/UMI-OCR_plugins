"""只读审查外部 Windows llama.cpp 构建，区分配置、实际代码和尚未执行的模型验收。"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bundle_llama_runtime as bundle

TARGET = re.compile(r'\b(?:compute|sm)_([0-9]{2,4}[af]?)\b')
CONFIG_KEYS = {'CMAKE_BUILD_TYPE', 'CMAKE_CUDA_ARCHITECTURES', 'CMAKE_CUDA_COMPILER', 'CMAKE_GENERATOR',
               'CUDAToolkit_ROOT', 'BUILD_SHARED_LIBS', 'GGML_CUDA', 'GGML_NATIVE', 'GGML_BACKEND_DL',
               'GGML_VULKAN', 'GGML_HIP', 'GGML_SYCL', 'LLAMA_BUILD_SERVER', 'LLAMA_SUBPROCESS'}
LLAMA_BINARIES = {'llama-server.exe', 'llama-server-impl.dll', 'llama-common.dll', 'llama.dll', 'mtmd.dll',
                  'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll'}
# 从实际 PE 导入识别，不将这些库从本机复制到分发包。
EXTERNAL_DLLS = bundle.CUDA_FILES | {'msvcp140.dll', 'vcomp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'}
REQUIRED_ORDINARY = (75, 80, 86, 89)


def capture(argv, env=None, timeout=90):
    result = subprocess.run(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    return result.returncode, result.stdout.decode('utf-8', errors='replace'), result.stderr.decode('utf-8', errors='replace')


def proven(cap, cubins, ptx):
    # 特化 a/f 仅作观察记录，不将其记作整个架构家族的通用覆盖。
    return any(kind.isdigit() and int(kind) // 10 == cap // 10 and int(kind) <= cap for kind in cubins) or any(
        kind.isdigit() and int(kind) <= cap for kind in ptx)


def book(root, build, cuobjdump, redist):
    for path in (root, build, build / 'bin', build / 'CMakeCache.txt'):
        bundle.no_links(path)
    if not build.is_relative_to(root) or build == root:
        raise ValueError('构建根必须位于外部项目内')
    build_bin = build / 'bin'
    git_args = ['git', '--no-optional-locks', '-C', str(root)]
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0')
    result, commit, _ = capture([*git_args, 'rev-parse', 'HEAD'], env)
    if result or not re.fullmatch('[0-9a-f]{40}', commit.strip()):
        raise ValueError('外部 Git 提交不可读')
    result, status, _ = capture([*git_args, 'status', '--porcelain=v1', '--untracked-files=no'], env)
    if result:
        raise ValueError('外部工作树状态不可读')
    cache = build / 'CMakeCache.txt'
    with cache.open('rb') as stream:
        text = stream.read(1024 * 1024 + 1)
    if len(text) > 1024 * 1024:
        raise ValueError('CMake 缓存超出预算')
    config = {}
    for line in text.decode('utf-8-sig').splitlines():
        key, colon, typed = line.partition(':')
        if colon and key in CONFIG_KEYS:
            _, sep, value = typed.partition('=')
            if sep:
                config[key] = value
    seen, missing = {}, []
    for name in sorted(LLAMA_BINARIES):
        path = build_bin / name
        bundle.no_links(path)
        if not path.is_file():
            missing.append(name)
            continue
        item = path.stat()
        seen[name] = {'bytes': item.st_size, 'modifiedNs': item.st_mtime_ns}
    observation = {'status': 'INCOMPLETE_EXTERNAL_BUILD' if missing else 'STATIC_PROBE_ONLY',
                   'observedUtc': datetime.now(timezone.utc).isoformat(), 'sourceRoot': str(root), 'build': str(build),
                   'observedHead': commit.strip(), 'trackedWorktreeClean': not status.strip(),
                   'buildConfigObservedOnly': config, 'buildCacheSha256': bundle.sha256(cache),
                   'expectedNativeFiles': seen, 'missingNativeFiles': missing,
                   'executedExternalServer': False, 'modelInference': 'NOT_RUN', 'publicReleaseAuthorized': False}
    if missing:
        return observation

    # 以单独给出的重分发目录补全可见的 PE 导入，不使用开发机 PATH 搜索 DLL。
    paths = {name: build_bin / name for name in LLAMA_BINARIES}
    for directory in redist:
        bundle.no_links(directory)
        for path in directory.iterdir():
            key = path.name.lower()
            if key not in bundle.CUDA_FILES and not re.fullmatch(r'(?:msvcp140\w*|vcruntime140\w*|vcomp140)\.dll', key):
                continue
            bundle.no_links(path)
            if key in paths or not path.is_file():
                raise ValueError(f'重分发二进制来源重复或无效：{path}')
            paths[key] = path
    graph, unresolved, rows = {}, set(), {}
    pending = ['llama-server.exe']
    while pending:
        key = pending.pop()
        if key in graph or bundle.is_system(key):
            continue
        if key not in paths:
            unresolved.add(key)
            continue
        path = paths[key]
        before = path.stat()
        graph[key] = bundle.pe_imports(path)
        rows[key] = {'path': str(path), 'bytes': before.st_size, 'sha256': bundle.sha256(path)}
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'外部二进制正在变化：{path}')
        pending.extend(graph[key])
    observation.update(binaryRows=rows, importGraph=graph, missingPrivateImports=sorted(unresolved),
                       outsideServerImportGraph=sorted(LLAMA_BINARIES - graph.keys()))
    if not cuobjdump:
        return observation
    provider = paths['ggml-cuda.dll']
    actual = {}
    for option, field in (('--list-elf', 'cubins'), ('--list-ptx', 'ptx')):
        result, out, err = capture([str(cuobjdump), option, str(provider)])
        if result:
            raise ValueError(f'cuobjdump {option} 失败（{result}）：{err[:1000]}')
        actual[field] = dict(sorted(Counter(TARGET.findall(out)).items()))
    provider_digest = bundle.sha256(provider)
    if 'ggml-cuda.dll' in rows and provider_digest != rows['ggml-cuda.dll']['sha256']:
        raise ValueError('架构审查期间 CUDA 提供者发生变化')
    observation['actualProvider'] = {'sha256': provider_digest, **actual}
    observation['ordinaryTargetsWithoutGenericCoverage'] = [cap for cap in REQUIRED_ORDINARY if not proven(cap, actual['cubins'], actual['ptx'])]
    observation['proofLimit'] = '仅静态产物、PE 导入与 GPU 机器码。不能推断原始编译源码、许可、驱动/JIT 或实际推理通过。'
    return observation


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--external-root', type=Path, required=True)
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--cuobjdump', type=Path)
    p.add_argument('--redist', type=Path, action='append', default=[])
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    report = args.report.absolute()
    bundle.no_links(report)
    project = Path(__file__).resolve().parents[1]
    if not report.is_relative_to(project / 'build/audit') or not report.parent.is_dir() or report.exists():
        raise ValueError('只在插件项目 build/audit 的新回执中写入结果')
    result = book(args.external_root.absolute(), args.build.absolute(), args.cuobjdump, args.redist)
    with report.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')
    print(result['status'], 'missing=', ','.join(result['missingNativeFiles']))


if __name__ == '__main__':
    main()

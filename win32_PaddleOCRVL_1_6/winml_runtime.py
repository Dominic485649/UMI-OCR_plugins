"""PaddleVL WinML 本地运行包的绑定；不解析或下载安装任意第三方运行时。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys


def tr(template, **values):
    checks = sys.modules.get(f'{__package__}.checks' if __package__ else 'checks')
    return checks.tr(template, **values) if checks else template.format(**values)


PROFILE = 'winml-ort-v1'
INVENTORY = 'winml-runtime.json'
NATIVE_DIR = 'resources/windowsml'
WORKER = 'UmiOCR-WindowsMLWorker.exe'
NATIVE_FILES = {WORKER, 'DirectML.dll', 'onnxruntime.dll', 'Microsoft.Windows.AI.MachineLearning.dll'}
ARCHIVE_FILES = set()
SINGLE_FILES = ARCHIVE_FILES | {'.runtime-archive-candidate.json'}
RUN_DIRS = ('vendor', 'doc_core', 'models', 'vision', 'resources/llama.cpp', 'resources/doc-postprocess', NATIVE_DIR)
MAX_BYTES = 3 * 1024**3
MAX_FILES = 36_000


def _plain(path):
    for part in (path, *path.parents):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError(tr('运行包不允许符号链接：{name}', name=part.name))
    return path


def projection_files(root):
    root = _plain(Path(root).absolute())
    files = {}
    for name in SINGLE_FILES:
        path = root / name
        if path.exists() or path.is_symlink():
            files[name] = _plain(path)
    if not ARCHIVE_FILES <= set(files):
        raise ValueError(tr('运行包的 Python 容器声明不完整。'))
    pending = [_plain(root / name) for name in RUN_DIRS]
    while pending:
        for path in pending.pop().iterdir():
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
                raise ValueError(tr('运行包不允许重解析点：{name}', name=path.name))
            if stat.S_ISDIR(info.st_mode):
                pending.append(path)
            elif stat.S_ISREG(info.st_mode):
                files[path.relative_to(root).as_posix()] = path
            else:
                raise ValueError(tr('运行包只能包含普通文件。'))
            if len(pending) + len(files) > MAX_FILES:
                raise ValueError(tr('运行包文件数超出限制。'))
    native = {name for name in files if name.startswith(NATIVE_DIR + '/')}
    if native != {f'{NATIVE_DIR}/{name}' for name in NATIVE_FILES} or 'resources/llama.cpp/llama-server.exe' not in files:
        raise ValueError(tr('运行包缺少固定 WinML 或 llama.cpp 文件。'))
    return files


def read_runtime(root, manifest, *, hashes=True):
    root = Path(root).absolute()
    runtime = manifest.get('runtime') or {}
    expected = runtime.get('winml_bundle_sha256')
    if runtime.get('vl_pipeline') != PROFILE or not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError(tr('运行包没有与此 PaddleVL 插件版本绑定。'))
    if sys.platform != 'win32' or sys.getwindowsversion().build < 18362 or sys.version_info[:2] != (3, 15):
        raise ValueError(tr('运行包须配合 Windows x64 上的 Umi-OCR CPython 3.15。'))
    with _plain(root / INVENTORY).open('rb') as stream:
        raw = stream.read(8 * 1024**2 + 1)
    if len(raw) > 8 * 1024**2 or hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(tr('运行包清单与此插件的绑定摘要不兼容。'))
    index = json.loads(raw)
    table = index.get('files')
    if (index.get('format') != 'umi-vl-winml-runtime-v1' or index.get('pluginVersion') != manifest.get('version')
            or index.get('abi') != 'cp315-win_amd64' or index.get('winml') != '2.5.96' or index.get('onnxRuntime') != '1.28.3'
            or not isinstance(table, dict) or len(table) > MAX_FILES):
        raise ValueError(tr('运行包的平台、版本或 ABI 不匹配。'))
    files = projection_files(root)
    if set(files) != set(table):
        raise ValueError(tr('运行包未完整导入或混入了旧版文件。'))
    total = 0
    for name, path in files.items():
        item = table[name]
        stamp = path.stat()
        total += stamp.st_size
        if (total > MAX_BYTES or type(item.get('bytes')) is not int or stamp.st_size != item['bytes']
                or not re.fullmatch(r'[0-9a-f]{64}', item.get('sha256', ''))):
            raise ValueError(tr('运行包文件大小或摘要声明不匹配：{name}', name=name))
        if hashes:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            after = path.stat()
            if digest != item['sha256'] or (after.st_ino, after.st_size, after.st_mtime_ns) != (stamp.st_ino, stamp.st_size, stamp.st_mtime_ns):
                raise ValueError(tr('运行包文件有变化：{name}', name=name))
    return {'sha256': expected, 'bytes': total, 'files': len(files), 'winml': index['winml'],
            'onnxRuntime': index['onnxRuntime'], 'worker': root / PurePosixPath(f'{NATIVE_DIR}/{WORKER}')}

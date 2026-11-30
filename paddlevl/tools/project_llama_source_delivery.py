"""Externalize only the exact reviewed legacy-six/subprocess-ten source mapping.

Strict full-bundle verification precedes any removal from a NEW owned staging
copy. Original inputs are untouched. Runtime binaries/licenses stay byte-exact;
the original full manifest and every externalized byte enter source/ so the
normal corresponding-source packager actually includes them.

The upstream bundle has no publisher signature: this tool verifies an explicit
reviewed manifest SHA256 and all file/source/PE-closure hashes, not a signature.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import uuid

PLUGIN_ID = 'win32_PaddleOCRVL_1_6'
FORMAT = 'umi-llama-source-delivery-v1'
STRICT_TOOL_SHA256 = '1887986284bc0019b1d2c21cb250524eb85d55ff96c48d9c1e58f2d441236019'
COMMIT = '74bca3950054eed1795f525cb9cf06bfe796492d'
SOURCE_ROLES = {
    'source/build_bundled_llama.ps1': 'exact native build recipe',
    'source/build-inputs.json': 'fixed source/toolchain/options build inputs',
    'source/build-result.json': 'original successful native build record',
    'source/bundle_llama_runtime.py': 'original assembler/validator source',
    f'source/llama.cpp-{COMMIT}-runtime-source.tar': 'complete retained corresponding runtime source archive',
    'source/provenance.json': 'original source/binary/license provenance',
}
ADAPT_FORMAT = 'llama-subprocess-build-record-adaptation-v1'
SUBPROCESS_SOURCE_ROLES = {
    **SOURCE_ROLES,
    'source/build-inputs.json': 'generated assembler-compatibility build inputs; not original execution evidence',
    'source/build-result.json': 'generated assembler-compatibility success record; not original execution evidence',
    'source/build_bundled_llama.ps1': 'byte-identical compatibility recipe alias; actual executed script and original name are preserved under source/original-build/build_trimmed_llama.ps1',
    'source/original-build/inputs.json': 'unmodified actual native build inputs',
    'source/original-build/result.json': 'unmodified actual native build result',
    'source/original-build/build_trimmed_llama.ps1': 'unmodified actual native producer script under its original name',
    'source/build-record-adaptation.json': 'explicit original-to-assembler compatibility mapping, not an original build record',
}
NATIVE_NAMES = {
    'llama-server.exe', 'llama-server-impl.dll', 'llama-common.dll', 'llama.dll',
    'mtmd.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-cuda.dll',
    'cublas64_13.dll', 'cublaslt64_13.dll', 'cudart64_13.dll',
    'msvcp140.dll', 'vcomp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll',
}
FULL_MANIFEST = 'full-runtime-manifest.json'
PROOF = 'source-delivery.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def plain(path):
    path = Path(path)
    if '..' in path.parts:
        raise ValueError('Parent traversal is forbidden')
    path = path.absolute()
    for part in (path, *path.parents):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('Link/reparse point is forbidden: ' + str(part))
    return path


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read_json(path, limit=1024**2):
    path = plain(path)
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError('JSON input exceeds the bounded budget')
    return data, json.loads(data, object_pairs_hook=unique)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode('utf-8')


def write_new(path, data):
    path = plain(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)


def files(root):
    root = plain(root)
    result = {}
    directories = set()
    pending = [root]
    while pending:
        current = pending.pop()
        for path in current.iterdir():
            path = plain(path)
            details = path.lstat()
            if stat.S_ISDIR(details.st_mode):
                directories.add(path.relative_to(root).as_posix())
                pending.append(path)
            elif stat.S_ISREG(details.st_mode):
                if getattr(details, 'st_nlink', 1) > 1:
                    raise ValueError('Hard-linked input is not accepted: ' + str(path))
                result[path.relative_to(root).as_posix()] = path
            else:
                raise ValueError('Non-regular bundle material')
            if len(result) + len(directories) > 4096:
                raise ValueError('Bundle tree exceeds the member budget')
    expected_directories = {parent.as_posix() for name in result for parent in Path(name).parents if parent != Path('.')}
    if directories != expected_directories:
        raise ValueError('Unknown source-directory/runtime empty directory')
    return result


def strict_tool():
    path = plain(Path(__file__).with_name('bundle_llama_runtime.py'))
    if sha(path) != STRICT_TOOL_SHA256:
        raise ValueError('Reviewed strict bundle validator source SHA mismatch')
    spec = importlib.util.spec_from_file_location('source_delivery_strict_bundle', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if sha(path) != STRICT_TOOL_SHA256:
        raise ValueError('Strict validator changed while loading')
    return module


def context(runtime_root, source_root, project_root, *, new=False, ownership=None):
    runtime_root, source_root, project_root = map(plain, (runtime_root, source_root, project_root))
    if not (project_root / 'Build-Plugin.ps1').is_file() or not (project_root / 'VERSION').is_file():
        raise ValueError('Project root lacks the formal build entry/version')
    stage = runtime_root.parents[4]
    source_stage = source_root.parents[1]
    expected = stage / 'UmiOCR-data/plugins' / PLUGIN_ID / 'resources/llama.cpp'
    if (runtime_root != expected or not stage.is_relative_to(project_root / 'build/staging')
            or stage == project_root / 'build/staging'
            or not source_stage.is_relative_to(project_root / 'build/staging')
            or source_root != source_stage / 'source/llama-runtime-source'
            or new and source_stage != stage):
        raise ValueError('Only the fixed native/source paths in owned plugin staging trees are accepted')
    if not (source_stage / 'source').is_dir():
        raise ValueError('Corresponding-source staging root is missing')
    if new:
        plugin = runtime_root.parents[1]
        if any((plugin / name).exists() for name in ('runtime.lock.json', '.runtime-archive-candidate.json')):
            raise ValueError('Already frozen runtime cannot be changed')
        if source_root.exists():
            raise FileExistsError('Source material destination must be new')
        ownership = plain(ownership)
        if not ownership.is_relative_to(project_root / 'build/audit'):
            raise ValueError('Ownership receipt must stay in plugin build/audit')
        owner_raw, owner = read_json(ownership, 32 * 1024**2)
        if owner.get('status') == 'BYTE_EXACT_CU126_SEED_RESTORED':
            # 普通档已完成已审依赖的聚合继承，但插件还未冻结。仅拆 llama 来源，不改 vendor。
            _, marker = read_json(plugin / 'runtime-subset.json')
            if (owner.get('component') != 'vl' or owner.get('cudaVersion') != '12.6'
                    or Path(owner.get('destination', '')) != plugin
                    or owner.get('candidateAccepted') is not False
                    or marker.get('format') != 'umi-gpu-vendor-reused-from-reviewed-seed-v1'
                    or marker.get('seedReceiptSha256') != hashlib.sha256(owner_raw).hexdigest()
                    or marker.get('profileSha256') != owner.get('seedLockSha256')
                    or marker.get('archiveSha256') != owner.get('archiveSha256')):
                raise ValueError('Reviewed cu126 seed ownership does not match staging')
            for name in ('vendor.zip', 'runtime-archives.json', 'runtime-archive-inputs.json'):
                if sha(plain(plugin / name)) != owner.get('copied', {}).get(name, {}).get('sha256'):
                    raise ValueError('Reviewed cu126 seed layout changed')
        elif ((plugin / 'runtime-archives.json').exists()
                or owner.get('status') != 'PROJECTED_NOT_CONSUMER_ACCEPTED'
                or Path(owner.get('destination', '')) != plugin / 'vendor'):
            raise ValueError('Fresh dependency projection ownership receipt does not match staging')
    return runtime_root, source_root, project_root, stage


def active_processes(runtime_root):
    quoted = str(runtime_root.parents[4]).replace("'", "''")
    command = ("$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
               "@(Get-CimInstance Win32_Process | Where-Object { "
               "($_.ExecutablePath -and $_.ExecutablePath.StartsWith('" + quoted + "',[StringComparison]::OrdinalIgnoreCase)) -or "
               "($_.CommandLine -and $_.CommandLine.IndexOf('" + quoted + "',[StringComparison]::OrdinalIgnoreCase) -ge 0 "
               "-and $_.CommandLine -match 'worker\\.py|llama-server\\.exe') } | "
               "Select-Object ProcessId,ExecutablePath,CommandLine) | ConvertTo-Json -Compress")
    result = subprocess.run(['pwsh', '-NoLogo', '-NoProfile', '-NonInteractive', '-Command', command],
                            capture_output=True, check=True, timeout=60)
    raw = result.stdout.decode('utf-8-sig').strip()
    return json.loads(raw) if raw else []


def validate_manifest_shape(original, bundle):
    if set(original) != {'schemaVersion', 'identity', 'files'} or original['schemaVersion'] != 1:
        raise ValueError('Unknown full input manifest schema/member')
    identity = original.get('identity', {})
    options = identity.get('buildOptions', {})
    if (identity.get('commit') != bundle.COMMIT or identity.get('cudaToolkit') != '13.4.92'
            or identity.get('architectures') != bundle.ARCHITECTURES
            or options.get('GGML_NATIVE') != 'OFF' or options.get('GGML_CUDA') != 'ON'):
        raise ValueError('Reviewed full runtime identity/architecture coverage changed')
    entries = original['files']
    if not isinstance(entries, list) or not 1 <= len(entries) <= 4096:
        raise ValueError('Invalid full input file inventory')
    source, retained, folded = {}, {}, set()
    names = {entry.get('path') for entry in entries if isinstance(entry, dict)}
    source_names = {name for name in names if isinstance(name, str) and name.startswith('source/')}
    if source_names == set(SOURCE_ROLES):
        roles = SOURCE_ROLES
    elif source_names == set(SUBPROCESS_SOURCE_ROLES):
        roles = SUBPROCESS_SOURCE_ROLES
    else:
        raise ValueError('Unknown reviewed source inventory: expected the exact six-member legacy or ten-member subprocess mapping')
    license_paths = set(bundle.LICENSE_FILES) | {'LICENSES/CUDA-release-notes.html'}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {'path', 'size', 'sha256'}:
            raise ValueError('Unknown manifest entry field')
        name = bundle.safe_relative(entry['path'])
        if name.casefold() in folded:
            raise ValueError('Duplicate/case-alias manifest member')
        folded.add(name.casefold())
        if type(entry['size']) is not int or entry['size'] < 0 or not re.fullmatch('[0-9a-f]{64}', entry['sha256']):
            raise ValueError('Invalid manifest size/hash')
        if name in roles:
            source[name] = dict(entry)
        elif name in license_paths or '/' not in name and name.casefold() in NATIVE_NAMES:
            retained[name] = dict(entry)
        else:
            raise ValueError('Unknown reviewed bundle member: ' + name)
    if set(source) != set(roles):
        raise ValueError('Exact reviewed source path mapping is incomplete')
    if not {'llama-server.exe', 'ggml-cuda.dll'} <= set(retained) or not set(bundle.LICENSE_FILES) <= set(retained):
        raise ValueError('Reviewed CUDA server runtime/original licenses are incomplete')
    return source, retained


def assert_rows(root, entries):
    for name, entry in entries.items():
        path = plain(root / name)
        if not path.is_file() or path.stat().st_size != entry['size'] or sha(path) != entry['sha256']:
            raise ValueError('Material hash/size mismatch: ' + name)


def adapted_build_records(inputs_raw, result_raw, recipe_raw):
    """Deterministic assembler compatibility records, never original evidence."""
    inputs = json.loads(inputs_raw, object_pairs_hook=unique)
    result = json.loads(result_raw, object_pairs_hook=unique)
    argv = inputs.get('buildArgv', [])
    if ('recordAdaptation' in inputs or result.get('exitCode') != 0
            or result.get('status') != 'BUILT_NOT_BUNDLED_OR_CONSUMER_ACCEPTED'
            or result.get('sourceTrackedClean') is not True
            or '--target' not in argv or argv[argv.index('--target') + 1:argv.index('--target') + 2] != ['llama-server']
            or inputs.get('buildOptions', {}).get('LLAMA_SUBPROCESS') != 'OFF'):
        raise ValueError('Original subprocess native build evidence is not the reviewed successful target')
    def entry(raw):
        return {'size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    original_files = {
        'source/original-build/inputs.json': entry(inputs_raw),
        'source/original-build/result.json': entry(result_raw),
        'source/original-build/build_trimmed_llama.ps1': entry(recipe_raw),
    }
    adapted_inputs = dict(inputs, recordAdaptation={
        'format': ADAPT_FORMAT, 'original': 'source/original-build/inputs.json',
        'originalSha256': entry(inputs_raw)['sha256']})
    adapted_result = {'exitCode': result['exitCode'], 'target': 'llama-server',
        'status': 'ADAPTED_COMPATIBILITY_RECORD_NOT_ORIGINAL_BUILD_EVIDENCE',
        'original': 'source/original-build/result.json', 'originalSha256': entry(result_raw)['sha256']}
    mapping = {'format': ADAPT_FORMAT, 'originalFiles': original_files,
        'generatedCompatibilityFiles': {'source/build-inputs.json': entry(json_bytes(adapted_inputs)),
            'source/build-result.json': entry(json_bytes(adapted_result))},
        'recipeAlias': {'original': 'source/original-build/build_trimmed_llama.ps1',
            'compatibilityName': 'source/build_bundled_llama.ps1', 'sha256': entry(recipe_raw)['sha256']},
        'scope': 'Original inputs/result/actual producer bytes are retained unchanged. The old assembler filenames are explicit generated compatibility records and a byte-identical recipe alias; they are not separate original execution records.'}
    return adapted_inputs, adapted_result, mapping


def source_identity(source_root, original):
    _, inputs = read_json(source_root / 'source/build-inputs.json')
    _, result = read_json(source_root / 'source/build-result.json')
    _, provenance = read_json(source_root / 'source/provenance.json')
    identity = original['identity']
    if (source_root / 'source/build-record-adaptation.json').exists():
        inputs_raw, _ = read_json(source_root / 'source/original-build/inputs.json')
        result_raw, raw_result = read_json(source_root / 'source/original-build/result.json')
        recipe = plain(source_root / 'source/original-build/build_trimmed_llama.ps1')
        if recipe.stat().st_size > 1024**2:
            raise ValueError('Actual producer recipe exceeds source input budget')
        recipe_raw = recipe.read_bytes()
        expected_inputs, expected_result, expected_mapping = adapted_build_records(inputs_raw, result_raw, recipe_raw)
        _, mapping = read_json(source_root / 'source/build-record-adaptation.json')
        if (inputs != expected_inputs or result != expected_result or mapping != expected_mapping
                or sha(source_root / 'source/build_bundled_llama.ps1') != hashlib.sha256(recipe_raw).hexdigest()):
            raise ValueError('Original build evidence/compatibility adaptation binding mismatch')
        rows = {row['path'].casefold(): row for row in original['files']}
        binaries = raw_result.get('binaries')
        if not isinstance(binaries, list) or not binaries:
            raise ValueError('Original native build output inventory is absent')
        seen = set()
        for row in binaries:
            name = Path(row['path']).name.casefold()
            if (name in seen or name not in rows or rows[name]['sha256'] != row['sha256']
                    or rows[name]['size'] != row['bytes']):
                raise ValueError('Original fresh build result differs from delivered native bytes')
            seen.add(name)
    if any(inputs.get(key) != identity[key] for key in ('commit', 'cudaToolkit', 'architectures', 'buildOptions')):
        raise ValueError('Original build inputs differ from the full manifest identity')
    if result.get('exitCode') != 0 or result.get('target') != 'llama-server':
        raise ValueError('Original source material lacks a successful llama-server build record')
    archive = source_root / f'source/llama.cpp-{COMMIT}-runtime-source.tar'
    if (sha(archive) != provenance.get('sourceArchiveSha256')
            or inputs.get('sourceArchiveSha256') != provenance.get('buildInputArchiveSha256')):
        raise ValueError('Corresponding source/build-input archive provenance mismatch')
    with tarfile.open(archive, 'r') as tar:
        count = 0
        for member in tar:
            count += 1
            if count > 100000:
                raise ValueError('Corresponding source tar exceeds member budget')
            strict_tool_safe = member.name.rstrip('/')
            # Same source-member policy as the reviewed strict validator.
            from pathlib import PurePosixPath
            name = PurePosixPath(strict_tool_safe)
            if (not strict_tool_safe or name.is_absolute() or '..' in name.parts or ':' in strict_tool_safe
                    or '\\' in strict_tool_safe or not (member.isfile() or member.isdir())
                    or member.name.lower().endswith(('.gguf', '.mmproj'))):
                raise ValueError('Unsafe/model member in preserved corresponding source')
    return {'buildInputsSha256': sha(source_root / 'source/build-inputs.json'),
            'buildResultSha256': sha(source_root / 'source/build-result.json'),
            'sourceArchiveSha256': sha(archive), 'buildInputArchiveSha256': inputs['sourceArchiveSha256']}


def derived_manifest(original, original_sha, source, retained):
    source_roles = SOURCE_ROLES if set(source) == set(SOURCE_ROLES) else SUBPROCESS_SOURCE_ROLES
    roles = {name: ('original-copyright-license' if name.startswith('LICENSES/') else 'native-runtime')
             for name in sorted(retained)}
    return {'schemaVersion': 1, 'identity': original['identity'],
            'files': [retained[name] for name in sorted(retained)],
            'derivation': {'format': FORMAT, 'originalManifestSha256': original_sha,
                           'externalizedSourceFiles': [source[name] for name in sorted(source)],
                           'sourceProfile': 'legacy-six' if source_roles is SOURCE_ROLES else 'subprocess-ten',
                           'sourceFileRoles': source_roles, 'retainedFileRoles': roles,
                           'correspondingSourceMaterials': 'source/llama-runtime-source',
                           'sourceGuideAtPluginRoot': 'SOURCE.txt',
                           'sourceGuideRelativeToRuntime': '../../SOURCE.txt',
                           'buildInputsSha256': source['source/build-inputs.json']['sha256'],
                           'publisherSignature': 'NOT_PROVIDED_EXPECTED_SHA256_INTEGRITY_ONLY'}}


def verify(runtime_root, source_root, expected_manifest_sha256, project_root):
    runtime_root, source_root, _, _ = context(runtime_root, source_root, project_root)
    bundle = strict_tool()
    raw, original = read_json(source_root / FULL_MANIFEST)
    original_sha = hashlib.sha256(raw).hexdigest()
    if original_sha != expected_manifest_sha256:
        raise ValueError('Preserved full manifest differs from the reviewed expected SHA256')
    source, retained = validate_manifest_shape(original, bundle)
    material_files = files(source_root)
    if set(material_files) != set(source) | {FULL_MANIFEST, PROOF}:
        raise ValueError('External source inventory has missing/unknown members')
    assert_rows(source_root, source)
    build = source_identity(source_root, original)
    raw_runtime, runtime = read_json(runtime_root / 'runtime-manifest.json')
    expected = derived_manifest(original, original_sha, source, retained)
    if runtime != expected:
        raise ValueError('Runtime derived manifest does not exactly trace the original bundle')
    actual_runtime = files(runtime_root)
    if set(actual_runtime) != set(retained) | {'runtime-manifest.json'}:
        raise ValueError('Runtime has unknown members or still contains externalized source')
    assert_rows(runtime_root, retained)
    bundle.closure_check(runtime_root)
    _, proof = read_json(source_root / PROOF)
    runtime_sha = hashlib.sha256(raw_runtime).hexdigest()
    if (proof.get('format') != FORMAT or proof.get('originalManifestSha256') != original_sha
            or proof.get('runtimeManifestSha256') != runtime_sha
            or proof.get('sourceFiles') != source or proof.get('retainedFiles') != retained
            or proof.get('buildInputs') != build):
        raise ValueError('Source delivery proof differs from preserved sources/runtime')
    return {'status': 'PASS', 'scope': 'SOURCE_RUNTIME_SPLIT_HASH_AND_PE_CLOSURE_ONLY',
            'originalManifestSha256': original_sha, 'runtimeManifestSha256': runtime_sha,
            'externalizedFiles': len(source), 'externalizedBytes': sum(x['size'] for x in source.values()),
            'retainedFiles': len(retained), 'buildInputs': build,
            'runtimeBinariesAndLicensesUnchanged': True, 'sourceMaterialsComplete': True,
            'publisherSignatureVerified': False, 'modelInferenceExecuted': False}


MAX_SOURCE_BYTES = 16 * 1024**3
MAX_METADATA_HEADER_BYTES = 64 * 1024
MAX_XZ_MEMORY = 256 * 1024**2
MAX_ARCHIVE_MEMBERS = 500000


class BoundedXZReader(io.RawIOBase):
    """Bound decoded bytes BEFORE the tar parser reads headers or skips data."""
    def __init__(self, raw, budget):
        self.raw = raw
        self.budget = budget
        self.used = 0
        self.decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=MAX_XZ_MEMORY)

    def readable(self):
        return True

    def read(self, size=-1):
        if size < 0:
            raise ValueError('Unbounded source archive read is forbidden')
        if not size:
            return b''
        maximum = min(size, 65536, self.budget - self.used + 1)
        while True:
            if self.decoder.eof:
                if self.decoder.unused_data or self.raw.read(1):
                    raise ValueError('Trailing/concatenated XZ streams are not accepted')
                return b''
            chunk = self.raw.read(65536) if self.decoder.needs_input else b''
            if self.decoder.needs_input and not chunk:
                raise ValueError('Truncated corresponding source XZ stream')
            decoded = self.decoder.decompress(chunk, max_length=maximum)
            self.used += len(decoded)
            if self.used > self.budget:
                raise ValueError('Total uncompressed source archive byte budget exceeded')
            if decoded:
                return decoded


class ReplayHeader:
    """Replay one bounded pre-inspected PAX header to the stdlib parser."""
    def __init__(self, prefix, stream):
        self.prefix, self.stream = prefix, stream

    def read(self, size):
        prefix, self.prefix = self.prefix[:size], self.prefix[size:]
        return prefix + (self.stream.read(size - len(prefix)) if len(prefix) < size else b'')

    def tell(self):
        return self.stream.tell() - len(self.prefix)

    def seek(self, offset, whence=0):
        if self.prefix:
            raise ValueError('Unexpected seek inside source metadata header')
        return self.stream.seek(offset, whence)


class BoundedTarInfo(tarfile.TarInfo):
    def _proc_member(self, archive):
        extensions = {tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE,
                      tarfile.GNUTYPE_LONGNAME, tarfile.GNUTYPE_LONGLINK}
        if self.type == tarfile.GNUTYPE_SPARSE:
            raise ValueError('Sparse source archive members are not accepted')
        if self.type not in extensions:
            return super()._proc_member(archive)
        depth = getattr(archive, '_umi_header_depth', 0)
        count = getattr(archive, '_umi_header_count', 0) + 1
        if self.size > MAX_METADATA_HEADER_BYTES or self.size < 0 or depth >= 8 or count > MAX_ARCHIVE_MEMBERS:
            raise ValueError('Source archive extension header/depth budget exceeded')
        archive._umi_header_depth, archive._umi_header_count = depth + 1, count
        try:
            if self.type in {tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.SOLARIS_XHDTYPE}:
                stream = archive.fileobj
                raw = stream.read(self._block(self.size))
                if b'GNU.sparse' in raw or b'SCHILY.realsize' in raw:
                    raise ValueError('Sparse source PAX metadata is not accepted')
                archive.fileobj = ReplayHeader(raw, stream)
                try:
                    return super()._proc_member(archive)
                finally:
                    archive.fileobj = stream
            return super()._proc_member(archive)
        finally:
            archive._umi_header_depth = depth


class WindowsArchiveNames:
    """Check ALL members and implicit directories, not just selected files."""
    def __init__(self):
        self.members, self.nodes, self.name_bytes = set(), {}, 0

    def check(self, name, is_directory):
        parts = name.split('/')
        if len(name) > 4096 or len(parts) > 128:
            raise ValueError('Source archive path length/depth budget exceeded')
        folded = name.casefold()
        if folded in self.members:
            raise ValueError('Duplicate/case-alias source archive member')
        self.members.add(folded)
        for index, part in enumerate(parts):
            if (re.search(r'[<>"|?*\x00-\x1f]', part)
                    or re.match(r'^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', part, re.I)):
                raise ValueError('Invalid/reserved Windows source archive path')
            prefix = '/'.join(parts[:index + 1])
            key = prefix.casefold()
            kind = 'directory' if index < len(parts) - 1 or is_directory else 'file'
            existing = self.nodes.get(key)
            if existing is not None and existing != (prefix, kind):
                raise ValueError('Windows case/path-shape conflict in source archive')
            if existing is None:
                self.name_bytes += len(prefix.encode('utf-8')) + len(key.encode('utf-8'))
                if self.name_bytes > 64 * 1024**2 or len(self.nodes) >= MAX_ARCHIVE_MEMBERS:
                    raise ValueError('Source archive pathname metadata budget exceeded')
                self.nodes[key] = (prefix, kind)


def verify_delivery(runtime_root, source_root, expected_manifest_sha256, project_root, source_archive, distribution_record, *, byte_budget=MAX_SOURCE_BYTES):
    """Check the ACTUAL final guide and source archive, not a promised path."""
    result = verify(runtime_root, source_root, expected_manifest_sha256, project_root)
    runtime_root, source_root, source_archive = map(plain, (runtime_root, source_root, source_archive))
    _, distribution = read_json(distribution_record, 32 * 1024**2)
    runtime_base = plain(distribution['runtimeRoot'])
    if runtime_root != runtime_base / 'UmiOCR-data/plugins' / PLUGIN_ID / 'resources/llama.cpp':
        raise ValueError('Final minimal record does not own the supplied runtime')
    source_name = distribution['correspondingSourceArchiveName']
    if (not isinstance(source_name, str) or '/' in source_name or '\\' in source_name or ':' in source_name
            or '..' in source_name or source_archive.name != source_name):
        raise ValueError('Final source archive is not the relative source guide target')
    guide = plain(runtime_root.parents[1] / 'SOURCE.txt')
    if not guide.is_file() or guide.stat().st_size > 65536:
        raise ValueError('Final minimal SOURCE.txt is missing/oversized')
    guide_relative = guide.relative_to(runtime_base).as_posix()
    guide_sha = sha(guide)
    if (distribution['runtimePayload'].get(guide_relative) != guide_sha
            or '对应源码：' + source_name not in guide.read_text(encoding='utf-8').splitlines()
            or (runtime_root / '../../SOURCE.txt').resolve() != guide):
        raise ValueError('Final SOURCE.txt hash/relative source reference differs from delivery record')
    required = {'source/llama-runtime-source/' + name: sha(path) for name, path in files(source_root).items()}
    complete_source = source_root.parent
    producer_files = ['Build-Plugin.ps1', 'tools/project_llama_source_delivery.py',
                     'tools/bundle_llama_runtime.py', 'tools/build_trimmed_llama.ps1',
                     'tests/test_project_llama_source_delivery.py', 'tests/test_bundle_llama_runtime.py']
    if (source_root / 'source/build-record-adaptation.json').is_file():
        producer_files.append('tools/bundle_trimmed_llama.py')
    for name in producer_files:
        path = plain(complete_source / name)
        if not path.is_file():
            raise ValueError('Required corresponding producer/caller source is missing: ' + name)
        required['source/' + name] = sha(path)
    _, proof = read_json(source_root / PROOF)
    if (required['source/tools/project_llama_source_delivery.py'] != proof['producerSha256']
            or required['source/tools/bundle_llama_runtime.py'] != STRICT_TOOL_SHA256):
        raise ValueError('Source archive producer/validator closure differs from the actual split')
    if ('tools/bundle_trimmed_llama.py' in producer_files
            and required['source/tools/build_trimmed_llama.ps1'] != proof['sourceFiles']['source/original-build/build_trimmed_llama.ps1']['sha256']):
        raise ValueError('Corresponding native producer source differs from the actual executed recipe')
    if type(byte_budget) is not int or not 1 <= byte_budget <= MAX_SOURCE_BYTES:
        raise ValueError('Use a finite positive source byte budget at/below the hard limit')
    if source_archive.stat().st_size > byte_budget + 1024**2:
        raise ValueError('Compressed source archive exceeds bounded input budget')
    found, names = {}, WindowsArchiveNames()
    bundle = strict_tool()
    with source_archive.open('rb') as raw, BoundedXZReader(raw, byte_budget) as decoded:
        with tarfile.open(fileobj=decoded, mode='r|', tarinfo=BoundedTarInfo) as archive:
            for index, member in enumerate(archive):
                if index >= MAX_ARCHIVE_MEMBERS:
                    raise ValueError('Corresponding source package exceeds member budget')
                name = bundle.safe_relative(member.name.rstrip('/'))
                if not (member.isfile() or member.isdir()) or member.sparse is not None:
                    raise ValueError('Link/special/sparse member in final corresponding source package')
                names.check(name, member.isdir())
                if member.size < 0 or member.offset_data + member.size > byte_budget:
                    raise ValueError('Declared source member exceeds total uncompressed byte budget')
                if name in required:
                    if not member.isfile():
                        raise ValueError('Non-file required corresponding source member')
                    with archive.extractfile(member) as stream:
                        found[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
            # Consume buffered bytes, XZ footer and padding as well. A hidden
            # second tar after its end marker is rejected, not silently ignored.
            while block := archive.fileobj.read(65536):
                if block.strip(b'\0'):
                    raise ValueError('Nonzero trailing data after source tar end marker')
        expanded_bytes = decoded.used
    if found != required:
        raise ValueError('Final corresponding source archive omits/changes preserved material or producer closure')
    result.update(finalSourceGuideVerified=True, sourceGuideSha256=guide_sha,
                  correspondingSourceArchive=str(source_archive), correspondingSourceArchiveSha256=sha(source_archive),
                  actualSourceArchiveMembersVerified=found, verifierSha256=sha(__file__),
                  allArchiveMemberNamesChecked=len(names.members), sourceArchiveUncompressedBytesRead=expanded_bytes,
                  sourceArchiveByteBudget=byte_budget, sourceArchiveMetadataHeaderByteLimit=MAX_METADATA_HEADER_BYTES,
                  sourceArchiveXzDecoderMemoryLimit=MAX_XZ_MEMORY,
                  scope='FINAL_SOURCE_GUIDE_AND_ACTUAL_SOURCE_ARCHIVE_PLUS_RUNTIME_SPLIT_HASH_AND_PE_CLOSURE')
    return result


def split(runtime_root, source_root, expected_manifest_sha256, ownership, receipt, project_root):
    if not re.fullmatch('[0-9a-f]{64}', expected_manifest_sha256):
        raise ValueError('Expected reviewed full-manifest SHA256 is required')
    runtime_root, source_root, project_root, stage = context(
        runtime_root, source_root, project_root, new=True, ownership=ownership)
    receipt = plain(receipt)
    preview = receipt.with_suffix('.preview.json')
    if (receipt.exists() or preview.exists() or not receipt.is_relative_to(project_root / 'build/audit')
            or receipt.is_relative_to(stage)):
        raise ValueError('Use a new external audit receipt inside plugin build/audit')
    if active_processes(runtime_root):
        raise ValueError('Native runtime is active; exit normally before splitting a new staging copy')
    bundle = strict_tool()
    raw, original = read_json(runtime_root / 'runtime-manifest.json')
    if hashlib.sha256(raw).hexdigest() != expected_manifest_sha256:
        raise ValueError('Full manifest does not match the reviewed expected SHA256')
    # This performs all existing source/archive/file/hash/architecture/normal-
    # and delay-import PE validation BEFORE any source copy is removed.
    bundle.validate(runtime_root)
    source, retained = validate_manifest_shape(original, bundle)
    input_files = files(runtime_root)
    if set(input_files) != set(source) | set(retained) | {'runtime-manifest.json'}:
        raise ValueError('Unknown full bundle member')
    build = source_identity(runtime_root, original)
    runtime_payload = json_bytes(derived_manifest(original, expected_manifest_sha256, source, retained))
    proof = {'format': FORMAT, 'createdUtc': datetime.now(timezone.utc).isoformat(),
             'producerSha256': sha(__file__), 'strictValidatorSha256': STRICT_TOOL_SHA256,
             'ownershipReceiptSha256': sha(ownership), 'originalManifestSha256': expected_manifest_sha256,
             'runtimeManifestSha256': hashlib.sha256(runtime_payload).hexdigest(),
             'sourceFiles': source, 'retainedFiles': retained, 'buildInputs': build,
             'sourceScope': 'Exact reviewed six-member legacy or ten-member subprocess mapping and original full manifest, preserved in corresponding source. No runtime DLL, license or model removed.',
             'publisherSignatureVerified': False}
    record = {'status': 'RUNNING', 'runtimeRoot': str(runtime_root), 'sourceRoot': str(source_root),
              'originalManifestSha256': expected_manifest_sha256, 'deletedNewStagingSourceCopies': []}
    try:
        source_root.mkdir()
        write_new(source_root / FULL_MANIFEST, raw)
        for name, entry in sorted(source.items()):
            original_path, target = plain(runtime_root / name), plain(source_root / name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with original_path.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024**2)
            shutil.copystat(original_path, target)
            if sha(original_path) != entry['sha256'] or sha(target) != entry['sha256']:
                raise ValueError('Source changed while preserving exact bytes: ' + name)
        write_new(source_root / PROOF, json_bytes(proof))
        assert_rows(source_root, source)
        assert_rows(runtime_root, source | retained)
        if sha(runtime_root / 'runtime-manifest.json') != expected_manifest_sha256:
            raise ValueError('Input manifest changed before the owned staging transformation')
        processes = active_processes(runtime_root)
        write_new(preview, json_bytes({'status': 'EXACT_SOURCE_EXTERNALIZATION_PREVIEW',
            'reason': 'Only verified duplicate source/provenance copies in this new owned candidate are externalized.',
            'deleteNewStagingCopies': {str(runtime_root / name): row for name, row in source.items()},
            'preserveExactSourceCopies': {str(source_root / name): row for name, row in source.items()},
            'preserveRuntimeBinariesAndLicenses': retained, 'activeProcesses': processes}))
        if processes:
            raise ValueError('Staging became active before source externalization; no file removed')
        # All original bytes are now verified in the actual source tree.
        # Only the exact mapped duplicate staging copies can be unlinked.
        for name, entry in sorted(source.items()):
            path = plain(runtime_root / name)
            if sha(path) != entry['sha256'] or sha(source_root / name) != entry['sha256']:
                raise ValueError('Source bytes changed before externalization: ' + name)
            path.unlink()
            record['deletedNewStagingSourceCopies'].append(name)
        # Remove only directories derived from the exact reviewed file paths.
        source_directories = {parent for name in source for parent in Path(name).parents if parent != Path('.')}
        for relative in sorted(source_directories, key=lambda p: len(p.parts), reverse=True):
            plain(runtime_root / relative).rmdir()
        temporary = runtime_root / ('runtime-manifest.json.new-' + uuid.uuid4().hex)
        write_new(temporary, runtime_payload)
        os.replace(temporary, runtime_root / 'runtime-manifest.json')
        verified = verify(runtime_root, source_root, expected_manifest_sha256, project_root)
        record.update(status='SOURCE_EXTERNALIZED_NOT_MODEL_ACCEPTED', verification=verified, sourceProof=proof)
    except BaseException as exc:
        record.update(status='FAILED', error=type(exc).__name__ + ': ' + str(exc))
        raise
    finally:
        write_new(receipt, json_bytes(record))
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('split', 'verify', 'verify-delivery'))
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--runtime-root', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--original-manifest-sha256', required=True)
    parser.add_argument('--ownership-receipt', type=Path)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--source-archive', type=Path)
    parser.add_argument('--distribution-record', type=Path)
    args = parser.parse_args()
    if args.operation == 'split':
        if args.ownership_receipt is None or args.receipt is None:
            parser.error('split requires ownership-receipt and a new external receipt')
        result = split(args.runtime_root, args.source_root, args.original_manifest_sha256,
                       args.ownership_receipt, args.receipt, args.project_root)
        result = {**result['verification'], 'status': result['status']}
    elif args.operation == 'verify-delivery':
        if args.source_archive is None or args.distribution_record is None:
            parser.error('verify-delivery requires the actual source archive and final minimal distribution record')
        result = verify_delivery(args.runtime_root, args.source_root, args.original_manifest_sha256,
                                 args.project_root, args.source_archive, args.distribution_record)
    else:
        result = verify(args.runtime_root, args.source_root, args.original_manifest_sha256, args.project_root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

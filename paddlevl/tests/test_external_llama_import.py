"""外部输入按源与二进制摘要闭合。PE 只使用模拟导入图，不执行测试 EXE。"""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import import_external_llama as ext

COMMIT = 'a' * 40


def inventory(root):
    return {path.relative_to(root).as_posix(): {'size': path.stat().st_size, 'sha256': ext.sha(path)}
            for path in root.rglob('*') if path.is_file()}


def put(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload if isinstance(payload, bytes) else json.dumps(payload).encode('utf-8'))


class ExternalLlamaImport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ.get('TEMP'))
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name).resolve()
        self.input = self.project / 'new-reviewed-input'
        self.runtime = self.input / 'runtime'
        self.sources = self.input / 'source'
        self.stage = self.project / 'build/staging/new-stage'
        self.stage.mkdir(parents=True)
        self.tar = self.sources / f'llama.cpp-{COMMIT}-runtime-source.tar'
        for name in ext.inspection.LLAMA_BINARIES | ext.LLAMA_LICENSES:
            put(self.runtime / name, name.encode('utf-8'))
        self.rows = inventory(self.runtime)
        self.native = {name: row['sha256'] for name, row in self.rows.items() if '/' not in name}
        self.external = ['cublas64_13.dll', 'cublaslt64_13.dll', 'msvcp140.dll', 'vcomp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll']
        self.identity = {'commit': COMMIT, 'cudaToolkit': '13.4.92', 'architectures': ['75', '80', '86', '89', '120a'],
                         'buildOptions': ext.REQUIRED_BUILD_OPTIONS}
        self.manifest = {'schemaVersion': 2, 'identity': self.identity, 'externalDependencies': self.external[:],
                         'files': [{'path': name, **row} for name, row in self.rows.items()]}
        self.sources.mkdir()
        with tarfile.open(self.tar, 'w') as archive:
            for name in ('LICENSE', 'CMakeLists.txt', 'ggml/include/ggml.h', 'tools/mtmd/mtmd.cpp'):
                info = tarfile.TarInfo(name)
                info.size = 1
                archive.addfile(info, io.BytesIO(b'a'))
        put(self.sources / 'build-provenance.json', {**self.identity, 'status': 'EXTERNAL_BUILD_PROVENANCE_REVIEWED',
            'trackSourceCleanAtBuild': True, 'sourceArchiveSha256': ext.sha(self.tar), 'nativeSha256': self.native})
        put(self.sources / 'original-build-result.json', {'exitCode': 0, 'commit': COMMIT, 'target': 'llama-server'})
        put(self.sources / 'CMakeCache.txt', b'actual external configure cache')
        put(self.sources / 'build.ninja', b'actual external target graph')
        self.graph = {name: [] for name in self.native}
        self.graph['llama-server.exe'] = ['kernel32.dll', 'llama-server-impl.dll']
        self.graph['llama-server-impl.dll'] = sorted(set(self.native) - {'llama-server.exe', 'llama-server-impl.dll'})
        self.graph['ggml-cuda.dll'] = self.external[:2]
        self.graph['ggml-base.dll'] = self.external[2:]
        self.probe = {'status': 'STATIC_PROBE_ONLY', 'observedHead': COMMIT, 'importGraph': self.graph,
                      'missingPrivateImports': self.external[:], 'outsideServerImportGraph': [],
                      'binaryRows': {name: {'bytes': self.rows[name]['size'], 'sha256': digest}
                                     for name, digest in self.native.items()},
                      'actualProvider': {'sha256': self.native['ggml-cuda.dll'],
                          'cubins': {key: 1 for key in ('75', '80', '86', '89', '120a')}, 'ptx': {}}}
        self.set_index()

    def set_index(self):
        put(self.runtime / ext.MANIFEST, self.manifest)
        put(self.sources / 'provider-inspection.json', self.probe)
        put(self.input / ext.INDEX, {'format': ext.FORMAT, 'runtimeManifestSha256': ext.sha(self.runtime / ext.MANIFEST),
                                    'sourceFiles': inventory(self.sources)})
        self.checksum = ext.sha(self.input / ext.INDEX)

    def install(self, expected=None, **kwargs):
        with patch.object(ext.bundle, 'pe_imports', side_effect=lambda path: self.graph[path.name]):
            return ext.install(self.input, self.stage, self.project, expected or self.checksum, **kwargs)

    def test_exact_runtime_and_corresponding_source_are_separate(self):
        raw, _, manifest = self.install()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), self.checksum)
        self.assertEqual(manifest['identity'], self.identity)
        runtime = self.stage / 'UmiOCR-data/plugins' / ext.PLUGIN / 'resources/llama.cpp'
        self.assertEqual({p.name for p in runtime.iterdir() if p.suffix in ('.exe', '.dll')}, ext.inspection.LLAMA_BINARIES)
        self.assertEqual(manifest['externalDependencies'], self.external)
        self.assertFalse((runtime / 'source').exists())
        self.assertTrue((self.stage / 'source/llama-runtime-source' / self.tar.name).is_file())
        self.install(verify=True)
        with self.assertRaises(FileExistsError):
            self.install()

    def test_wrong_index_and_original_byte_change_are_rejected(self):
        with self.assertRaisesRegex(ValueError, '索引'):
            self.install('0' * 64)
        put(self.runtime / 'llama-server.exe', b'changed')
        with self.assertRaisesRegex(ValueError, '字节身份'):
            self.install()
        self.assertEqual(list(self.stage.iterdir()), [])

    def test_cmake_targets_dont_replace_actual_ordinary_gpu_coverage(self):
        self.probe['actualProvider']['cubins'].pop('75')
        self.probe['actualProvider']['cubins'].pop('80')
        self.probe['actualProvider']['ptx'] = {'120a': 1}
        self.set_index()
        with self.assertRaisesRegex(ValueError, '普通档'):
            self.install()
        self.assertEqual(list(self.stage.iterdir()), [])

    def test_extra_runtime_inputs_and_mismatched_imports_fail_closed(self):
        path = self.runtime / 'another.exe'
        put(path, b'extra')
        with self.assertRaisesRegex(ValueError, '额外'):
            self.install()
        path.unlink()
        self.probe = {**self.probe, 'missingPrivateImports': ['cublas64_13.dll']}
        self.set_index()
        with self.assertRaisesRegex(ValueError, 'PE 闭包'):
            self.install()

    def test_declared_prerequisites_must_match_actual_imports(self):
        for names in (self.external[:-1], [*self.external, 'another.dll'], list(reversed(self.external))):
            with self.subTest(names=names):
                self.manifest['externalDependencies'] = names
                self.set_index()
                with self.assertRaisesRegex(ValueError, '外部依赖声明'):
                    self.install()
        self.assertEqual(list(self.stage.iterdir()), [])

    def test_redistributables_are_rejected_even_with_a_matching_manifest(self):
        for name in ('cublas64_13.dll', 'msvcp140.dll', 'cudart64_13.dll'):
            with self.subTest(name=name):
                path = self.runtime / name
                put(path, b'not part of llama.cpp')
                self.manifest['files'].append({'path': name, **inventory(self.runtime)[name]})
                self.set_index()
                with self.assertRaisesRegex(ValueError, '不可附带'):
                    self.install()
                self.manifest['files'].pop()
                path.unlink()
        self.assertEqual(list(self.stage.iterdir()), [])

    def test_unknown_transitive_import_and_detached_native_are_rejected(self):
        self.graph['ggml-cuda.dll'] = [*self.external[:2], 'unexpected.dll']
        self.set_index()
        with self.assertRaisesRegex(ValueError, '未知外部依赖'):
            self.install()
        self.graph['ggml-cuda.dll'] = self.external[:2]
        self.graph['llama-server-impl.dll'].remove('mtmd.dll')
        self.set_index()
        with self.assertRaisesRegex(ValueError, '未被 llama-server 使用'):
            self.install()

    def test_specialized_targets_are_not_generic_forward_coverage(self):
        self.assertFalse(ext.inspection.proven(120, {'120a'}, {'120a'}))
        self.assertFalse(ext.inspection.proven(61, {'86'}, {'75'}))
        self.assertTrue(ext.inspection.proven(89, {'86'}, set()))


if __name__ == '__main__':
    unittest.main(verbosity=2)

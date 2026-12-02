"""Exact source split contract: CPU PE fixtures, no model or GPU."""
import importlib.util
import io
import json
import lzma
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

D = load('llama_delivery', ROOT / 'tools/project_llama_source_delivery.py')
fixture = load('llama_fixture', ROOT / 'tests/test_bundle_llama_runtime.py')
checks = load('actual_checks', ROOT / 'win32_PaddleOCRVL_1_6/checks.py')

class DeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='llama-source-', dir=WORK)
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        for name in ('Build-Plugin.ps1', 'VERSION'):
            (self.project / name).write_text('synthetic fixture', encoding='utf-8')
        self.stage = self.project / 'build/staging/new-candidate'
        self.runtime = self.stage / 'UmiOCR-data/plugins' / D.PLUGIN_ID / 'resources/llama.cpp'
        self.source = self.stage / 'source/llama-runtime-source'
        self.source.parent.mkdir(parents=True)
        self.owner = self.project / 'build/audit/owner.json'
        self.receipt = self.owner.with_name('split.json')
        self.owner.parent.mkdir(parents=True)
        self.owner.write_bytes(D.json_bytes({'status': 'PROJECTED_NOT_CONSUMER_ACCEPTED',
            'destination': str(self.runtime.parents[1] / 'vendor')}))
        fixture.TEST_ROOT = self.project
        self.seed = fixture.BundleTests()
        self.seed.setUp()
        self.addCleanup(self.seed.tearDown)
        shutil.copytree(self.seed.root, self.runtime)
        (self.runtime / 'source/build-result.json').write_bytes(D.json_bytes({'exitCode': 0, 'target': 'llama-server', 'syntheticFixture': True}))
        (self.runtime / 'source/bundle_llama_runtime.py').write_text('# synthetic original source\n', encoding='utf-8')
        self.refresh()
        self.process = patch.object(D, 'active_processes', return_value=[])
        self.process.start()
        self.addCleanup(self.process.stop)

    def refresh(self):
        manifest = self.runtime / 'runtime-manifest.json'
        value = json.loads(manifest.read_bytes())
        value['files'] = [{'path': p.relative_to(self.runtime).as_posix(), 'size': p.stat().st_size, 'sha256': D.sha(p)}
                          for p in sorted(self.runtime.rglob('*')) if p.is_file() and p != manifest]
        manifest.write_bytes(D.json_bytes(value))
        self.expected = D.sha(manifest)

    def split(self):
        return D.split(self.runtime, self.source, self.expected, self.owner, self.receipt, self.project)

    def verify(self):
        return D.verify(self.runtime, self.source, self.expected, self.project)

    def test_split_actual_runtime_check_and_source_archive_members(self):
        before = {name: D.sha(path) for name, path in D.files(self.runtime).items()}
        raw = (self.runtime / 'runtime-manifest.json').read_bytes()
        result = self.split()
        self.assertEqual(result['verification']['status'], 'PASS')
        self.assertFalse(result['verification']['publisherSignatureVerified'])
        self.assertEqual((self.source / D.FULL_MANIFEST).read_bytes(), raw)
        for name, path in D.files(self.runtime).items():
            if name != 'runtime-manifest.json':
                self.assertEqual(D.sha(path), before[name])
        for name in D.SOURCE_ROLES:
            self.assertFalse((self.runtime / name).exists())
            self.assertEqual(D.sha(self.source / name), before[name])
        value = json.loads((self.runtime / 'runtime-manifest.json').read_bytes())
        self.assertTrue(set(D.SOURCE_ROLES).isdisjoint(e['path'] for e in value['files']))
        with patch.object(checks, 'PLUGIN_DIR', str(self.runtime.parents[1])):
            actual = checks.bundledRuntime()
        self.assertEqual(actual['manifestSha256'], D.sha(self.runtime / 'runtime-manifest.json'))
        archive = self.project / 'corresponding-source.tar'
        with tarfile.open(archive, 'w') as tar:
            tar.add(self.stage / 'source', arcname='source', recursive=True)
        with tarfile.open(archive, 'r') as tar:
            for name in (*D.SOURCE_ROLES, D.FULL_MANIFEST, D.PROOF):
                member = 'source/llama-runtime-source/' + name
                self.assertEqual(tar.extractfile(member).read(), (self.source / name).read_bytes())
        self.assertEqual(self.verify()['status'], 'PASS')

    def subprocess_profile(self):
        _, inputs = D.read_json(self.runtime / 'source/build-inputs.json')
        inputs['buildOptions']['LLAMA_SUBPROCESS'] = 'OFF'
        inputs['buildArgv'] = ['cmake', '--build', 'synthetic-build', '--target', 'llama-server']
        original_result = {'status': 'BUILT_NOT_BUNDLED_OR_CONSUMER_ACCEPTED', 'exitCode': 0,
            'sourceTrackedClean': True, 'syntheticFixture': True,
            'binaries': [{'path': str(path), 'bytes': path.stat().st_size, 'sha256': D.sha(path)}
                         for path in self.runtime.iterdir() if path.suffix in ('.exe', '.dll')]}
        self.inputs_raw, self.result_raw, self.recipe_raw = D.json_bytes(inputs), D.json_bytes(original_result), b'# synthetic actual producer\n'
        self.save_adaptation()

    def save_adaptation(self):
        inputs, result, mapping = D.adapted_build_records(self.inputs_raw, self.result_raw, self.recipe_raw)
        materials = {'source/original-build/inputs.json': self.inputs_raw,
            'source/original-build/result.json': self.result_raw,
            'source/original-build/build_trimmed_llama.ps1': self.recipe_raw,
            'source/build-record-adaptation.json': D.json_bytes(mapping),
            'source/build-inputs.json': D.json_bytes(inputs),
            'source/build-result.json': D.json_bytes(result), 'source/build_bundled_llama.ps1': self.recipe_raw}
        for name, raw in materials.items():
            path = self.runtime / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
        manifest = self.runtime / 'runtime-manifest.json'
        value = json.loads(manifest.read_bytes())
        value['identity']['buildOptions']['LLAMA_SUBPROCESS'] = 'OFF'
        manifest.write_bytes(D.json_bytes(value))
        self.refresh()

    def test_subprocess_ten_exact_members(self):
        self.subprocess_profile()
        result = self.split()
        self.assertEqual(result['verification']['externalizedFiles'], 10)
        self.assertEqual(D.files(self.source).keys(), set(D.SUBPROCESS_SOURCE_ROLES) | {D.PROOF, D.FULL_MANIFEST})
        self.assertEqual((self.source / 'source/original-build/inputs.json').read_bytes(), self.inputs_raw)
        self.assertEqual((self.source / 'source/original-build/result.json').read_bytes(), self.result_raw)
        self.assertEqual(self.verify()['status'], 'PASS')

    def test_compatibility_records_are_not_labeled_original_evidence(self):
        self.assertEqual(D.SOURCE_ROLES['source/build-result.json'], 'original successful native build record')
        self.assertEqual(D.SOURCE_ROLES['source/build_bundled_llama.ps1'], 'exact native build recipe')
        self.subprocess_profile()
        self.split()
        roles = json.loads((self.runtime / 'runtime-manifest.json').read_bytes())['derivation']['sourceFileRoles']
        for name in ('source/build-inputs.json', 'source/build-result.json'):
            self.assertIn('generated assembler-compatibility', roles[name])
            self.assertIn('not original execution evidence', roles[name])
        self.assertIn('compatibility recipe alias', roles['source/build_bundled_llama.ps1'])
        self.assertEqual(roles['source/original-build/result.json'], 'unmodified actual native build result')

    def test_subprocess_unknown_same_count_path(self):
        self.subprocess_profile()
        (self.runtime / 'source/original-build/result.json').rename(self.runtime / 'source/original-build/other.json')
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'exact six-member'):
            self.split()

    def test_subprocess_actual_script_mapping_mismatch(self):
        self.subprocess_profile()
        (self.runtime / 'source/original-build/build_trimmed_llama.ps1').write_bytes(b'changed')
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'adaptation binding'):
            self.split()

    def test_subprocess_original_result_must_match_delivered_native(self):
        self.subprocess_profile()
        result = json.loads(self.result_raw)
        result['binaries'][0]['sha256'] = '0' * 64
        self.result_raw = D.json_bytes(result)
        self.save_adaptation()
        with self.assertRaisesRegex(ValueError, 'fresh build result'):
            self.split()

    def final_fixture(self):
        for name in ('Build-Plugin.ps1', 'tools/project_llama_source_delivery.py', 'tools/bundle_llama_runtime.py',
                     'tools/build_trimmed_llama.ps1', 'tools/bundle_trimmed_llama.py',
                     'tests/test_project_llama_source_delivery.py', 'tests/test_bundle_llama_runtime.py'):
            target = self.source.parent / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, target)
        if (self.runtime / 'source/build-record-adaptation.json').is_file():
            (self.source.parent / 'tools/build_trimmed_llama.ps1').write_bytes(self.recipe_raw)
        self.split()
        self.archive = self.project / 'Umi-OCR-Plugin_vl_v3.1.4_CorrespondingSource.tar.xz'
        self.guide = self.runtime.parents[1] / 'SOURCE.txt'
        self.guide.write_text('对应源码：' + self.archive.name + '\n', encoding='utf-8')
        self.distribution = self.owner.with_name('distribution.json')
        self.distribution.write_bytes(D.json_bytes({'runtimeRoot': str(self.stage),
            'correspondingSourceArchiveName': self.archive.name,
            'runtimePayload': {self.guide.relative_to(self.stage).as_posix(): D.sha(self.guide)}}))
        with tarfile.open(self.archive, 'w:xz') as tar:
            tar.add(self.source.parent, arcname='source', recursive=True)

    def final_verify(self, **kwargs):
        return D.verify_delivery(self.runtime, self.source, self.expected, self.project, self.archive, self.distribution, **kwargs)

    def extra_archive_members(self, members):
        with tarfile.open(self.archive, 'w:xz') as tar:
            tar.add(self.source.parent, arcname='source', recursive=True)
            for name, content in members:
                info = tarfile.TarInfo(name)
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))

    def test_all_members_case_alias_rejected(self):
        self.final_fixture()
        self.extra_archive_members([('SOURCE/llama-runtime-source/full-runtime-manifest.json', b'alias')])
        with self.assertRaisesRegex(ValueError, 'case'):
            self.final_verify()

    def test_unselected_members_case_alias_rejected(self):
        self.final_fixture()
        self.extra_archive_members([('extra/data.txt', b'one'), ('EXTRA/data2.txt', b'two')])
        with self.assertRaisesRegex(ValueError, 'case/path-shape'):
            self.final_verify()

    def test_file_directory_shape_conflict_rejected(self):
        self.final_fixture()
        self.extra_archive_members([('extra', b'file'), ('extra/nested.txt', b'child')])
        with self.assertRaisesRegex(ValueError, 'path-shape'):
            self.final_verify()

    def test_unselected_member_uncompressed_budget(self):
        self.final_fixture()
        self.extra_archive_members([('extra/huge.txt', b'0' * 1024**2)])
        with self.assertRaisesRegex(ValueError, 'uncompressed byte budget'):
            self.final_verify(byte_budget=512 * 1024)

    def test_padding_also_counts_against_total_read_budget(self):
        self.final_fixture()
        raw = lzma.decompress(self.archive.read_bytes()) + b'\0' * 1024**2
        self.archive.write_bytes(lzma.compress(raw))
        with self.assertRaisesRegex(ValueError, 'byte budget'):
            self.final_verify(byte_budget=512 * 1024)

    def test_oversized_extension_header_rejected_before_parsing_payload(self):
        self.final_fixture()
        with tarfile.open(self.archive, 'w:xz') as tar:
            info = tarfile.TarInfo('metadata')
            info.type = tarfile.XHDTYPE
            info.size = 128 * 1024
            tar.addfile(info, io.BytesIO(b'0' * info.size))
        with self.assertRaisesRegex(ValueError, 'extension header'):
            self.final_verify()

    def test_recursive_extension_header_depth_rejected(self):
        self.final_fixture()
        with tarfile.open(self.archive, 'w:xz') as tar:
            for _ in range(9):
                info = tarfile.TarInfo('metadata')
                info.type = tarfile.XHDTYPE
                info.size = 0
                tar.addfile(info)
        with self.assertRaisesRegex(ValueError, 'header/depth'):
            self.final_verify()

    def test_hidden_second_tar_after_end_marker_rejected(self):
        self.final_fixture()
        extra = io.BytesIO()
        with tarfile.open(fileobj=extra, mode='w') as tar:
            info = tarfile.TarInfo('SOURCE/hidden.txt')
            info.size = 1
            tar.addfile(info, io.BytesIO(b'x'))
        raw = lzma.decompress(self.archive.read_bytes()) + extra.getvalue()
        self.archive.write_bytes(lzma.compress(raw))
        with self.assertRaisesRegex(ValueError, 'trailing data'):
            self.final_verify()

    def test_xz_decoder_memory_is_bounded(self):
        self.final_fixture()
        with patch.object(D, 'MAX_XZ_MEMORY', 1024**2), self.assertRaises(lzma.LZMAError):
            self.final_verify()

    def test_actual_final_source_guide_archive_and_producer_closure(self):
        self.final_fixture()
        result = self.final_verify()
        self.assertTrue(result['finalSourceGuideVerified'])
        self.assertEqual(len(result['actualSourceArchiveMembersVerified']), 14)

    def test_subprocess_final_source_archive_includes_actual_calling_source(self):
        self.subprocess_profile()
        self.final_fixture()
        result = self.final_verify()
        self.assertEqual(len(result['actualSourceArchiveMembersVerified']), 19)
        self.assertIn('source/tools/bundle_trimmed_llama.py', result['actualSourceArchiveMembersVerified'])

    def test_subprocess_final_actual_producer_source_mismatch(self):
        self.subprocess_profile()
        self.final_fixture()
        (self.source.parent / 'tools/build_trimmed_llama.ps1').write_bytes(b'wrong actual producer')
        with self.assertRaisesRegex(ValueError, 'actual executed recipe'):
            self.final_verify()

    def test_final_missing_source_guide(self):
        self.final_fixture()
        self.guide.unlink()
        with self.assertRaisesRegex(ValueError, 'SOURCE.txt'):
            self.final_verify()

    def test_final_wrong_source_archive_reference(self):
        self.final_fixture()
        self.guide.write_text('对应源码：../other.tar.xz\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SOURCE.txt'):
            self.final_verify()

    def test_final_archive_missing_actual_source_member(self):
        self.final_fixture()
        with tarfile.open(self.archive, 'w:xz') as tar:
            tar.add(self.source / D.PROOF, arcname='source/llama-runtime-source/' + D.PROOF)
        with self.assertRaisesRegex(ValueError, 'omits/changes'):
            self.final_verify()

    def test_wrong_expected_sha_without_removal(self):
        self.expected = '0' * 64
        with self.assertRaisesRegex(ValueError, 'reviewed expected'):
            self.split()
        self.assertTrue((self.runtime / 'source/build-inputs.json').is_file())
        self.assertFalse(self.source.exists())

    def test_missing_source(self):
        (self.runtime / 'source/build-result.json').unlink()
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'six'):
            self.split()

    def test_modified_source(self):
        (self.runtime / 'source/build-result.json').write_text('changed', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'size|hash'):
            self.split()

    def test_unknown_listed_source(self):
        (self.runtime / 'source/other.py').write_text('unknown', encoding='utf-8')
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'Unknown reviewed'):
            self.split()

    def test_unknown_listed_runtime(self):
        (self.runtime / 'extra.txt').write_text('unknown', encoding='utf-8')
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'Unknown reviewed'):
            self.split()

    def test_unlisted_member(self):
        (self.runtime / 'extra.txt').write_text('unknown', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'coverage'):
            self.split()

    def test_unknown_empty_source_directory(self):
        (self.runtime / 'source/unknown').mkdir()
        with self.assertRaisesRegex(ValueError, 'Unknown source-directory'):
            self.split()

    def test_frozen_lock(self):
        (self.runtime.parents[1] / 'runtime.lock.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'frozen'):
            self.split()

    def test_ownership_mismatch(self):
        self.owner.write_bytes(D.json_bytes({'status': 'PROJECTED_NOT_CONSUMER_ACCEPTED', 'destination': 'D:/other'}))
        with self.assertRaisesRegex(ValueError, 'ownership'):
            self.split()

    def test_active_process(self):
        with patch.object(D, 'active_processes', return_value=[{'ProcessId': 123}]):
            with self.assertRaisesRegex(ValueError, 'active'):
                self.split()

    def test_staging_became_active_before_unlink(self):
        with patch.object(D, 'active_processes', side_effect=[[], [{'ProcessId': 123}]]):
            with self.assertRaisesRegex(ValueError, 'became active'):
                self.split()
        for name in D.SOURCE_ROLES:
            self.assertTrue((self.runtime / name).is_file())
        preview = json.loads(self.receipt.with_suffix('.preview.json').read_bytes())
        self.assertEqual(preview['activeProcesses'], [{'ProcessId': 123}])
        self.assertEqual(json.loads(self.receipt.read_bytes())['status'], 'FAILED')

    def test_traversal_and_wrong_source_destination(self):
        for source in (self.source.parent / '../escaped', self.source.parent / 'wrong'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                D.split(self.runtime, source, self.expected, self.owner, self.receipt, self.project)

    def test_reparse_point(self):
        original = D.Path.lstat
        target = self.runtime / 'source/build-inputs.json'
        def info(path):
            if path == target:
                class Reparse:
                    st_mode = 0o100644
                    st_file_attributes = 0x400
                return Reparse()
            return original(path)
        with patch.object(D.Path, 'lstat', info), self.assertRaisesRegex(ValueError, 'reparse'):
            D.plain(target)

    def test_hard_link(self):
        linked = self.project / 'other.json'
        linked.hardlink_to(self.runtime / 'source/build-inputs.json')
        with self.assertRaisesRegex(ValueError, 'Hard-linked'):
            self.split()

    def test_missing_external_source(self):
        self.split()
        (self.source / 'source/build-result.json').unlink()
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.verify()

    def test_modified_external_source(self):
        self.split()
        (self.source / 'source/build-result.json').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'hash/size'):
            self.verify()

    def test_derived_manifest_tamper(self):
        self.split()
        path = self.runtime / 'runtime-manifest.json'
        value = json.loads(path.read_bytes())
        value['derivation']['originalManifestSha256'] = '0' * 64
        path.write_bytes(D.json_bytes(value))
        with self.assertRaisesRegex(ValueError, 'trace'):
            self.verify()

    def test_preserved_full_manifest_tamper(self):
        self.split()
        path = self.source / D.FULL_MANIFEST
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'expected SHA256'):
            self.verify()

    def test_duplicate_json_keys(self):
        path = self.runtime / 'runtime-manifest.json'
        path.write_bytes(b'{"schemaVersion":1,"schemaVersion":1}')
        self.expected = D.sha(path)
        with self.assertRaisesRegex(ValueError, 'Duplicate JSON'):
            self.split()

    def test_validator_source_hash_mismatch(self):
        with patch.object(D, 'STRICT_TOOL_SHA256', '0' * 64), self.assertRaisesRegex(ValueError, 'validator source SHA'):
            self.split()

if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: python -I -B tests/test_project_llama_source_delivery.py <new-work-root>')
    WORK = Path(sys.argv.pop()).absolute()
    WORK.mkdir(parents=True, exist_ok=False)
    unittest.main(verbosity=2)

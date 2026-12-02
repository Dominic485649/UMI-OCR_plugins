"""以真正复制的 helper 快照验证 VL 精确继承入口；仅使用微小合成输入。"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'build/tmp/gpu-compat-20261118-inherited-vl-unit'
HELPERS = ROOT / 'host-dependency-tools' if (ROOT / 'host-dependency-tools').is_dir() else ROOT.parent / 'Umi-OCR/build/tools'
MAIN = (b'import sys\nfrom distro.distro import main\n'
        b"if __name__ == '__main__':\n"
        b"    sys.argv[0] = sys.argv[0].removesuffix('.exe')\n"
        b'    sys.exit(main())\n')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class VlSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=WORK)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.helpers = self.root / 'copied-source/host-dependency-tools'
        self.helpers.mkdir(parents=True)
        policy = json.loads((ROOT / 'tools/runtime_subsets_vl.json').read_text('utf-8'))
        for name, checksum in policy['buildTools'].items():
            original = HELPERS / name
            self.assertEqual(sha(original.read_bytes()), checksum)
            shutil.copyfile(original, self.helpers / name)
            self.assertEqual(sha((self.helpers / name).read_bytes()), checksum)
        self.vendor = self.root / 'build/staging/new/UmiOCR-data/plugins/win32_PaddleOCRVL_1_6/vendor'
        self.vendor.mkdir(parents=True)
        self.audit = self.root / 'build/audit'
        self.audit.mkdir()
        self.source = self.root / 'original-input'
        self.source.mkdir()
        self.payload = {'distro/distro.py': b'# runtime API retained\n',
                        'distro-1.9.0.dist-info/METADATA': b'Name: distro\nVersion: 1.9.0\n',
                        'distro-1.9.0.dist-info/LICENSE': b'original license',
                        'distro-1.9.0.dist-info/RECORD': b'original distribution source record',
                        'nvidia/cublas/bin/cublas64_12.dll': b'synthetic native data, never executed',
                        'package/sdk-only.h': b'exact old baseline omission'}
        self.launcher(MAIN)
        for name, data in self.payload.items():
            path = self.vendor / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.inputs = {name: {'sha256': sha(data), 'bytes': len(data)} for name, data in self.payload.items()}
        self.profile = {'format': 'umi-exact-inherited-gpu-runtime-v1', 'component': 'vl',
                        'inputFiles': self.inputs, 'excludedFiles': {'bin/distro.exe': '具名开发入口', 'package/sdk-only.h': '精确旧边界'},
                        'retainedFiles': sorted(self.inputs.keys() - {'bin/distro.exe', 'package/sdk-only.h'}),
                        'nativeCodeMustRemain': ['nvidia/cublas/bin/cublas64_12.dll'],
                        'developmentLaunchers': {'bin/distro.exe': {'entry': 'from distro.distro import main',
                            'mainSha256': '03d2124eba7cdebccb8e7332f4b25dbf8f5b1d917647f6ce99dd8e1e2446059a'}},
                        'notice': '合成 VL 应用闭包，不是完整 wheel。'}
        self.profile_path = self.root / 'exact.lock.json'
        write_json(self.profile_path, self.profile)
        write_json(self.vendor.parent / 'umi-plugin.json', {'id': 'win32_PaddleOCRVL_1_6', 'version': '3.1.5'})
        self.owner = self.audit / 'owner.json'
        write_json(self.owner, {'status': 'PROJECTED_NOT_CONSUMER_ACCEPTED', 'sourceModified': False,
                               'source': str(self.source), 'destination': str(self.vendor), 'outputFiles': self.inputs})

    def launcher(self, main):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as archive:
            archive.writestr('__main__.py', main)
        self.payload['bin/distro.exe'] = stream.getvalue()

    def run_projection(self):
        return subprocess.run([sys.executable, '-I', '-B', '-S', str(self.helpers / 'project_inherited_runtime.py'),
                               '--vendor', str(self.vendor), '--profile', str(self.profile_path),
                               '--ownership-receipt', str(self.owner), '--project-root', str(self.root),
                               '--work', str(self.audit / 'exact'), '--component', 'vl'],
                              cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, timeout=90)

    def test_copied_vl_snapshot_cli_retains_native_api_records_and_license(self):
        self.assertEqual(sha(MAIN), self.profile['developmentLaunchers']['bin/distro.exe']['mainSha256'])
        result = self.run_projection()
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr).decode('utf-8', 'replace'))
        for name in self.profile['retainedFiles']:
            self.assertEqual(sha((self.vendor / name).read_bytes()), self.inputs[name]['sha256'])
        self.assertFalse((self.vendor / 'bin/distro.exe').exists())
        self.assertEqual((self.audit / 'exact/omitted-original-inputs/bin/distro.exe').read_bytes(), self.payload['bin/distro.exe'])
        marker = json.loads((self.vendor.parent / 'runtime-subset.json').read_text('utf-8'))
        self.assertEqual(marker['component'], 'vl')
        self.assertTrue(marker['nativeCodeBytesUnchangedByProjection'])

    def test_wrong_development_entry_is_rejected_even_when_file_hash_is_rebound(self):
        self.launcher(b'from unrelated import main\n')
        data = self.payload['bin/distro.exe']
        (self.vendor / 'bin/distro.exe').write_bytes(data)
        self.profile['inputFiles']['bin/distro.exe'] = {'sha256': sha(data), 'bytes': len(data)}
        write_json(self.profile_path, self.profile)
        result = self.run_projection()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('内嵌代码不符', result.stderr.decode('utf-8', 'replace'))
        self.assertTrue((self.vendor / 'bin/distro.exe').is_file())
        self.assertFalse((self.audit / 'exact').exists())

    def test_missing_gpu_native_is_not_silently_accepted(self):
        (self.vendor / 'nvidia/cublas/bin/cublas64_12.dll').unlink()
        result = self.run_projection()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('缺失保留成员', result.stderr.decode('utf-8', 'replace'))
        self.assertFalse((self.audit / 'exact').exists())

    def test_component_identity_cannot_be_swapped_to_cuda(self):
        self.profile['component'] = 'cuda'
        write_json(self.profile_path, self.profile)
        result = self.run_projection()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('组件或格式不符', result.stderr.decode('utf-8', 'replace'))
        self.assertFalse((self.audit / 'exact').exists())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--helpers', type=Path, default=HELPERS)
    args, remaining = parser.parse_known_args()
    WORK, HELPERS = args.work, args.helpers
    WORK.mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[sys.argv[0], *remaining])

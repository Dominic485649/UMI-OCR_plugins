"""Focused projection tests; synthetic files only, no model/GPU/network use."""
import argparse
import base64
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('vl_project',Path(__file__).resolve().parents[1]/'tools/project_vl_dependencies.py')
T=importlib.util.module_from_spec(spec);spec.loader.exec_module(T)

class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(dir=WORK)
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.vendor=self.root/'build/staging/candidate/plugin/vendor'
        self.vendor.mkdir(parents=True)
        self.audit=self.root/'build/audit/run';self.audit.mkdir(parents=True)
        self.profile={'buildTools':{},'scope':'synthetic','sklearnPatchInputs':{},'scientific':[
            {'name':'scipy','package':'scipy','upstreamVersion':'1.0','version':'1.0+umi.vl.1','keepDirectories':['_lib','linalg']},
            {'name':'scikit-learn','package':'sklearn','upstreamVersion':'1.0','version':'1.0+umi.vl.1','keepDirectories':['utils','cluster']} ]}
        self.profile_path=self.root/'profile.json';self.profile_path.write_text(json.dumps(self.profile),encoding='utf-8')
        self.owner=self.audit/'owner.json';self.owner.write_text(json.dumps({'status':'PROJECTED_NOT_CONSUMER_ACCEPTED','destination':str(self.vendor),'profileSha256':T.sha(self.profile_path)}))
        for rule in self.profile['scientific']:
            p=rule['package'];d=('scikit_learn' if p=='sklearn' else p)+'-1.0.dist-info'
            content={p+'/__init__.py':b'# runtime\n',p+'/'+rule['keepDirectories'][0]+'/__init__.py':b'# helper\n',p+'/'+rule['keepDirectories'][0]+'/_testutils.py':b'# production imported helper\n',p+'/'+rule['keepDirectories'][0]+'/tests/test_x.py':b'# tests\n',p+'/unused/algorithm.pyd':b'synthetic unused bytes',p+'.libs/blas.dll':b'shared ABI',d+'/METADATA':('Metadata-Version: 2.1\nName: '+rule['name']+'\nVersion: 1.0\n\nVersion: body\n').encode(),d+'/licenses/LICENSE':b'license preserved'}
            rows=io.StringIO();writer=csv.writer(rows,lineterminator='\n')
            for name,raw in content.items():
                path=self.vendor/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
                writer.writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b'=').decode(),len(raw)])
            writer.writerow([d+'/RECORD','','']);(self.vendor/d/'RECORD').write_text(rows.getvalue(),encoding='utf-8')
        self.receipt=self.audit/'science.json'
        self.layout=SimpleNamespace(tree_files=lambda root:{p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file()})

    def run_trim(self,active=''):
        with patch.object(T,'ROOT',self.root),patch.object(T,'settings',return_value=(self.profile,None,self.layout)),patch.object(T,'sklearn_patches',return_value={}),patch.object(T,'load_helper',return_value=None),patch('subprocess.run',return_value=SimpleNamespace(stdout=active)):
            return T.trim_scientific(self.vendor,self.profile_path,self.root,self.receipt,self.owner)

    def test_physical_removal_retains_helpers_and_shared_abi(self):
        result=self.run_trim()
        self.assertEqual(result['status'],'TRIMMED_NOT_CONSUMER_ACCEPTED')
        self.assertFalse((self.vendor/'scipy/unused/algorithm.pyd').exists())
        self.assertFalse((self.vendor/'scipy/_lib/tests').exists())
        self.assertTrue((self.vendor/'scipy/_lib/_testutils.py').is_file())
        self.assertTrue((self.vendor/'scipy.libs/blas.dll').is_file())
        self.assertTrue(Path(str(self.receipt)+'.preview.json').is_file())

    def test_derived_metadata_record_and_original_metadata_removed(self):
        self.run_trim()
        self.assertFalse((self.vendor/'scipy-1.0.dist-info').exists())
        dist=self.vendor/'scipy-1.0+umi.vl.1.dist-info'
        text=(dist/'METADATA').read_text('utf-8')
        self.assertIn('Version: 1.0+umi.vl.1\n',text)
        self.assertIn('\n\nVersion: body\n',text)
        rows=list(csv.reader(io.StringIO((dist/'RECORD').read_text('utf-8'))))
        self.assertTrue(any(r[0]=='scipy.libs/blas.dll' for r in rows))
        for name,checksum,size in rows:
            if name.endswith('/RECORD'):self.assertEqual([checksum,size],['','']);continue
            raw=(self.vendor/name).read_bytes()
            self.assertEqual(checksum,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b'=').decode())
            self.assertEqual(size,str(len(raw)))

    def test_only_exact_pinned_source_artifacts_are_externalized(self):
        name='scipy/_lib/build-only.lib';path=self.vendor/name;raw=b'synthetic static library';path.write_bytes(raw)
        record=self.vendor/'scipy-1.0.dist-info/RECORD'
        with record.open('a',encoding='utf-8',newline='') as stream:
            csv.writer(stream,lineterminator='\n').writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b'=').decode(),len(raw)])
        self.profile['scientific'][0]['sourceArtifacts']={name:{'sha256':T.sha(path),'bytes':len(raw)}}
        result=self.run_trim()
        self.assertIn(name,result['removed'])
        self.assertFalse(path.exists())
        self.assertTrue(T.should_keep('scipy/linalg/not-reviewed.pyi',self.profile['scientific'][0]))

    def test_source_artifact_hash_or_runtime_suffix_mismatch_refused(self):
        name='scipy/_lib/_testutils.py';path=self.vendor/name
        self.profile['scientific'][0]['sourceArtifacts']={name:{'sha256':T.sha(path),'bytes':path.stat().st_size}}
        with self.assertRaisesRegex(ValueError,'source artifact differs'):
            self.run_trim()
        self.assertTrue(path.is_file())
        name='scipy/missing.pyi'
        self.profile['scientific'][0]['sourceArtifacts']={name:{'sha256':'0'*64,'bytes':1}}
        with self.assertRaisesRegex(ValueError,'source artifact differs'):
            self.run_trim()

    def test_oversized_metadata_fails_before_any_mutation(self):
        (self.vendor/'scipy-1.0.dist-info/METADATA').write_bytes(b'x'*(3*1024**2+1))
        with self.assertRaisesRegex(ValueError,'metadata exceeds bounded'):
            self.run_trim()
        self.assertTrue((self.vendor/'scipy/unused/algorithm.pyd').exists())
        self.assertFalse(self.receipt.exists())

    def test_corrupt_record_fails_before_mutation(self):
        (self.vendor/'scipy/unused/algorithm.pyd').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'RECORD bytes mismatch'):self.run_trim()
        self.assertTrue((self.vendor/'scipy-1.0.dist-info/METADATA').is_file())
        self.assertFalse(self.receipt.exists())

    def test_shared_cross_distribution_owner_refused(self):
        d=self.vendor/'other-1.dist-info';d.mkdir();(d/'RECORD').write_text('scipy/unused/algorithm.pyd,,\n')
        with self.assertRaisesRegex(ValueError,'Another distribution'):self.run_trim()
        self.assertTrue((self.vendor/'scipy/unused/algorithm.pyd').exists())

    def test_active_candidate_refused_without_termination(self):
        with self.assertRaisesRegex(ValueError,'Active staging process'):self.run_trim('[{"ProcessId":123}]')
        self.assertTrue((self.vendor/'scipy/unused/algorithm.pyd').exists())

    def test_profile_cannot_change_after_ownership_receipt(self):
        self.profile_path.write_text('{}')
        with self.assertRaisesRegex(ValueError,'profile changed'):self.run_trim()

    def test_existing_receipt_is_never_overwritten(self):
        self.receipt.write_text('keep')
        with self.assertRaises(FileExistsError):self.run_trim()
        self.assertEqual(self.receipt.read_text(),'keep')

    def test_never_trim_arbitrary_seed(self):
        with patch.object(T,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'freshly projected'):
                T.trim_scientific(self.root,self.profile_path,self.root,self.receipt,self.owner)

    def test_original_or_derived_science_seed_is_rehydrated_not_trusted(self):
        for version in ('1.0','1.0+umi.vl.1'):
            P=SimpleNamespace(find_distribution=lambda view,logical,prefix,name,allowed,inspected,optional: (('scikit_learn' if name=='scikit-learn' else 'scipy')+'-'+version+'.dist-info',version))
            names={'scipy/linalg/x.pyd':'x','scipy.libs/blas.dll':'x','scipy-'+version+'.dist-info/METADATA':'x','sklearn/cluster/x.pyd':'x','scikit_learn-'+version+'.dist-info/METADATA':'x','numpy/a.py':'x'}
            omitted,decisions=T.scientific_seed_omissions(P,None,names,self.profile,{})
            self.assertEqual(omitted,set(names)-{'numpy/a.py'})
            self.assertEqual(len(decisions),2)
            self.assertTrue(all(d['action']=='REHYDRATE_FROM_HASH_PINNED_ORIGINAL_VL_EXTRA_WHEEL' for d in decisions))

    def test_missing_science_seed_is_allowed_only_without_namespace_residue(self):
        P=SimpleNamespace(find_distribution=lambda *args,**kwargs:(None,None))
        omitted,_=T.scientific_seed_omissions(P,None,{},self.profile,{})
        self.assertEqual(omitted,set())
        with self.assertRaisesRegex(ValueError,'no recognized metadata'):
            T.scientific_seed_omissions(P,None,{'scipy/bad.py':'x'},self.profile,{})

    def test_parent_traversal_is_refused_before_normalization(self):
        with self.assertRaisesRegex(ValueError,'Parent traversal'):
            T.checked(self.root/'build'/'..'/'release')

    def test_helper_sha_checked_before_execution(self):
        (self.root/'unsafe.py').write_text('raise RuntimeError("should never execute")')
        with self.assertRaisesRegex(ValueError,'SHA mismatch'):
            T.load_helper('unsafe',self.root,{'unsafe.py':'0'*64})

    def test_selector_preserves_non_science_and_root_native_files(self):
        rule=self.profile['scientific'][0]
        for name in ('other/tests/test.py','scipy/_cyutility.cp313-win_amd64.pyd','scipy/_lib/_testutils.py','scipy/linalg/source.c','scipy.libs/blas.dll'):
            self.assertTrue(T.should_keep(name,rule),name)
        for name in ('scipy/stats/_stats.pyd','scipy/_lib/tests/test.py','scipy/linalg/__pycache__/x.pyc'):
            self.assertFalse(T.should_keep(name,rule),name)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--work',type=Path,required=True)
    args,remaining=parser.parse_known_args();WORK=args.work.absolute();WORK.mkdir(parents=True,exist_ok=True)
    unittest.main(argv=[sys.argv[0],*remaining])

"""Project a private VL dependency root and trim a newly owned build only.

Build-time host helpers are immutable SHA-bound snapshots. No installed plugin
imports a host dependency. Original seed/wheels/locks are never modified.
"""
from __future__ import annotations

import argparse
import ast
import base64
import csv
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def data_sha(raw):
    return hashlib.sha256(raw).hexdigest()


def checked(path):
    path = Path(path)
    if '..' in path.parts:
        raise ValueError('Parent traversal forbidden: ' + str(path))
    path = path.absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or part.is_junction():
            raise ValueError('Links/junctions forbidden: ' + str(part))
    return path


def load_helper(name, directory, expected):
    path = checked(directory) / (name + '.py')
    if sha(path) != expected[path.name]:
        raise ValueError('Build helper SHA mismatch: ' + path.name)
    spec = importlib.util.spec_from_file_location('vl_projection_' + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if sha(path) != expected[path.name]:
        raise ValueError('Build helper changed during load')
    return module


def write_json(path, value):
    with checked(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def settings(profile_path, helper_root):
    profile = json.loads(checked(profile_path).read_text('utf-8'))
    if profile.get('format') != 'umi-vl-dependency-subsets-v1' or profile.get('target') != 'Windows-x64-cp313':
        raise ValueError('Unsupported VL profile target/format')
    for name, checksum in profile['buildTools'].items():
        if sha(checked(helper_root) / name) != checksum:
            raise ValueError('Build helper snapshot mismatch: ' + name)
    projection = load_helper('project_dependency_runtime', helper_root, profile['buildTools'])
    return profile, projection, projection.L


def project_seed(source, destination, wheel, profile_path, helpers, receipt, modelscope_wheel=None):
    source, destination, receipt = map(checked, (source, destination, receipt))
    if destination.exists() or receipt.exists():
        raise FileExistsError('Only fresh projection outputs accepted')
    if not destination.is_relative_to(ROOT / 'build') or not receipt.is_relative_to(ROOT / 'build/audit'):
        raise ValueError('VL outputs must stay inside plugin build/audit boundary')
    if source.is_relative_to(destination) or destination.is_relative_to(source) or receipt.is_relative_to(destination):
        raise ValueError('Input/output/evidence cannot overlap')
    profile, P, L = settings(profile_path, helpers)
    additions = P.read_wheel(checked(wheel), profile['opencv'])
    inputs, outputs, inspected = {}, {}, {}
    with L.load_layout(source, recover_externalized_inputs=True) as view:
        logical = {n[7:]: n for n in view.files('vendor')}
        if not logical or len(logical) > 100000:
            raise ValueError('Empty or oversized dependency seed')
        sizes = {r: view.entries[n.casefold()]['bytes'] if n.casefold() in view.entries else view.disk_files[n].stat().st_size for r,n in logical.items()}
        if sum(sizes.values()) > 10*1024**3 or max(sizes.values()) > 1024**3:
            raise ValueError('Seed exceeds bounded input budget')
        cv = profile['opencv']
        dist, version = P.find_distribution(view, logical, 'vendor', 'opencv-contrib-python', [cv['upstreamVersion'],cv['version']], inspected)
        if version == cv['version'] and P.seed_payload(view, logical, 'vendor', ('cv2/',dist+'/'), inspected) != additions:
            raise ValueError('Derived OpenCV seed does not exactly equal locked wheel')
        omitted = {r for r in logical if r.startswith(('cv2/', dist+'/'))}
        # Always rehydrate scientific packages from the original hash-pinned
        # VL extra wheels installed by Build-Plugin, never reuse self-declared
        # local-version payloads. This also supports rebuilding a trimmed seed.
        science_omitted, rehydration = scientific_seed_omissions(P, view, logical, profile, inspected)
        omitted.update(science_omitted)
        if modelscope_wheel is None:
            raise ValueError('Locked derived ModelScope wheel is required')
        ms = load_helper('package_modelscope_download', helpers, profile['buildTools'])
        ms_payload, ms_omitted, ms_receipt = ms.project_replacement(
            view, logical, 'vendor', profile['modelscope'], checked(modelscope_wheel), inspected, P.bounded_read)
        if set(ms_payload) & set(additions):
            raise ValueError('Derived payload collision')
        additions.update(ms_payload)
        omitted.update(ms_omitted)
        scripts, script_decisions = P.development_scripts(view, logical, 'vendor', profile, 'vl', inspected)
        omitted.update(scripts)
        if (set(logical)-omitted) & set(additions):
            raise ValueError('OpenCV replacement collides with retained input')
        destination.mkdir(parents=True)
        for relative, name in sorted(logical.items()):
            target = destination / relative
            L.canonical_relative(relative)
            if name in view.disk_files:
                original = view.disk_files[name]
                checksum = sha(original)
                if relative not in omitted:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original,target)
                    if sha(target) != checksum or sha(original) != checksum:
                        raise ValueError('Seed changed during copy: '+relative)
            else:
                raw = view.read_bytes(name)
                checksum = data_sha(raw)
                if relative not in omitted:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open('xb') as stream: stream.write(raw)
            if relative in inspected and checksum != inspected[relative]:
                raise ValueError('Inspected metadata changed during projection')
            inputs[relative] = {'sha256':checksum,'bytes':sizes[relative]}
            if relative not in omitted: outputs[relative] = inputs[relative]
        for relative, raw in additions.items():
            target = destination/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('xb') as stream: stream.write(raw)
            outputs[relative] = {'sha256':data_sha(raw),'bytes':len(raw)}
        files = L.tree_files(destination)
        if set(files) != set(outputs) or any(sha(path)!=outputs[name]['sha256'] for name,path in files.items()):
            raise ValueError('Final private projection payload mismatch')
        result = {'status':'PROJECTED_NOT_CONSUMER_ACCEPTED','createdUtc':datetime.now(timezone.utc).isoformat(),
                  'source':str(source),'destination':str(destination),'sourceLayout':view.summary(),
                  'sourceModified':False,'inputFiles':inputs,'outputFiles':outputs,'omittedFiles':sorted(omitted),
                  'inputBytes':sum(x['bytes'] for x in inputs.values()),'outputBytes':sum(x['bytes'] for x in outputs.values()),
                  'profileSha256':sha(profile_path),'producerSha256':sha(__file__),'buildTools':profile['buildTools'],
                  'opencvWheelSha256':sha(wheel),'scientificRehydration':rehydration,
                  'derivedModelScope':ms_receipt,'excludedDevelopmentScripts':script_decisions,'boundary':profile['scope']}
    write_json(receipt,result)
    return result


def scientific_seed_omissions(P, view, logical, profile, inspected):
    omitted, decisions = set(), []
    for rule in profile['scientific']:
        package = rule['package']
        dist, version = P.find_distribution(view, logical, 'vendor', rule['name'],
                                            [rule['upstreamVersion'], rule['version']], inspected, optional=True)
        package_files = {name for name in logical if name.startswith((package+'/', package+'.libs/'))}
        if dist is None and package_files:
            raise ValueError('Scientific seed namespace has no recognized metadata: ' + package)
        selected = package_files | ({name for name in logical if name.startswith(dist+'/')} if dist else set())
        omitted.update(selected)
        decisions.append({'name': rule['name'], 'seedVersion': version, 'filesNotReused': len(selected),
                          'action': 'REHYDRATE_FROM_HASH_PINNED_ORIGINAL_VL_EXTRA_WHEEL'})
    return omitted, decisions


def should_keep(relative, rule):
    """Keep runtime code/resources wholesale under declared root modules.

    Test helper modules (_testutils, testing.py) remain: production imports some
    of them. Only exact test/benchmark directory components are excluded.
    """
    parts = Path(relative).parts
    if parts[0] != rule['package']:
        return True
    if relative in rule.get('sourceArtifacts', {}):
        return False
    if any(x in {'tests','test','benchmarks','__pycache__'} for x in parts[1:]) or relative.endswith('.pyc'):
        return False
    return len(parts) == 2 or parts[1] in rule['keepDirectories']


def sklearn_patches(root, profile, lazy):
    patches = {}
    for relative, checksum in profile['sklearnPatchInputs'].items():
        path=root/'sklearn'/relative
        if sha(path) != checksum:
            raise ValueError('Fixed sklearn patch input mismatch: '+relative)
        original=path.read_text('utf-8')
        if relative.endswith('/__init__.py'):
            derived,_=lazy.derive_lazy_init(original)
        elif relative=='preprocessing/_data.py':
            if original.count('from scipy import sparse, stats\n')!=1 or original.count('stats.')!=7:
                raise ValueError('Unexpected preprocessing statistics imports')
            derived=original.replace('from scipy import sparse, stats\n','import scipy as _umi_scipy\nfrom scipy import sparse\n').replace('stats.','_umi_scipy.stats.')
        else:
            derived=original
            for old,new in [('import scipy.stats\n',''),('from scipy import optimize\n',''),('return optimize.brent(_neg_log_likelihood, brack=(-2, 2))','return scipy.optimize.brent(_neg_log_likelihood, brack=(-2, 2))')]:
                if derived.count(old)!=1: raise ValueError('Unexpected fixed sklearn compatibility source')
                derived=derived.replace(old,new)
        ast.parse(derived)
        patches['sklearn/'+relative]=derived.encode('utf-8')
    return patches


def trim_scientific(root, profile_path, helpers, receipt, ownership_receipt):
    root,receipt,ownership_receipt=map(checked,(root,receipt,ownership_receipt))
    if receipt.exists(): raise FileExistsError(receipt)
    if not root.is_relative_to(ROOT/'build/staging') or not receipt.is_relative_to(ROOT/'build/audit'):
        raise ValueError('Only a freshly projected staging vendor can be trimmed')
    ownership=json.loads(ownership_receipt.read_text('utf-8'))
    if ownership.get('status')!='PROJECTED_NOT_CONSUMER_ACCEPTED' or Path(ownership['destination'])!=root:
        raise ValueError('Staging ownership receipt mismatch')
    profile,P,L=settings(profile_path,helpers)
    if ownership['profileSha256']!=sha(profile_path): raise ValueError('Ownership profile changed')
    # Refuse active processes before any delete/replace, never terminate them.
    import subprocess
    command="Get-CimInstance Win32_Process | Where-Object { ($_.ExecutablePath -and $_.ExecutablePath.StartsWith('"+str(root.parent).replace("'","''")+"',[StringComparison]::OrdinalIgnoreCase)) -or ($_.CommandLine -and $_.CommandLine.Contains('"+str(root.parent).replace("'","''")+"') -and $_.CommandLine -match 'worker\\.py|llama-server\\.exe') } | Select-Object ProcessId,ExecutablePath,CommandLine | ConvertTo-Json -Compress"
    proc=subprocess.run(['pwsh','-NoLogo','-NoProfile','-NonInteractive','-Command',command],capture_output=True,text=True,encoding='utf-8',check=True)
    if proc.stdout.strip(): raise ValueError('Active staging process: '+proc.stdout.strip())
    files=L.tree_files(root)
    patches=sklearn_patches(root,profile,load_helper('lazy_package_init',helpers,profile['buildTools']))
    result={'status':'RUNNING','createdUtc':datetime.now(timezone.utc).isoformat(),'root':str(root),
            'profileSha256':sha(profile_path),'producerSha256':sha(__file__),'ownershipReceiptSha256':sha(ownership_receipt),
            'scope':profile['scope'],'rules':profile['scientific'],'inputs':{},'outputs':{},'removed':{},'patches':{}}
    planned={}
    for rule in profile['scientific']:
        package=rule['package']; matches=[]
        for name,path in files.items():
            if name.count('/')==1 and name.endswith('.dist-info/METADATA'):
                if path.stat().st_size > 3*1024**2:
                    raise ValueError('Scientific metadata exceeds bounded budget')
                meta=BytesParser().parsebytes(path.read_bytes(),headersonly=True)
                if meta.get('Name','').lower().replace('_','-')==rule['name']:
                    matches.append((name.split('/')[0],meta['Version']))
        if len(matches)!=1 or matches[0][1]!=rule['upstreamVersion']:
            raise ValueError('Science upstream identity missing/modified: '+rule['name'])
        dist,_=matches[0]; newdist=dist.replace(rule['upstreamVersion'],rule['version'],1)
        selected={n:p for n,p in files.items() if n.startswith((package+'/',package+'.libs/',dist+'/'))}
        source_artifacts=rule.get('sourceArtifacts', {})
        for name, expected in source_artifacts.items():
            if (not name.startswith(package+'/') or Path(name).suffix not in {'.pyi','.pxd','.pyx','.lib','.cpp','.h'}
                    or any(word in name.casefold() for word in ('license','copying','notice'))
                    or name not in selected or expected != {'sha256':sha(selected[name]),'bytes':selected[name].stat().st_size}):
                raise ValueError('Explicit source artifact differs from reviewed original wheel: '+name)
        record=root/dist/'RECORD'
        rows=list(csv.reader(io.StringIO(record.read_text('utf-8'))))
        if any(len(r)!=3 for r in rows): raise ValueError('Malformed upstream RECORD')
        owners={r[0]:r for r in rows}
        if set(selected)-set(owners): raise ValueError('Unowned scientific input')
        for name,path in selected.items():
            checksum=sha(path); size=path.stat().st_size
            result['inputs'][name]={'sha256':checksum,'bytes':size}
            if name!=dist+'/RECORD':
                expected='sha256='+base64.urlsafe_b64encode(bytes.fromhex(checksum)).rstrip(b'=').decode()
                if owners[name][1:]!=[expected,str(size)]: raise ValueError('Upstream RECORD bytes mismatch: '+name)
            if name.startswith(dist+'/') or not should_keep(name,rule):
                result['removed'][name]=result['inputs'][name]
            else:
                planned[name]=path.read_bytes() if name in patches else None
                if name in patches:planned[name]=patches[name]
        for name,path in selected.items():
            if not name.startswith(dist+'/') or name.endswith('/RECORD'): continue
            suffix=name[len(dist):]; raw=path.read_bytes()
            if suffix in {'/RECORD.jws','/RECORD.p7s'}:raise ValueError('Cannot preserve upstream signature for derived payload')
            if suffix=='/METADATA':
                old=('Version: '+rule['upstreamVersion']).encode();new=('Version: '+rule['version']).encode()
                head,sep,body=raw.partition(b'\n\n')
                if not sep:head,sep,body=raw.partition(b'\r\n\r\n')
                lines=head.splitlines(keepends=True)
                matched=[i for i,line in enumerate(lines) if line.rstrip(b'\r\n')==old]
                if len(matched)!=1:raise ValueError('METADATA version is not unique')
                lines[matched[0]]=lines[matched[0]].replace(old,new)
                raw=b''.join(lines)+sep+body
            planned[newdist+suffix]=raw
        runtime_rule={key:value for key,value in rule.items() if key!='sourceArtifacts'}
        planned[newdist+'/UMI_RUNTIME_SUBSET.json']=(json.dumps({'format':'umi-vl-science-v1',**runtime_rule,'sourceArtifactCountExternalized':len(source_artifacts),'scope':profile['scope']},ensure_ascii=False,indent=2)+'\n').encode()
        planned[newdist+'/RECORD']=b''
    # Refuse cross-distribution shared ownership before mutation.
    for name,path in files.items():
        if name.count('/')==1 and name.endswith('.dist-info/RECORD') and name not in result['removed']:
            if path.stat().st_size>4*1024**2:raise ValueError('RECORD exceeds budget')
            if any(r and r[0] in result['removed'] for r in csv.reader(io.StringIO(path.read_text('utf-8')))):
                raise ValueError('Another distribution owns an omitted file: '+name)
    # Externally preserve exact preview before deleting any newly built file.
    write_json(str(receipt)+'.preview.json',{**result,'plannedNames':sorted(planned),'activeStagingProcesses':[]})
    for name,item in result['removed'].items():
        path=checked(root/name)
        if sha(path)!=item['sha256']:raise ValueError('Scientific input changed before deletion')
        path.unlink()
    # Empty upstream dist-info directories must not shadow derived metadata.
    parents={p for name in result['removed'] for p in (root/name).parents if p!=root and p.is_relative_to(root)}
    for path in sorted(parents,key=lambda p:len(p.parts),reverse=True):
        if path.is_dir() and not any(path.iterdir()):path.rmdir()
    for name,raw in planned.items():
        path=checked(root/name)
        if raw is not None:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(raw)
        result['outputs'][name]={'sha256':sha(path),'bytes':path.stat().st_size}
        if name in patches:result['patches'][name]={'beforeSha256':result['inputs'][name]['sha256'],'afterSha256':sha(path)}
    for rule in profile['scientific']:
        prefix=rule['package']+'/'
        dist=next(n.split('/')[0] for n in planned if n.endswith('/UMI_RUNTIME_SUBSET.json') and n.startswith(('scikit_learn-' if rule['name']=='scikit-learn' else 'scipy-')+rule['version']))
        record=dist+'/RECORD'; output=io.StringIO(newline=''); writer=csv.writer(output,lineterminator='\n')
        for name,item in sorted(result['outputs'].items()):
            if name!=record and name.startswith((prefix,rule['package']+'.libs/',dist+'/')):
                writer.writerow([name,'sha256='+base64.urlsafe_b64encode(bytes.fromhex(item['sha256'])).rstrip(b'=').decode(),item['bytes']])
        writer.writerow([record,'','']);(root/record).write_bytes(output.getvalue().encode())
        result['outputs'][record]={'sha256':sha(root/record),'bytes':(root/record).stat().st_size}
    result.update(status='TRIMMED_NOT_CONSUMER_ACCEPTED',inputBytes=sum(x['bytes'] for x in result['inputs'].values()),outputBytes=sum(x['bytes'] for x in result['outputs'].values()))
    write_json(receipt,result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['seed','science'])
    parser.add_argument('--project-root',type=Path)
    parser.add_argument('--profile',type=Path,required=True)
    parser.add_argument('--helpers',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--opencv-wheel',type=Path)
    parser.add_argument('--modelscope-wheel',type=Path)
    parser.add_argument('--ownership-receipt',type=Path)
    args=parser.parse_args()
    if args.project_root is not None:
        global ROOT
        ROOT=checked(args.project_root)
        if not (ROOT/'Build-Plugin.ps1').is_file() or not (ROOT/'VERSION').is_file():
            raise ValueError('Explicit project root lacks formal plugin build entry')
    if args.operation=='seed':
        result=project_seed(args.source,args.destination,args.opencv_wheel,args.profile,args.helpers,args.receipt,args.modelscope_wheel)
    else:result=trim_scientific(args.destination,args.profile,args.helpers,args.receipt,args.ownership_receipt)
    print(json.dumps({k:v for k,v in result.items() if k not in {'inputFiles','outputFiles','omittedFiles','inputs','outputs','removed','patches'}},ensure_ascii=False,indent=2))

if __name__=='__main__':main()

"""Build a single plugin from the pinned native inputs and its own version."""
import json
import sys
import hashlib
import zipfile
import tarfile
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PP = ROOT / 'win32_PaddleOCRv6_WinML'
VL = ROOT / 'win32_PaddleOCRVL_1_6'


def facts(file):
    with file.open('rb') as f:
        return dict(bytes=file.stat().st_size, sha256=hashlib.file_digest(f,'sha256').hexdigest())


def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')


def install_doc_postprocess(inputs, target):
    source = json.loads((VL/'doc_core/UPSTREAM.json').read_text('utf8'))['docPostprocess']
    archive = inputs/'postprocess.tar.gz'
    if facts(archive)['sha256'] != source['sha256']:
        raise ValueError("Document post-processing model archive checksum mismatch")
    dest = target/'resources/doc-postprocess'
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            parts = Path(member.name).parts
            if (not parts or parts[0] != 'PaddleOCR-VL-1.8-doc-postprocess-models'
                    or '..' in parts or not (member.isdir() or member.isfile())):
                raise ValueError(member.name)
            if member.isdir():
                continue
            file = dest.joinpath(*parts[1:])
            if file.suffix not in ('.json', '.safetensors'):
                raise ValueError(member.name)
            file.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as src, file.open('wb') as out:
                shutil.copyfileobj(src, out)
    wheels = json.loads((ROOT/'tools/vl-postprocess-wheels.json').read_text('utf8'))
    for name, digest in wheels.items():
        wheel = inputs/name
        if facts(wheel)['sha256'] != digest:
            raise ValueError(name)
        with zipfile.ZipFile(wheel) as bundle:
            for item in bundle.infolist():
                parts = Path(item.filename).parts
                if not ({'tests', '__pycache__'} & set(parts)) and not item.filename.endswith(('.pyi', '.pyc')):
                    bundle.extract(item, target/'vendor')


def build(source, stage, refresh):
    inputs = stage/'inputs/plugins'
    target = stage/'host/UmiOCR-data/plugins'/source.name
    target.mkdir(parents=True,exist_ok=refresh)
    for path in source.iterdir():
        if path.suffix in ('.py','.csv','.qml','.json'):
            shutil.copy2(path,target/path.name)
    manifest = json.loads((target/'umi-plugin.json').read_text('utf8'))
    lockname = manifest['runtime']['closure_lock']
    lock = json.loads((inputs/source.name/lockname).read_text('utf8'))
    if not refresh:
        folders = ['runtime','models'] if source == PP else ['resources']
        for group in folders:
            for path in (inputs/source.name/group).rglob('*'):
                if path.is_file():
                    rel = path.relative_to(inputs/source.name).as_posix()
                    if facts(path)['sha256'] != lock['files'][rel]['sha256']:
                        raise ValueError(rel)
                    (target/rel).parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(path,target/rel)
        if source == PP:
            with zipfile.ZipFile(next(stage.glob('pyclipper*cp315*.whl'))) as z:
                for name in z.namelist():
                    if name.startswith('pyclipper/') and name.endswith(('.py','.pyd')):
                        z.extract(name, target/'vendor')
        else:
            model = inputs/PP.name/'models'
            for role in ('doc_orientation','doc_unwarp'):
                shutil.copytree(model/role,target/'models'/role)
            shutil.copy2(model/'model-config.json',target/'models/model-config.json')
            for p in [*(stage/'vldeps').iterdir(), *(stage/'wheels').iterdir()]:
                if p.parent.name=='wheels' and not p.name.startswith(('bs4','beautifulsoup','soupsieve','shapely')):
                    continue
                if p.name.startswith(('typing_extensions','bin')):
                    continue
                dest=target/'vendor'/p.name
                if p.is_dir():
                    shutil.copytree(p,dest,ignore=shutil.ignore_patterns('tests','*.pyi','__pycache__'))
                else:
                    shutil.copy2(p,dest)
    if source == VL:
        install_doc_postprocess(stage/'inputs', target)
        shutil.copytree(VL/'doc_core',target/'doc_core',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        (target/'vision').mkdir(exist_ok=True)
        for name in ('preprocess.py','coordinates.py','native_runtime.py'):
            shutil.copy2(PP/name,target/'vision'/name)
        shutil.copy2(PP/'native_runtime.py',target/'winml_native.py')
    files={}
    for folder in ('vendor','resources','runtime','models','vision','doc_core'):
        for file in (target/folder).rglob('*'):
            if file.is_file():
                files[file.relative_to(target).as_posix()]=facts(file)
    lock.update(pluginVersion=manifest['version'],abi='cp315-win_amd64',files=files)
    write(target/lockname,lock)
    if source==VL:
        manifest['runtime']['winml_bundle_sha256']=facts(target/lockname)['sha256']
    write(target/'umi-plugin.json',manifest)


if __name__=='__main__':
    build({'ppocr':PP,'paddlevl':VL}[sys.argv[1]],Path(sys.argv[2]),'--refresh' in sys.argv)

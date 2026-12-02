"""Bundle the actual subprocess-OFF build without relabeling original records.

Original inputs/result/producer bytes survive under source/original-build.
Assembler-compatible filenames are explicitly derived records/recipe aliases.
The exact ten-member mapping is checked before emitting the final full manifest.
No native compilation, model access, download, process termination or publication.
"""
from __future__ import annotations
import argparse
from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess


def helper():
    path = Path(__file__).with_name('project_llama_source_delivery.py')
    spec = importlib.util.spec_from_file_location('trimmed_llama_source_delivery', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(args):
    d = helper()
    project = d.plain(args.project_root)
    audit, adaptation, destination = map(d.plain, (args.build_audit_root, args.adaptation_root, args.destination))
    source, native_build = map(d.plain, (args.source_root, args.build_root))
    if (not (project / 'Build-Plugin.ps1').is_file()
            or not audit.is_relative_to(project / 'build/audit')
            or not adaptation.is_relative_to(project / 'build/audit')
            or not destination.is_relative_to(project / 'build/staging')
            or adaptation.exists() or destination.exists()
            or adaptation.is_relative_to(audit) or destination.is_relative_to(audit)):
        raise ValueError('Use new authorized plugin audit/staging outputs, not original build inputs')
    inputs_raw, inputs = d.read_json(audit / 'inputs.json')
    result_raw, original_result = d.read_json(audit / 'result.json')
    recipe_path = d.plain(audit / 'build_trimmed_llama.ps1')
    if recipe_path.stat().st_size > 1024**2:
        raise ValueError('Actual native producer exceeds the source input budget')
    recipe_raw = recipe_path.read_bytes()
    compat_inputs, compat_result, mapping = d.adapted_build_records(inputs_raw, result_raw, recipe_raw)
    if source != Path(inputs['sourceRoot']) or native_build != Path(inputs['buildArgv'][2]):
        raise ValueError('Actual source/build roots differ from original native inputs')
    commit = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True, check=True).stdout.strip()
    if commit != d.COMMIT or dirty:
        raise ValueError('Fixed tracked native source changed; no source mutation allowed')
    source_archive = d.plain(audit / f'llama.cpp-{d.COMMIT}.tar')
    if d.sha(source_archive) != inputs['sourceArchiveSha256']:
        raise ValueError('Original fixed source archive changed')
    if d.sha(recipe_path) != d.sha(project / 'tools/build_trimmed_llama.ps1'):
        raise ValueError('Actual executed producer source differs from delivered producer')
    for row in original_result['binaries']:
        path = d.plain(row['path'])
        if not path.is_relative_to(native_build / 'bin') or path.stat().st_size != row['bytes'] or d.sha(path) != row['sha256']:
            raise ValueError('Fresh native output differs from original result: ' + str(path))
    # Includes copied full original source archive, filtered source and exact
    # native/redistributable payload; one shared 7GiB envelope is reserved by the
    # caller for this bundle, adaptation, complete candidate and GPU scratch.
    allowance = 1400 * 1024**2
    future = 5 * 1024**3
    shared = (3 + 5) * 1024**3
    available = shutil.disk_usage(project).free
    if available < allowance + future + shared:
        raise RuntimeError('Insufficient capacity after bundle, future complete candidate, Qt3GiB/free5GiB reserves')
    adaptation.mkdir()
    d.write_new(adaptation / 'build-inputs.json', d.json_bytes(compat_inputs))
    d.write_new(adaptation / 'build-result.json', d.json_bytes(compat_result))
    d.write_new(adaptation / 'build_bundled_llama.ps1', recipe_raw)
    originals = adaptation / 'original-build'
    originals.mkdir()
    for name, raw in (('inputs.json', inputs_raw), ('result.json', result_raw), ('build_trimmed_llama.ps1', recipe_raw)):
        d.write_new(originals / name, raw)
    d.write_new(adaptation / 'build-record-adaptation.json', d.json_bytes(mapping))
    shutil.copy2(source_archive, adaptation / source_archive.name)
    bundle = d.strict_tool()
    bundle.assemble(Namespace(source_root=source, audit_root=adaptation, build_root=native_build,
        destination=destination, cuda_root=args.cuda_root, msvc_redist=args.msvc_redist, license_root=args.license_root))
    shutil.copytree(originals, destination / 'source/original-build')
    shutil.copy2(adaptation / 'build-record-adaptation.json', destination / 'source/build-record-adaptation.json')
    manifest_path = destination / 'runtime-manifest.json'
    _, manifest = d.read_json(manifest_path)
    manifest['files'] = [{'path': name, 'size': path.stat().st_size, 'sha256': d.sha(path)}
        for name, path in sorted(d.files(destination).items()) if name != 'runtime-manifest.json']
    # Only this fresh generated manifest is rewritten, never original evidence.
    with manifest_path.open('wb') as stream:
        stream.write(d.json_bytes(manifest))
    bundle.validate(destination)
    source_rows, retained = d.validate_manifest_shape(manifest, bundle)
    d.source_identity(destination, manifest)
    if set(source_rows) != set(d.SUBPROCESS_SOURCE_ROLES):
        raise ValueError('Fresh build source mapping is not the exact reviewed ten-member set')
    material_bytes = sum(p.stat().st_size for p in d.files(adaptation).values())
    native_bytes = sum(p.stat().st_size for p in d.files(destination).values())
    if material_bytes + native_bytes > allowance:
        raise RuntimeError('Bundle/adaptation capacity allowance exceeded; no further candidate allocation allowed')
    result = {'status': 'BUNDLED_NOT_MODEL_ACCEPTED', 'originalAuditRoot': str(audit),
        'adaptationRoot': str(adaptation), 'destination': str(destination),
        'producerSha256': d.sha(__file__), 'sourceDeliveryToolSha256': d.sha(Path(__file__).with_name('project_llama_source_delivery.py')),
        'strictBundleToolSha256': d.STRICT_TOOL_SHA256,
        'originalInputsSha256': d.sha(audit / 'inputs.json'), 'originalResultSha256': d.sha(audit / 'result.json'),
        'actualProducerSha256': d.sha(recipe_path), 'originalSourceArchiveSha256': d.sha(source_archive),
        'fullManifestSha256': d.sha(manifest_path), 'sourceFiles': source_rows, 'retainedFiles': retained,
        'sourceRoles': d.SUBPROCESS_SOURCE_ROLES, 'recordAdaptation': mapping,
        'capacity': {'freeBefore': available, 'bundleAndAdaptationAllowance': allowance,
            'materialBytes': material_bytes, 'bundleBytes': native_bytes, 'freeAfter': shutil.disk_usage(project).free,
            'qtReserve': 3 * 1024**3, 'freeReserve': 5 * 1024**3},
        'modelOrGpuExecuted': False, 'originalRecordsRewritten': False}
    d.write_new(adaptation / 'bundle-receipt.json', d.json_bytes(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('project-root', 'build-audit-root', 'adaptation-root', 'destination', 'source-root',
                 'build-root', 'cuda-root', 'msvc-redist', 'license-root'):
        parser.add_argument('--' + name, type=Path, required=True)
    result = build(parser.parse_args())
    print(json.dumps({'status': result['status'], 'fullManifestSha256': result['fullManifestSha256'],
        'sourceMembers': len(result['sourceFiles']), 'retainedMembers': len(result['retainedFiles']),
        'capacity': result['capacity']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

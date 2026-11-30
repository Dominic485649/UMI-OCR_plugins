"""Remove non-runtime and non-CPU payloads from the copied CPU vendor tree."""

import argparse
import csv
import fnmatch
import hashlib
import json
import re
from datetime import date
from pathlib import Path


DROP_SUFFIXES = {".lib", ".exp", ".pdb", ".pyc", ".pyi", ".pyx", ".pxd"}
DROP_NAME_PATTERNS = (
    "*PP-DocLayoutV3*",
    "*PP-OCRv2*",
    "*PP-OCRv3*",
    "*PP-OCRv4*",
    "*PP-OCRv5*",
    "*PP-OCRv6_small*",
    "*PP-OCRv6_tiny*",
    "*cuda*",
    "*cudnn*",
    "*directml*",
    "*nvidia*",
    "*nvinfer*",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_owners(vendor):
    owners = {}
    for record in vendor.glob("*.dist-info/RECORD"):
        metadata = record.parent / "METADATA"
        match = re.search(r"^Name: (.+)$", metadata.read_text("utf-8", errors="replace"), re.MULTILINE) if metadata.is_file() else None
        package = match.group(1) if match else record.parent.name.removesuffix(".dist-info")
        with record.open("r", encoding="utf-8", errors="replace", newline="") as stream:
            for row in csv.reader(stream):
                if row and row[0]:
                    owners[row[0].replace("\\", "/")] = package
    return owners


def safe_relative(path, root):
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"refusing to prune outside vendor root: {path}") from exc


def should_drop(path, root):
    relative = safe_relative(path, root)
    parts = Path(relative).parts
    return (
        "__pycache__" in parts
        or path.suffix.lower() in DROP_SUFFIXES
        or any(fnmatch.fnmatch(path.name.lower(), pattern.lower()) for pattern in DROP_NAME_PATTERNS)
    )


def prune(vendor, manifest, dry_run=False):
    vendor, manifest = Path(vendor).resolve(), Path(manifest).resolve()
    if not vendor.is_dir():
        raise RuntimeError(f"vendor directory is missing: {vendor}")
    if manifest.parent != vendor.parent:
        raise RuntimeError("manifest must be written beside the copied vendor directory")
    owners = record_owners(vendor)
    candidates = sorted((path for path in vendor.rglob("*") if path.is_file() and should_drop(path, vendor)), key=lambda item: item.as_posix())
    removed = []
    for path in candidates:
        relative = safe_relative(path, vendor)
        package = owners.get(relative)
        if not package and ("__pycache__" in Path(relative).parts or path.suffix.lower() == ".pyc"):
            package = "generated-bytecode"
        if not package:
            package = "unowned-development-artifact"
        removed.append(
            {
                "artifact_path": f"vendor/{relative}",
                "SHA256": sha256(path),
                "size": path.stat().st_size,
                "package": package,
            }
        )
    if not dry_run:
        for path in candidates:
            path.unlink()
        for directory in sorted((path for path in vendor.rglob("*") if path.is_dir()), key=lambda item: len(item.parts), reverse=True):
            if not any(directory.iterdir()):
                directory.rmdir()
    payload = {
        "schema_version": 1,
        "verification_date": date.today().isoformat(),
        "component": "CPU ONNX vendor pruning",
        "modification_notice": "The copied wheel payload removes unused development files, non-selected PP-OCR model configs, and all CUDA/NVIDIA/DirectML named files before runtime and model locks are generated.",
        "rules": {"suffixes": sorted(DROP_SUFFIXES), "name_patterns": list(DROP_NAME_PATTERNS)},
        "removed": removed,
        "dry_run": dry_run,
    }
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    payload = prune(args.vendor, args.manifest, args.dry_run)
    print(json.dumps({"files": len(payload["removed"]), "dry_run": args.dry_run}))


if __name__ == "__main__":
    main()

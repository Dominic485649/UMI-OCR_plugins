"""Record the exact installed CPU vendor packages without inventing wheel hashes."""

import argparse
import email.parser
import hashlib
import json
import re
from datetime import date
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_url(metadata, name, version):
    values = []
    for value in metadata.get_all("Project-URL", []):
        label, separator, url = value.partition(",")
        if separator:
            values.append((label.strip().lower(), url.strip()))
    for needle in ("source", "repository", "homepage", "home"):
        for label, url in values:
            if needle in label:
                return url
    return metadata.get("Home-page") or f"https://pypi.org/project/{name}/{version}/"


def generate(vendor, output):
    vendor = Path(vendor).resolve()
    packages = []
    for info in sorted(vendor.glob("*.dist-info"), key=lambda path: path.name.lower()):
        metadata_path = info / "METADATA"
        if not metadata_path.is_file():
            continue
        metadata = email.parser.Parser().parsestr(metadata_path.read_text("utf-8", errors="replace"))
        name = metadata.get("Name")
        version = metadata.get("Version")
        if not name or not version:
            raise RuntimeError(f"Incomplete wheel metadata: {metadata_path}")
        packages.append({
            "name": name,
            "version": version,
            "metadata_path": info.relative_to(vendor.parent).as_posix() + "/METADATA",
            "metadata_SHA256": sha256(metadata_path),
            "upstream_source": source_url(metadata, name, version),
            "license_metadata": (metadata.get("License-Expression") or metadata.get("License") or "").strip() or None,
        })
    names = {re.sub(r"[-_.]+", "-", item["name"]).lower(): item for item in packages}
    for required in ("onnxruntime", "paddleocr", "paddlex", "opencv-contrib-python"):
        if required not in names:
            raise RuntimeError(f"CPU vendor has no required package: {required}")
    payload = {
        "schema_version": 1,
        "verification_date": date.today().isoformat(),
        "inference_runtime": {
            "name": "ONNX Runtime",
            "package": "onnxruntime",
            "version": names["onnxruntime"]["version"],
            "provider": "CPUExecutionProvider",
            "cuda_or_paddle_fallback": False,
        },
        "packages": packages,
        "note": "This lock is generated from the copied, released vendor metadata. runtime.lock.json fixes every final artifact hash; this file intentionally does not claim unavailable original wheel hashes.",
    }
    Path(output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vendor", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.vendor, args.output)


if __name__ == "__main__":
    main()

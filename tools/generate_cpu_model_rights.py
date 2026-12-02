"""Create a model-rights lock from copied official PaddlePaddle model cards."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path


MODELS = {
    "PP-LCNet_x1_0_doc_ori": "PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx",
    "UVDoc": "PaddlePaddle/UVDoc_onnx",
    "PP-LCNet_x1_0_textline_ori": "PaddlePaddle/PP-LCNet_x1_0_textline_ori_onnx",
    "PP-OCRv6_medium_det": "PaddlePaddle/PP-OCRv6_medium_det_onnx",
    "PP-OCRv6_medium_rec": "PaddlePaddle/PP-OCRv6_medium_rec_onnx",
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def upstream_weight_sha256(payload):
    for item in payload.get("siblings", []):
        if item.get("rfilename") == "inference.onnx":
            value = item.get("lfs", {}).get("sha256")
            if value:
                return value.lower()
    raise RuntimeError("Official model API snapshot has no LFS SHA256 for inference.onnx")


def generate(plugin_root, output, verification_date):
    plugin_root = Path(plugin_root).resolve()
    records = []
    for model_name, expected_id in MODELS.items():
        model_dir = plugin_root / "models" / model_name
        artifact = model_dir / "inference.onnx"
        card = model_dir / "README.md"
        snapshot = model_dir / "huggingface-api.json"
        if not artifact.is_file() or not card.is_file() or not snapshot.is_file():
            raise FileNotFoundError(f"Incomplete official model directory: {model_dir}")
        payload = json.loads(snapshot.read_text("utf-8"))
        if payload.get("id") != expected_id or payload.get("author") != "PaddlePaddle":
            raise RuntimeError(f"Unexpected official model identity for {model_name}: {payload.get('id')!r}")
        if str(payload.get("cardData", {}).get("license", "")).lower() != "apache-2.0":
            raise RuntimeError(f"{model_name} is not marked Apache-2.0 by its official model card snapshot")
        actual = sha256(artifact)
        upstream = upstream_weight_sha256(payload)
        if actual != upstream:
            raise RuntimeError(f"{model_name} inference.onnx does not match the official LFS SHA256")
        relative = artifact.relative_to(plugin_root).as_posix()
        records.append(
            {
                "model_name": model_name,
                "upstream_owner": "PaddlePaddle",
                "upstream_repository": f"https://huggingface.co/{expected_id}",
                "upstream_revision": payload["sha"],
                "license": "Apache-2.0",
                "license_evidence": {
                    "model_card": card.relative_to(plugin_root).as_posix(),
                    "model_api_snapshot": snapshot.relative_to(plugin_root).as_posix(),
                    "model_api_snapshot_SHA256": sha256(snapshot),
                    "json_path": "cardData.license",
                    "value": "apache-2.0",
                },
                "local_filename": relative,
                "SHA256": actual,
                "upstream_weight_SHA256": upstream,
                "modified": False,
                "modification_notice": None,
                "redistribution_allowed": True,
                "redistribution_basis": "Official PaddlePaddle model card marks the matching weight as Apache-2.0; Apache-2.0 section 4 permits Object-form redistribution with required notices.",
                "required_notices": ["LICENSES/Apache-2.0.txt", card.relative_to(plugin_root).as_posix()],
                "verification_date": verification_date,
            }
        )
    output = Path(output)
    output.write_text(json.dumps({"schema_version": 1, "verification_date": verification_date, "models": records}, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plugin_root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verification-date", default=date.today().isoformat())
    args = parser.parse_args()
    generate(args.plugin_root, args.output, args.verification_date)


if __name__ == "__main__":
    main()

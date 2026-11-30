"""Lock PaddleX 3.7.2 to explicit local ONNX models and retain UVDoc grids."""

import argparse
import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path


PREDICTOR_OLD = """        batch_preds = self.runner(x=x)
        batch_warp_preds = self.postprocessors[\"DocTrPostProcess\"](batch_preds)

        return {
            \"input_path\": batch_data.input_paths,
            \"page_index\": batch_data.page_indexes,
            \"input_img\": batch_raw_imgs,
            \"doctr_img\": batch_warp_preds,
        }
"""
PREDICTOR_NEW = """        batch_preds = self.runner(x=x)
        if len(batch_preds) == 2:
            batch_image_preds, batch_grids = batch_preds
            batch_preds = [batch_image_preds]
        else:
            batch_grids = [None] * len(batch_raw_imgs)
        batch_warp_preds = self.postprocessors[\"DocTrPostProcess\"](batch_preds)

        return {
            \"input_path\": batch_data.input_paths,
            \"page_index\": batch_data.page_indexes,
            \"input_img\": batch_raw_imgs,
            \"doctr_img\": batch_warp_preds,
            \"grid\": batch_grids,
        }
"""
PIPELINE_OLD = """                output_imgs = [
                    item[\"doctr_img\"][:, :, ::-1]
                    for item in self.doc_unwarping_model(rot_imgs)
                ]
            else:
                output_imgs = rot_imgs

            for input_path, page_index, image_array, angle, rot_img, output_img in zip(
                batch_data.input_paths,
                batch_data.page_indexes,
                image_arrays,
                angles,
                rot_imgs,
                output_imgs,
            ):
"""
PIPELINE_NEW = """                unwarping_results = list(self.doc_unwarping_model(rot_imgs))
                output_imgs = [item[\"doctr_img\"][:, :, ::-1] for item in unwarping_results]
                grids = [item.get(\"grid\") for item in unwarping_results]
            else:
                output_imgs = rot_imgs
                grids = [None] * len(rot_imgs)

            for input_path, page_index, image_array, angle, rot_img, output_img, grid in zip(
                batch_data.input_paths,
                batch_data.page_indexes,
                image_arrays,
                angles,
                rot_imgs,
                output_imgs,
                grids,
            ):
"""
OFFLINE_IMPORTS_OLD = """import huggingface_hub as hf_hub
import huggingface_hub.utils as hf_hub_utils

hf_hub.logging.set_verbosity_error()

import requests

os.environ[\"AISTUDIO_LOG\"] = \"critical\"
import modelscope
from aistudio_sdk.errors import NotExistError
from aistudio_sdk.snapshot_download import snapshot_download as aistudio_download

from ...utils import logging

ms_hub_errors = None
try:
    import modelscope.hub.errors as _ms_hub_errors

    ms_hub_errors = _ms_hub_errors
except Exception as e:
    logging.debug(
        \"Failed to import `modelscope.hub.errors` (%r). ModelScope downloads can still \"
        \"be used; not-found detection will use generic fallbacks.\",
        e,
    )
"""
OFFLINE_IMPORTS_NEW = """import requests

# Explicit local model_dir values are mandatory in the CPU plugin.  Keep the
# host names as inert sentinels because PaddleX still defines their classes.
hf_hub = None
hf_hub_utils = None
modelscope = None


class NotExistError(Exception):
    pass


def aistudio_download(*_args, **_kwargs):
    raise RuntimeError(\"Automatic model downloads are disabled in this offline CPU bundle.\")


ms_hub_errors = None
"""


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_once(path, old, new):
    text = path.read_text(encoding="utf-8")
    if new in text:
        return
    if text.count(old) != 1:
        raise RuntimeError(f"PaddleX 3.7.2 patch target changed: {path}")
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


def ensure_offline_imports(path):
    text = path.read_text(encoding="utf-8")
    if OFFLINE_IMPORTS_NEW in text:
        return
    # The isolated CPU candidate was already stripped of the download-client
    # imports before this reproducible patch was added.  Accept that equivalent
    # state, then record it in the final patch manifest instead of silently
    # reintroducing or assuming network-capable clients.
    if all(
        marker in text
        for marker in (
            "hf_hub = None",
            "modelscope = None",
            "def aistudio_download(*_args, **_kwargs):",
            "Automatic model downloads are disabled in this offline CPU bundle.",
        )
    ):
        return
    if text.count(OFFLINE_IMPORTS_OLD) != 1:
        raise RuntimeError(f"PaddleX 3.7.2 offline-import target changed: {path}")
    path.write_text(text.replace(OFFLINE_IMPORTS_OLD, OFFLINE_IMPORTS_NEW), encoding="utf-8", newline="\n")


def apply(site_packages, manifest):
    site_packages = Path(site_packages).resolve()
    sys.path.insert(0, str(site_packages))
    if version("paddlex") != "3.7.2":
        raise RuntimeError("This offline compatibility patch is locked to PaddleX 3.7.2.")
    root = site_packages / "paddlex" / "inference"
    predictor = root / "models" / "image_unwarping" / "predictor.py"
    pipeline = root / "pipelines" / "doc_preprocessor" / "pipeline.py"
    official_models = root / "utils" / "official_models.py"
    replace_once(predictor, PREDICTOR_OLD, PREDICTOR_NEW)
    replace_once(pipeline, PIPELINE_OLD, PIPELINE_NEW)
    replace_once(pipeline, '                    "output_img": output_img,\n', '                    "output_img": output_img,\n                    "grid": grid,\n')
    ensure_offline_imports(official_models)
    replace_once(
        official_models,
        """    hoster_candidates = [
        _HuggingFaceModelHoster,
        _AIStudioModelHoster,
        _ModelScopeModelHoster,
        _BosModelHoster,
    ]
""",
        "    hoster_candidates = []\n",
    )
    for stem in ("aistudio_sdk", "huggingface_hub", "modelscope"):
        for path in (site_packages / stem, *site_packages.glob(f"{stem}-*.dist-info"), *site_packages.glob(f"{stem}_*.dist-info")):
            if path.is_dir():
                shutil.rmtree(path)
    result = {
        "schema_version": 1,
        "component": "paddlex",
        "version": "3.7.2",
        "patch_script": str(Path(__file__).name),
        "patch_script_sha256": sha256(Path(__file__)),
        "modified_files": [
            "vendor/paddlex/inference/models/image_unwarping/predictor.py",
            "vendor/paddlex/inference/pipelines/doc_preprocessor/pipeline.py",
            "vendor/paddlex/inference/utils/official_models.py",
        ],
        "modification_notice": "The CPU bundle disables automatic model hosters and preserves UVDoc ONNX grid output so OCR polygons can be restored to the original image coordinates.",
        "automatic_model_downloads": False,
        "uvdoc_grid_output": True,
    }
    Path(manifest).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("site_packages", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    apply(args.site_packages, args.manifest)


if __name__ == "__main__":
    main()

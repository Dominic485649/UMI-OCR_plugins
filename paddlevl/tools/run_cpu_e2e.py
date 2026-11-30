"""Run the packaged CPU OCR adapter against a real local image."""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


DLL_DIRECTORIES = []


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def add_runtime_paths(plugin_root, host_data_root):
    vendor = plugin_root / "vendor"
    paths = [vendor, plugin_root.parent, host_data_root / "py_src", host_data_root / "py_src" / "imports", host_data_root]
    for path in reversed(paths):
        if not path.is_dir():
            raise FileNotFoundError(f"Required runtime path is missing: {path}")
        sys.path.insert(0, str(path))
    if hasattr(os, "add_dll_directory"):
        for path in (vendor, *vendor.glob("*.libs"), vendor / "onnxruntime" / "capi", vendor / "pypdfium2_raw"):
            if path.is_dir():
                DLL_DIRECTORIES.append(os.add_dll_directory(str(path)))


def run(plugin_root, host_data_root, image):
    add_runtime_paths(plugin_root, host_data_root)
    import onnxruntime
    import paddleocr
    import paddlex
    from win32_PaddleOCRv6_CPU.api import Api, MODEL_DIRS

    providers = onnxruntime.get_available_providers()
    if "CPUExecutionProvider" not in providers:
        raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable")
    api = Api({"preprocessThreads": 1})
    started = time.monotonic()
    start_result = api.start(
        {
            "taskType": "document",
            "docOrientation": True,
            "undistort": "on",
            "textlineOrientation": "on",
            "longSide": 2560,
            "recBatchSize": 1,
            "scoreThreshold": 0.5,
        }
    )
    initialized = time.monotonic()
    if start_result:
        raise RuntimeError(start_result)
    try:
        result = api.runPath(str(image))
        finished = time.monotonic()
        if result.get("code") != 100 or not result.get("data"):
            raise RuntimeError(f"OCR returned no usable result: {result!r}")
        status = api.get_status()
        if status.get("runtime", {}).get("provider") != "CPUExecutionProvider":
            raise RuntimeError(f"Unexpected adapter runtime status: {status!r}")
        return {
            "schema_version": 1,
            "verification_date": datetime.now(timezone.utc).date().isoformat(),
            "test_type": "real_cpu_ocr_adapter_e2e",
            "inference_runtime": {
                "package": "onnxruntime",
                "version": onnxruntime.__version__,
                "providers": providers,
                "selected_provider": "CPUExecutionProvider",
                "cuda_or_paddle_fallback": False,
            },
            "adapter": {
                "package": "paddleocr",
                "version": paddleocr.__version__,
                "paddlex_version": paddlex.__version__,
                "models": list(MODEL_DIRS),
                "config": {
                    "doc_orientation": True,
                    "doc_unwarping": True,
                    "textline_orientation": True,
                },
            },
            "input": {"filename": image.name, "SHA256": sha256(image)},
            "result": {"code": result["code"], "text_count": len(result["data"])},
            "timing_seconds": {
                "initialization": round(initialized - started, 3),
                "total": round(finished - started, 3),
            },
            "execution": {
                "python_version": platform.python_version(),
                "python_executable_SHA256": sha256(Path(sys.executable)),
                "host_runtime": "Umi-OCR portable Python host mount",
            },
        }
    finally:
        api.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plugin-root", type=Path, required=True)
    parser.add_argument("--host-data-root", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for path in (args.plugin_root, args.host_data_root, args.input):
        if not path.exists():
            parser.error(f"missing required artifact: {path}")
    evidence = run(args.plugin_root.resolve(), args.host_data_root.resolve(), args.input.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False))


if __name__ == "__main__":
    main()

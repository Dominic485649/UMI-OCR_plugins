import json
import sys
import types
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "win32_PaddleOCRv6_CPU"
    manifest = json.loads((root / "umi-plugin.json").read_text("utf-8"))
    assert manifest["id"] == root.name
    assert manifest["capabilities"][0]["type"] == "ocr"
    assert manifest["conflicts"] == ["win32_PaddleOCRv6_CUDA"]
    assert "ONNX Runtime CPUExecutionProvider" in manifest["description"]
    assert manifest["runtime"]["closure_lock"] == "runtime.lock.json"
    assert (root / manifest["i18n"]).is_file()
    sys.path.insert(0, str(root.parent))
    sys.modules["plugin_i18n"] = types.SimpleNamespace(Translator=lambda *_args: lambda text: text)
    from win32_PaddleOCRv6_CPU.api import Api, MODEL_DIRS
    from win32_PaddleOCRv6_CPU.health import REQUIRED_MODELS, check

    assert tuple(MODEL_DIRS) == REQUIRED_MODELS
    assert tuple(MODEL_DIRS) == (
        "PP-LCNet_x1_0_doc_ori",
        "UVDoc",
        "PP-LCNet_x1_0_textline_ori",
        "PP-OCRv6_medium_det",
        "PP-OCRv6_medium_rec",
    )
    api_source = (root / "api.py").read_text("utf-8")
    assert 'engine="onnxruntime"' in api_source
    assert 'device="cpu"' in api_source
    assert "import paddle\n" not in api_source
    assert check()["ok"] is False
    assert Api({}).start({}).startswith("[Error]")
    print("CPU OCR plugin static regression passed.")


if __name__ == "__main__":
    main()

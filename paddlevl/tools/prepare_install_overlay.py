"""生成不覆盖宿主材料的 PaddleVL 安装覆盖层，不下载模型或依赖。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

PLUGIN = "win32_PaddleOCRVL_1_6"


def plain(path: Path, tree: bool = False) -> Path:
    path = path.absolute()
    for node in (path, *path.parents):
        if node.is_symlink() or node.is_junction():
            raise ValueError(f"拒绝链接或 junction：{node}")
    if tree:
        for node in path.rglob("*"):
            if node.is_symlink() or node.is_junction():
                raise ValueError(f"拒绝树内链接：{node}")
    return path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    staging, output, runtime_source, report = [plain(value) for value in (args.staging, args.output, args.runtime_source, args.report)]
    if not staging.is_relative_to(repo / "build") or not output.is_relative_to(repo / "build") or not report.is_relative_to(repo / "build/audit"):
        raise ValueError("暂存、输出和回执必须留在插件项目的构建工作目录。")
    if output.exists() or report.exists() or not report.parent.is_dir():
        raise ValueError("覆盖层和回执必须使用全新路径。")
    plain(staging, tree=True)
    plain(runtime_source, tree=True)
    plugin = staging / "UmiOCR-data/plugins" / PLUGIN
    manifest = json.loads((plugin / "umi-plugin.json").read_text("utf-8-sig"))
    version = (staging / "source/VERSION").read_text("utf-8-sig").strip()
    if manifest["id"] != PLUGIN or manifest["version"] != version:
        raise ValueError("版本或插件身份不一致。")
    lock = json.loads((plugin / "runtime.lock.json").read_text("utf-8-sig"))
    expected = {item["path"]: item["sha256"] for item in lock["files"]}
    actual = {path.relative_to(plugin).as_posix(): digest(path) for path in plugin.rglob("*") if path.is_file() and path.name != "runtime.lock.json"}
    if expected != actual:
        raise ValueError("插件运行时锁与实际文件不一致。")
    for node in plugin.rglob("*"):
        if node.suffix.lower() in {".gguf", ".mmproj", ".pdiparams"} or node.name.lower() == "llama-server.exe":
            raise ValueError(f"插件不得捆绑外部模型或服务：{node}")
    target_plugin = output / "UmiOCR-data/plugins" / PLUGIN
    shutil.copytree(plugin, target_plugin)
    licenses = output / "LICENSES/plugins" / PLUGIN
    shutil.copytree(staging / "LICENSES", licenses)
    records = licenses / "source-records"
    records.mkdir()
    for name in ("COPYING", "LICENSE", "NOTICE.md", "SOURCE-CODE.md"):
        shutil.copy2(staging / name, records / name)
    shutil.copy2(staging / "source/VERSION", records / "VERSION")
    shutil.copytree(staging / "source", records / "source")
    shutil.copytree(runtime_source / "third_party", records / "runtime-corresponding-source")
    for name in ("source-export.json", "VERSION"):
        if (runtime_source / name).is_file():
            shutil.copy2(runtime_source / name, records / f"runtime-input-{name}")
    for name in ("prepare_install_overlay.py", "run_paddlevl_real_e2e.py", "make_paddlevl_fixture.py"):
        shutil.copy2(repo / "tools" / name, records / "source/tools" / name)
    host_tools = repo.parent / "Umi-OCR/build/tools"
    for name in ("patch_paddlex_3_7_2.py", "package_tar_xz.py", "run_pip.py"):
        shutil.copy2(host_tools / name, records / "source/tools" / name)
    source_files = {path.relative_to(records / "source").as_posix(): digest(path) for path in (records / "source").rglob("*") if path.is_file()}
    provenance = {
        "schema_version": 1, "version": version, "plugin_id": PLUGIN,
        "created_utc": datetime.now(timezone.utc).isoformat(), "scope": "LOCAL_BUILD_ONLY",
        "public_release_authorized": False, "source_identity": "actual-file-sha256-not-git-head-only",
        "source_files": source_files, "runtime_input_source": str(runtime_source),
        "runtime_source_validation": "retained-input-materials-not-new-runtime-acceptance",
        "model_assets_bundled": False, "host_records_overwritten": False,
    }
    (records / "local-build.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", "utf-8")
    result = {"status": "PASS", "scope": "OVERLAY_AND_SOURCE_INTEGRITY_ONLY", "plugin_id": PLUGIN,
              "version": version, "output": str(output), "runtime_files_verified": len(actual),
              "source_files": len(source_files), "runtime_verified": False, "public_release_authorized": False}
    with report.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

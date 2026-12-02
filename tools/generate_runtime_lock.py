"""Hash every distributable file in a CPU plugin directory."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate(plugin_root, clean_compiled=False):
    plugin_root = Path(plugin_root).resolve()
    if not plugin_root.name.startswith("win32_"):
        raise RuntimeError(f"Refusing to lock a non-plugin directory: {plugin_root}")
    lock = plugin_root / "runtime.lock.json"
    forbidden = [path for path in plugin_root.rglob("*") if path.is_dir() and path.name == "__pycache__"]
    forbidden.extend(path for path in plugin_root.rglob("*.pyc") if path.is_file())
    if forbidden and clean_compiled:
        for path in sorted((path for path in forbidden if path.is_dir()), reverse=True):
            shutil.rmtree(path)
        for path in (path for path in forbidden if path.is_file()):
            path.unlink(missing_ok=True)
        forbidden = [path for path in plugin_root.rglob("*") if path.is_dir() and path.name == "__pycache__"]
        forbidden.extend(path for path in plugin_root.rglob("*.pyc") if path.is_file())
    if forbidden:
        raise RuntimeError("Remove compiled Python artifacts before locking: " + ", ".join(str(path) for path in forbidden))
    files = [
        {"path": path.relative_to(plugin_root).as_posix(), "sha256": sha256(path)}
        for path in sorted(plugin_root.rglob("*"))
        if path.is_file() and path != lock
    ]
    if not files:
        raise RuntimeError("Plugin directory is empty")
    lock.write_text(
        json.dumps({"schema_version": 1, "pluginId": plugin_root.name, "fileCount": len(files), "files": files}, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plugin_root", type=Path)
    parser.add_argument("--clean-compiled", action="store_true")
    args = parser.parse_args()
    generate(args.plugin_root, args.clean_compiled)


if __name__ == "__main__":
    main()

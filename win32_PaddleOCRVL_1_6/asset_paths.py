"""可信任务资产根检查；不允许资源写入经 symlink/junction 跳出的目录。"""
import os
from pathlib import Path
import stat

try:
    from .checks import tr
except ImportError:
    from checks import tr

MAX_JOB_BYTES = 1024 ** 3
MAX_ASSETS = 5000


def inventory(root, max_bytes=MAX_JOB_BYTES, max_assets=MAX_ASSETS):
    count = total = 0
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            item = Path(current) / name
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("ASSET_OUTPUT_INVALID: linked asset entry")
        for name in files:
            size = (Path(current) / name).stat().st_size
            count += 1
            total += size
            if (max_assets and count > max_assets) or total > max_bytes:
                raise ValueError("ASSET_OUTPUT_BUDGET: existing job assets exceed budget")
    return total, count


def encode_illustration(image):
    """Only the final exported illustration is lossy. Never substitute a different encoder."""
    import imagecodecs
    import numpy as np
    from PIL import Image
    if not imagecodecs.JPEGLI.available:
        raise RuntimeError(tr("JPEGLI_UNAVAILABLE: 请更新 Umi-OCR 本体以启用 JPEGli 插图导出。"))
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    elif image.mode != "RGB":
        image = image.convert("RGB")
    return imagecodecs.jpegli_encode(np.asarray(image), level=95)


def output_root(value):
    root = Path(value)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("ASSET_OUTPUT_INVALID: assetOutputRoot must be an absolute owned directory")
    # 检查整个既有祖先链，包括目标自身；不能只比较字符串前缀。
    for current in reversed((root, *root.parents)):
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("ASSET_OUTPUT_INVALID: reparse point in asset output directory")
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("ASSET_OUTPUT_INVALID: asset output ancestor is not a directory")
    if not root.parent.is_dir():
        raise ValueError("ASSET_OUTPUT_INVALID: job directory must already exist")
    root.mkdir(exist_ok=True)
    if os.path.normcase(str(root.absolute())) != os.path.normcase(str(root.resolve(strict=True))):
        raise ValueError("ASSET_OUTPUT_INVALID: asset output escapes its owned directory")
    return root

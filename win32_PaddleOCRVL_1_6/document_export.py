"""Render structured pages in source coordinates, without another recognition pass."""
from bisect import bisect_right
from contextlib import ExitStack
from html.parser import HTMLParser
from io import BytesIO
from itertools import accumulate
from math import ceil, floor
import json
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    # The portable interpreter runs with an isolated search path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from win32_PaddleOCRVL_1_6.checks import tr
    from win32_PaddleOCRVL_1_6.asset_paths import encode_illustration
else:
    from .checks import tr
    from .asset_paths import encode_illustration


class _TableRows(HTMLParser):
    """Keep cell addresses (including merged cells) instead of spacing columns with blanks."""

    def __init__(self):
        super().__init__()
        self.cells = []
        self.occupied = {}
        self.rows = self.cols = 0
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows += 1
            self.column = 0
        elif tag in ("td", "th") and self.rows:
            self.cell = []
            spans = dict(attrs)
            self.colspan = self._span(spans.get("colspan"), 1000)
            self.rowspan = self._span(spans.get("rowspan"), 65534)
        elif tag == "br" and self.cell is not None:
            self.cell.append("\n")

    @staticmethod
    def _span(value, maximum):
        if not value or not value.isascii() or not value.isdecimal():
            return 1
        digits = value.lstrip("0") or "1"
        return maximum if len(digits) > len(str(maximum)) else min(maximum, int(digits))

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            while self.occupied.get(self.column, 0) >= self.rows:
                self.column += 1
            end = self.column + self.colspan
            if self.rowspan > 1:
                for col in range(self.column, end):
                    self.occupied[col] = self.rows + self.rowspan - 1
            self.cells.append((self.column, self.rows - 1, end, self.rows - 1 + self.rowspan,
                               "".join(self.cell).strip()))
            self.cols = max(end, self.cols)
            self.column = end
            self.cell = None


_PICTURE_LABELS = {"figure", "image", "chart", "seal", "header_image", "footer_image"}


def is_picture(block):
    return block.get("category") in _PICTURE_LABELS or block.get("label") in _PICTURE_LABELS


def _regions(block, box):
    text = str(block.get("content") or "").expandtabs(4)
    if (block.get("table") or block.get("category") == "table") and "<tr" in text.lower():
        table = _TableRows()
        table.feed(text)
        table.close()
        if table.cells:
            w, h = box.width / table.cols, box.height / table.rows
            for left, top, right, bottom, value in table.cells:
                cell = type(box)(box.x0 + left*w, box.y0 + top*h,
                                 box.x0 + right*w, box.y0 + min(bottom, table.rows)*h)
                yield value, cell, True
            return
    yield text, box, block.get("category") in ("figure", "caption", "formula", "seal")


def _fit_text(font, text, box, centered=False, wrap_lines=True):
    """Fit one uniform size per region, respecting explicit line breaks and glyph advances."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines or box.is_empty:
        return
    # Leave a small inset for PDF coordinate and glyph advance rounding.
    padding = min(box.width * 0.04, max(0.5, box.width * 0.0025))
    width, height = box.width - padding * 2, box.height * 0.995
    ascent, descent = font.ascender, font.descender
    if any(not font.has_glyph(ord(char)) for char in set(text) if not char.isspace()):
        # TextWriter can switch to a taller symbol font (e.g. a checkbox).
        ascent, descent = max(ascent, 1.1), min(descent, -0.65)
    em = ascent - descent
    runs = [(line, list(accumulate(font.char_lengths(line, fontsize=1), initial=0.0))) for line in lines]
    widest = max(offsets[-1] for _, offsets in runs)
    if not widest:
        return

    def wrap(size):
        limit = width / size
        result = []
        for line, offsets in runs:
            start = 0
            while start < len(line):
                end = bisect_right(offsets, offsets[start] + limit + 1e-7, start + 1) - 1
                if end <= start or (len(result) + 1) * em * size > height + 1e-7:
                    return None
                # Prefer a word boundary for Latin prose. Long identifiers must still fit.
                if end < len(line) and line[end-1].isascii() and line[end-1].isalnum() and line[end].isalnum():
                    space = line.rfind(" ", start + 1, end)
                    if space > start + (end - start) * 0.6:
                        end = space + 1
                result.append((line[start:end], offsets[end] - offsets[start]))
                start = end
                while start < len(line) and line[start] == " ":
                    start += 1
        return result

    upper = height / (em * len(runs))
    size = min(upper, width / widest)
    fitted = [(line, offsets[-1]) for line, offsets in runs]
    # Wrapping only helps if another complete baseline fits at a larger size.
    upper = height / (em * (len(runs) + 1))
    if wrap_lines and upper > size:
        for _ in range(15):
            trial = (size + upper) / 2
            attempt = wrap(trial)
            if attempt is None:
                upper = trial
            else:
                size, fitted = trial, attempt
    step = box.height / len(fitted)
    baseline = box.y0 + (step - em * size) / 2 + ascent * size
    for i, (line, advance) in enumerate(fitted):
        x = box.x0 + ((box.width - size * advance) / 2 if centered else padding)
        yield (x, baseline + i * step), line, size


def _layout(item, rect, font, source_page=None):
    import pymupdf as fitz
    width, height = float(item["width"]), float(item["height"])
    sx, sy = rect.width / width, rect.height / height
    blocks = item.get("sourceBlocks", item.get("blocks")) or [
        {"content": item.get("text"), "bbox": [[0, 0], [width, height]]}]
    for block in blocks:
        points = block.get("bbox")
        if not points:
            continue
        xs, ys = zip(*points)
        box = fitz.Rect(min(xs)*sx, min(ys)*sy, max(xs)*sx, max(ys)*sy) & rect
        if box.is_empty:
            continue
        if is_picture(block):
            # The crop exists independently of OCR and Markdown asset settings.
            text = str(block.get("content") or "").expandtabs(4)
            if not text.strip() and source_page is not None:
                text = source_page.get_textbox(box * source_page.derotation_matrix)
            # A synthetic newline can prevent a PDF reader finding a complete picture label.
            yield box, text, list(_fit_text(font, text, box, centered=True, wrap_lines=False)), True
        else:
            for text, region, centered in _regions(block, box):
                if text.strip():
                    yield region, text, list(_fit_text(font, text, region, centered)), False


def _put_picture(page, box, source_page, frame, *, background=False):
    if source_page is not None:
        import pymupdf as fitz
        # OCR boxes and pixmap clips both use displayed coordinates, including rotation.
        # Cap unusually large artwork at 16 MP so a poster cannot exhaust the worker.
        scale = min(300 / 72, 6000 / max(box.width, box.height),
                    (16_000_000 / (box.width * box.height)) ** 0.5)
        pixels = source_page.get_pixmap(clip=box, matrix=fitz.Matrix(scale, scale), alpha=False)
        from PIL import Image
        with Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples) as image:
            page.insert_image(box, stream=encode_illustration(image), keep_proportion=False)
    else:
        sx, sy = frame.width / page.rect.width, frame.height / page.rect.height
        bounds = (max(0, floor(box.x0 * sx)), max(0, floor(box.y0 * sy)),
                  min(frame.width, ceil(box.x1 * sx)), min(frame.height, ceil(box.y1 * sy)))
        with ExitStack() as stack, BytesIO() as buffer:
            crop = frame if box == page.rect else stack.enter_context(frame.crop(bounds))
            if background:
                crop.save(buffer, format="PNG", compress_level=1)
                encoded = buffer.getvalue()
            else:
                encoded = encode_illustration(crop)
            page.insert_image(box, stream=encoded, keep_proportion=False)


def _put_text(page, layout, font, layered, native, pictures):
    import pymupdf as fitz
    transform = page.derotation_matrix
    rotation = page.rotation
    writers = {}
    for box, text, lines, picture in layout:
        if not lines:
            continue
        if native is not None:
            existing = page.get_textbox(box * transform, textpage=native)
            if existing and "".join(text.split()) in "".join(existing.split()):
                continue
        # A model can also emit separate labels nested inside a figure.
        hidden = layered or picture or any(area.contains(box) for area in pictures)
        if hidden not in writers:
            writers[hidden] = fitz.TextWriter(page.rect)
        for point, line, size in lines:
            writers[hidden].append(point, line, font=font, fontsize=size)
    for hidden, writer in writers.items():
        # From displayed bottom-left coordinates to the native, unrotated PDF page.
        w, h = page.rect.width, page.rect.height
        # TextWriter translates by the top crop margin plus the change in height.
        # Our native PDF origin instead needs the bottom margin.
        crop = page.cropbox
        dy = (page.mediabox.y1 - crop.y1) - (crop.y1 - h)
        matrix = {0: fitz.Matrix(1, 0, 0, 1, 0, dy),
                  90: fitz.Matrix(0, 1, -1, 0, h, dy),
                  180: fitz.Matrix(-1, 0, 0, -1, w, h + dy),
                  270: fitz.Matrix(0, -1, 1, 0, 0, w + dy)}[rotation]
        writer.write_text(page, render_mode=3 if hidden else 0, matrix=matrix)


def write_pdfs(paths, source, pages):
    """Lay out once for both outputs. Take the native text snapshot before inserting OCR."""
    import pymupdf as fitz

    with ExitStack() as stack:
        original = None
        if source.suffix.lower() == ".pdf" and ("layered" in paths or source.is_file()):
            original = stack.enter_context(fitz.open(source))
        outputs = {name: stack.enter_context(fitz.open()) for name in paths}
        font = fitz.Font("cjk")
        for item in pages:
            width, height = float(item["width"]), float(item["height"])
            index = int(item["page"]) - 1
            if width <= 0 or height <= 0 or index < 0:
                raise ValueError(tr("解析结果中的页面尺寸或页码无效。"))
            source_page = None
            if original is not None:
                if index >= len(original):
                    raise ValueError(tr("原文档已更改，找不到对应页。"))
                source_page = original[index]
                width, height = source_page.rect.br
            rect = fitz.Rect(0, 0, width, height)
            layout = list(_layout(item, rect, font, source_page))
            pictures = [box for box, _, _, picture in layout if picture]
            with ExitStack() as page_stack:
                frame = None
                if source_page is None and ("layered" in outputs or pictures):
                    if not source.is_file():
                        raise FileNotFoundError(source)
                    from py_src.document.image_input import image_frame
                    frame, _ = image_frame(source, index)
                    page_stack.enter_context(frame)
                for name, output in outputs.items():
                    layered = name == "layered"
                    native = None
                    if layered and source_page is not None:
                        output.insert_pdf(original, from_page=index, to_page=index)
                        page = output[-1]
                        native = page.get_textpage()
                    else:
                        page = output.new_page(width=width, height=height)
                        for box in ([page.rect] if layered else pictures):
                            _put_picture(page, box, source_page, frame, background=layered)
                    _put_text(page, layout, font, layered, native, pictures)
        for name, output in outputs.items():
            output.subset_fonts()
            output.save(paths[name], garbage=1, deflate=True)


def write_pdf(path, source, pages, layered):
    write_pdfs({"layered" if layered else "text": path}, source, pages)


def export_pdfs(paths, source, pages):
    """Keep PDF operations isolated from the host's concurrent document preview."""
    runtime = Path(__file__).resolve().parents[2] / "runtime" / "python.exe"
    if not runtime.is_file():
        runtime = Path(sys.executable)
        if not runtime.stem.lower().startswith("python"):
            raise RuntimeError(tr('PaddleOCR-VL 瘦包缺少配套本体的 Python 运行时，请完整重装。'))
    # Avoid sending raw predictions, embedded resources and duplicate page text.
    records = []
    for page in pages:
        blocks = page.get("sourceBlocks", page.get("blocks")) or []
        records.append({"page": page["page"], "width": page["width"], "height": page["height"],
                        "text": "" if blocks else page.get("text"),
                        "blocks": [{k: block.get(k) for k in ("content", "category", "label", "bbox")} |
                                   {"table": bool(block.get("table"))} for block in blocks]})
    request = [{key: str(path) for key, path in paths.items()}, str(source), records]
    job = subprocess.run([str(runtime), "-I", "-B", "-X", "utf8", str(Path(__file__).resolve())],
                         input=json.dumps(request, ensure_ascii=False, allow_nan=False).encode(),
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if job.returncode:
        detail = job.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f"PDF worker exit {job.returncode}")


if __name__ == "__main__":
    destinations, source_path, page_data = json.load(sys.stdin)
    write_pdfs(destinations, Path(source_path), page_data)

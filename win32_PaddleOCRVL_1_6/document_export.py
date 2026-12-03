"""Write structured pages in their original order without running recognition again."""
import csv
from .checks import tr
from contextlib import ExitStack
from html.parser import HTMLParser
from io import BytesIO


class _TableRows(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.occupied = {}
        self.cell = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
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
            row = self.rows[-1]
            while self.occupied.get(len(row), 0) >= len(self.rows):
                row.append("")
            if self.rowspan > 1:
                for col in range(len(row), len(row) + self.colspan):
                    self.occupied[col] = len(self.rows) + self.rowspan - 1
            row.extend(["".join(self.cell).strip(), *([""] * (self.colspan - 1))])
            self.cell = None


def block_rows(block):
    content = str(block.get("content") or "")
    if (block.get("table") or block.get("category") == "table") and "<tr" in content.lower():
        parser = _TableRows()
        parser.feed(content)
        parser.close()
        if parser.rows:
            return parser.rows
    return [[content]]


def write_csv(path, pages):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([tr("页码"), tr("区域类型"), tr("内容（表格按列展开）")])
        for page in pages:
            blocks = page.get("sourceBlocks", page.get("blocks")) or [{"content": page.get("text") or ""}]
            for block in blocks:
                for row in block_rows(block):
                    writer.writerow([page["page"], block.get("categoryName", ""), *row])


def write_pdf(path, source, pages, layered):
    import pymupdf as fitz

    with ExitStack() as stack:
        original = stack.enter_context(fitz.open(source)) if layered and source.suffix.lower() == ".pdf" else None
        output = stack.enter_context(fitz.open())
        font = fitz.Font("cjk")
        for item in pages:
            width, height = float(item["width"]), float(item["height"])
            index = int(item["page"]) - 1
            if width <= 0 or height <= 0 or index < 0:
                raise ValueError(tr("解析结果中的页面尺寸或页码无效。"))
            if original is not None:
                if index >= len(original):
                    raise ValueError(tr("原文档已更改，找不到对应页。"))
                output.insert_pdf(original, from_page=index, to_page=index)
                page = output[-1]
            else:
                page = output.new_page(width=width, height=height)
                if layered:
                    from py_src.document.image_input import image_frame
                    image, _ = image_frame(source, index)
                    with image, BytesIO() as buffer:
                        image.save(buffer, format="PNG")
                        page.insert_image(page.rect, stream=buffer.getvalue())
            sx, sy = page.rect.width / width, page.rect.height / height
            blocks = item.get("sourceBlocks", item.get("blocks")) or [{"content": item.get("text"), "bbox": [[0, 0], [width, height]]}]
            for block in blocks:
                lines = [line for row in block_rows(block) for line in "    ".join(row).splitlines() if line.strip()]
                points = block.get("bbox")
                if not lines or not points:
                    continue
                xs, ys = zip(*points)
                box = fitz.Rect(min(xs)*sx, min(ys)*sy, max(xs)*sx, max(ys)*sy) & page.rect
                if box.is_empty:
                    continue
                if original is not None:
                    native = page.get_textbox(box * page.derotation_matrix)
                    if native and "".join("".join(lines).split()) in "".join(native.split()):
                        continue
                page.insert_font(fontname="ocrfont", fontbuffer=font.buffer)
                step = box.height / len(lines)
                for n, line in enumerate(lines):
                    size = min(step / (font.ascender - font.descender), box.width / max(font.text_length(line, fontsize=1), 0.01))
                    baseline = fitz.Point(box.x0, box.y0 + n * step + font.ascender * size)
                    page.insert_text(baseline * page.derotation_matrix, line, fontname="ocrfont", fontsize=size,
                                     rotate=page.rotation, render_mode=3 if layered else 0)
        output.subset_fonts()
        output.save(path, garbage=3, deflate=True)

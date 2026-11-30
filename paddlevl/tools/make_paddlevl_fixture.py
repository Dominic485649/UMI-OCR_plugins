"""Create deterministic complex-document pages for local Pipeline acceptance."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1] / "build" / "artifacts"
FONT = Path(r"C:\Windows\Fonts\msyh.ttc")


def font(size, bold=False):
    candidate = Path(r"C:\Windows\Fonts\msyhbd.ttc") if bold else FONT
    return ImageFont.truetype(str(candidate), size)


def make_page(path, size):
    width, height = size
    scale = width / 2480
    px = lambda value: round(value * scale)
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    margin = px(150)

    draw.text((margin, px(100)), "PaddleOCR-VL 1.6 文档解析验收报告", fill="#10243e", font=font(px(72), True))
    draw.text((margin, px(205)), "复杂版面 · 表格 · 公式 · 图表 · 图片区域", fill="#47647f", font=font(px(34)))
    draw.line((margin, px(270), width - margin, px(270)), fill="#366a9f", width=px(4))

    draw.text((margin, px(330)), "1. 摘要", fill="#10243e", font=font(px(48), True))
    paragraphs = [
        "本页用于验证完整文档 Pipeline。系统应先完成版面检测与区域裁剪，再分别识别正文、表格、公式和图表，",
        "最后按照阅读顺序重组为纯文本、Markdown 与结构化 JSON；不得把整页压缩后作为单次 VLM 请求。",
    ]
    for index, line in enumerate(paragraphs):
        draw.text((margin, px(420 + index * 60)), line, fill="#20252b", font=font(px(31)))

    draw.text((margin, px(590)), "2. 运行指标", fill="#10243e", font=font(px(48), True))
    table_x, table_y, table_w, row_h = margin, px(680), width - 2 * margin, px(82)
    columns = [0, 0.31, 0.55, 0.76, 1]
    rows = [
        ("模式", "视觉预算", "上下文", "目标"),
        ("文字识别", "2048 tokens", "8192", "文本 + polygon"),
        ("文档解析", "区域动态预算", "8192", "Markdown + JSON"),
        ("版面检测", "原始页面", "GPU:0", "阅读顺序"),
    ]
    for row in range(len(rows) + 1):
        y = table_y + row * row_h
        draw.line((table_x, y, table_x + table_w, y), fill="#51697d", width=px(3))
    for fraction in columns:
        x = table_x + round(table_w * fraction)
        draw.line((x, table_y, x, table_y + len(rows) * row_h), fill="#51697d", width=px(3))
    draw.rectangle((table_x, table_y, table_x + table_w, table_y + row_h), fill="#dcecf8", outline="#51697d", width=px(3))
    for row_index, values in enumerate(rows):
        for column_index, value in enumerate(values):
            x = table_x + round(table_w * columns[column_index]) + px(20)
            y = table_y + row_index * row_h + px(20)
            draw.text((x, y), value, fill="#17232d", font=font(px(28), row_index == 0))

    formula_y = table_y + len(rows) * row_h + px(100)
    draw.text((margin, formula_y), "3. 公式", fill="#10243e", font=font(px(48), True))
    draw.rounded_rectangle(
        (margin, formula_y + px(80), width - margin, formula_y + px(235)),
        radius=px(20), fill="#f5f7fa", outline="#9aa9b5", width=px(2),
    )
    draw.text(
        (px(590), formula_y + px(125)),
        "E = mc²        f(x) = ∫₀¹ x² dx = 1/3        a² + b² = c²",
        fill="#111820", font=font(px(42)),
    )

    chart_y = formula_y + px(320)
    draw.text((margin, chart_y), "4. 图表与图片", fill="#10243e", font=font(px(48), True))
    chart = (margin, chart_y + px(90), px(1120), chart_y + px(690))
    draw.rectangle(chart, fill="#fbfcfd", outline="#6d7f8d", width=px(3))
    left, top, right, bottom = chart
    draw.line((left + px(100), bottom - px(80), right - px(60), bottom - px(80)), fill="#334b5f", width=px(4))
    draw.line((left + px(100), top + px(60), left + px(100), bottom - px(80)), fill="#334b5f", width=px(4))
    values = [38, 62, 79, 91]
    colors = ["#4d85bd", "#56a18a", "#e3a64f", "#d76767"]
    for index, value in enumerate(values):
        x1 = left + px(180 + index * 205)
        y1 = bottom - px(80 + value * 4)
        draw.rectangle((x1, y1, x1 + px(120), bottom - px(80)), fill=colors[index])
        draw.text((x1 + px(25), y1 - px(45)), str(value), fill="#263849", font=font(px(25), True))
        draw.text((x1 + px(22), bottom - px(65)), f"Q{index + 1}", fill="#263849", font=font(px(24)))
    draw.text((left + px(350), top + px(20)), "区域识别成功率 (%)", fill="#263849", font=font(px(30), True))

    photo = (px(1290), chart_y + px(90), width - margin, chart_y + px(690))
    draw.rounded_rectangle(photo, radius=px(24), fill="#dff0f3", outline="#6d7f8d", width=px(3))
    pleft, ptop, pright, pbottom = photo
    draw.ellipse((pleft + px(80), ptop + px(70), pleft + px(250), ptop + px(240)), fill="#ffd77a")
    draw.polygon(
        [(pleft + px(50), pbottom - px(60)), (pleft + px(360), ptop + px(210)),
         (pleft + px(590), pbottom - px(60))], fill="#79a575"
    )
    draw.polygon(
        [(pleft + px(390), pbottom - px(60)), (pleft + px(650), ptop + px(300)),
         (pright - px(40), pbottom - px(60))], fill="#4f7d69"
    )
    draw.text((pleft + px(230), pbottom - px(45)), "示意图片：山地与日出", fill="#253b45", font=font(px(25)))

    footer_y = height - px(210)
    draw.line((margin, footer_y, width - margin, footer_y), fill="#b1bec8", width=px(2))
    draw.text((margin, footer_y + px(45)), "验收要求：保留区域类别、坐标、ID、阅读顺序、表格 HTML、公式 LaTeX 与图片资源。", fill="#536573", font=font(px(27)))
    draw.text((width - px(310), footer_y + px(100)), "第 1 页", fill="#536573", font=font(px(25)))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)


if __name__ == "__main__":
    make_page(ROOT / "paddlevl-complex-document.png", (2480, 3508))
    make_page(ROOT / "paddlevl-complex-document-4k.png", (3840, 5432))
    print(ROOT)

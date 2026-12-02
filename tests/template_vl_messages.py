"""本轮一次性结构化模板迁移/审计器：仅变更已列明的 VL Python 字符串表达式。"""
import argparse
import ast
import json
from pathlib import Path
import re

FILES = ("checks.py", "runtime.py", "worker.py", "api.py", "ocr_api.py", "page.py", "health.py", "budgets.py")
HAN = re.compile(r"[㐀-鿿]")


def has_han(node):
    return any(isinstance(item, ast.Constant) and isinstance(item.value, str) and HAN.search(item.value) for item in ast.walk(node))


def is_translation(node):
    return isinstance(node, ast.Call) and (isinstance(node.func, ast.Name) and node.func.id == "tr" or isinstance(node.func, ast.Attribute) and node.func.attr == "tr")


def name_for(node):
    if isinstance(node, ast.Name):
        return {"exc":"error", "source":"path", "source_name":"name", "block_id":"region"}.get(node.id, node.id.lower())
    if isinstance(node, ast.Attribute):
        return node.attr.lower()
    if isinstance(node, ast.Subscript):
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return re.sub(r"\W+", "_", node.slice.value) or "value"
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "basename":
            return "filename"
        if isinstance(node.func, ast.Attribute) and node.func.attr == "join":
            return "items"
        if node.args:
            return name_for(node.args[0])
    if isinstance(node, ast.BinOp):
        return name_for(node.left)
    return "value"


def translated(node):
    keywords, used = [], set()
    def field(value, conversion=-1, spec=None):
        name = name_for(value)
        name = re.sub(r"\W", "_", name)
        if not name or not name[0].isalpha() or name in ("class", "return", "from", "type"):
            name = "value"
        base, number = name, 2
        while name in used:
            name = base + str(number)
            number += 1
        used.add(name)
        keywords.append(ast.keyword(arg=name, value=value))
        suffix = "!" + chr(conversion) if conversion != -1 else ""
        if spec is not None:
            if not isinstance(spec, ast.JoinedStr) or any(not isinstance(p, ast.Constant) for p in spec.values):
                raise ValueError("dynamic format spec requires manual migration")
            suffix += ":" + "".join(str(p.value) for p in spec.values)
        return "{" + name + suffix + "}"
    def segment(value):
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value.replace("{", "{{").replace("}", "}}")
        if isinstance(value, ast.JoinedStr):
            return "".join(field(v.value, v.conversion, v.format_spec) if isinstance(v, ast.FormattedValue) else segment(v) for v in value.values)
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add):
            return segment(value.left) + segment(value.right)
        return field(value)
    if isinstance(node, ast.Constant):
        template = node.value
    else:
        template = segment(node)
    return ast.Call(func=ast.Name(id="tr", ctx=ast.Load()), args=[ast.Constant(template)], keywords=keywords), template


def migrate(path):
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            docstrings.add(id(node.body[0].value))
    replacements, templates = [], []
    lines = text.encode("utf-8").splitlines(keepends=True)
    offsets, total = [], 0
    for line in lines:
        offsets.append(total)
        total += len(line)
    def visit(node, parent=None):
        if id(node) in docstrings or is_translation(node):
            return
        # 错误分类的匹配词是协议内部语义，不翻译；不是展示文案。
        if isinstance(node, ast.FunctionDef) and node.name in ("_error_type", "tr"):
            return
        candidate = isinstance(node, (ast.Constant, ast.JoinedStr)) or isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
        if candidate and has_han(node):
            if isinstance(parent, ast.Compare):
                return
            replacement, template = translated(node)
            start = offsets[node.lineno - 1] + node.col_offset
            end = offsets[node.end_lineno - 1] + node.end_col_offset
            replacements.append((start, end, ast.unparse(replacement).encode("utf-8")))
            templates.append(template)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, node)
    visit(tree)
    raw = text.encode("utf-8")
    for start, end, value in sorted(replacements, reverse=True):
        raw = raw[:start] + value + raw[end:]
    updated = raw.decode("utf-8")
    if replacements and path.name not in ("checks.py", "worker.py", "runtime.py", "budgets.py"):
        updated = updated.replace("from . import checks\n", "from . import checks\nfrom .checks import tr\n", 1)
        updated = updated.replace("from . import checks, asset_paths\n", "from . import checks, asset_paths\nfrom .checks import tr\n", 1)
    ast.parse(updated)
    path.write_text(updated, encoding="utf-8", newline="\n")
    return {"file":str(path), "expressions":len(replacements), "templates":templates}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plugin", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = [migrate(args.plugin / name) for name in FILES]
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({item["file"]: item["expressions"] for item in report}, ensure_ascii=False, indent=2))

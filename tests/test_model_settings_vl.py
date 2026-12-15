"""VL 定向 mock 回归：不加载 Paddle/GPU，不读取真实桌面数据。"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class VLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from win32_PaddleOCRVL_1_6 import checks, runtime, worker, budgets
        cls.checks, cls.runtime, cls.worker, cls.budgets = checks, runtime, worker, budgets

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=WORK_ROOT)
        self.root = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        self.addCleanup(setattr, self.worker, "_task_deadline", float("inf"))
        self.addCleanup(setattr, self.worker, "_request_timeout", 120)
        self.addCleanup(self.worker._generation_signals.clear)
        self.addCleanup(setattr, self.worker, "_asset_output_root", None)
        self.worker._task_deadline = float("inf")
        self.worker._asset_output_bytes = self.worker._asset_output_count = 0
        self.worker._asset_budget_exhausted = False

    def bundle(self):
        plugin = self.root / "plugin"
        runtime = plugin / "resources" / "llama.cpp"
        runtime.mkdir(parents=True)
        files = {"llama-server.exe": b"exe", "ggml-cuda.dll": b"dll", "licenses/LICENSE": b"license"}
        for name, content in files.items():
            path = runtime / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        manifest = {"schemaVersion": 1, "identity": {"commit": "a" * 40, "cudaToolkit": "13.4.92", "architectures": ["75", "89"], "buildOptions": {"GGML_CUDA": "ON"}},
            "files": [{"path": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()} for name, content in files.items()]}
        (runtime / "runtime-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return plugin, runtime, manifest

    def image(self, size=(80, 40), name="input.png"):
        from PIL import Image
        target = self.root / name
        Image.new("RGB", size, "white").save(target)
        return target

    def test_cached_multiformat_export(self):
        import fitz
        from win32_PaddleOCRVL_1_6.page import StructuredDocumentPage
        source = self.root / "报告.pdf"
        with fitz.open() as original:
            original.new_page(width=200, height=300)
            rotated = original.new_page(width=240, height=340)
            rotated.draw_rect(fitz.Rect(20, 20, 150, 90), fill=(0, 0.4, 1))
            rotated.set_cropbox(fitz.Rect(10, 10, 220, 320))
            rotated.set_rotation(90)
            original.new_page()
            original.save(source)
        with fitz.open(source) as original:
            rect = original[1].rect
            background = original[1].get_pixmap().samples
        block = {"bbox": [[40, 20], [320, 20], [320, 90], [40, 90]], "content": "Hello 中文"}
        table = {"category": "table", "content": '<table><tr><td rowspan="2">A,B</td><td colspan="2">第二列</td></tr><tr><td>C</td><td>D</td></tr></table>',
                 "bbox": [[40, 95], [320, 95], [320, 140], [40, 140]]}
        pages = [{"page": 2, "width": rect.width * 2, "height": rect.height * 2,
                  "blocks": [block, table], "text": block["content"], "markdown": block["content"]},
                 {"page": 3, "width": 595, "height": 842, "blocks": [], "text": "", "markdown": ""}]
        result = {"code": 100, "metadata": {"source": str(source)}, "data": {"pages": pages},
                  "markdown": "## Hello 中文"}
        controller = StructuredDocumentPage("test", None)
        formats = ["md", "json", "jsonl", "layered", "text"]
        exported = controller.exportResult(result, "", {"formats": formats, "ignoreBlank": True})
        self.assertTrue(exported["ok"], exported)
        dest = source.parent / "报告"
        self.assertEqual(len(list(dest.iterdir())), 5)
        self.assertEqual(json.loads((dest/"报告.jsonl").read_text("utf8"))["page"], 2)
        self.assertEqual(len(json.loads((dest/"报告.json").read_text("utf8"))["data"]["pages"]), 1)
        self.assertEqual((dest/"报告.md").read_text("utf8"), "## Hello 中文")
        self.assertFalse(controller.exportResult(result, dest, {"formats": ["csv"]})["ok"])
        self.assertFalse((dest/"报告.csv").exists())
        with fitz.open(dest/"报告.layered.pdf") as pdf:
            self.assertEqual(len(pdf), 1)
            self.assertEqual(pdf[0].get_pixmap().samples, background)
            hits = pdf[0].search_for("Hello")
            self.assertTrue(hits)
            position = hits[0] * pdf[0].rotation_matrix
            self.assertAlmostEqual(position.x0, 20, delta=2)
            self.assertLess(position.y1, 47)
        with fitz.open(dest/"报告.text.pdf") as pdf:
            self.assertIn("中文", pdf[0].get_text())
            self.assertFalse(pdf[0].get_images())
        self.assertTrue(controller.exportResult(result, "", {"formats": ["layered"], "ignoreBlank": False})["ok"])
        with fitz.open(dest/"报告.layered.pdf") as pdf:
            self.assertEqual(len(pdf), 2)
        before = (dest/"报告.md").read_bytes()
        source.unlink()
        result["markdown"] = "new"
        self.assertFalse(controller.exportResult(result, dest, {"formats": ["md","layered"]})["ok"])
        self.assertEqual((dest/"报告.md").read_bytes(), before)
        self.assertFalse(controller.exportResult(result, dest, {"formats": []})["ok"])

    def test_pdf_wrap_bounds_and_crop_rotation(self):
        import pymupdf as fitz
        from win32_PaddleOCRVL_1_6.document_export import write_pdfs
        source = self.root / "original.pdf"
        paths = {name: self.root / (name + ".pdf") for name in ("text", "layered")}
        pages = []
        with fitz.open() as doc:
            for angle in (0, 90, 180, 270):
                p = doc.new_page(width=240, height=340)
                p.set_cropbox(fitz.Rect(18, 28, 222, 301))
                p.set_rotation(angle)
                p.draw_rect(fitz.Rect(40, 20, 109, 112), fill=(0.2, 0.4, 0.8))
                pages.append({"width": p.rect.width * 2, "height": p.rect.height * 2, "page": len(doc),
                              "blocks": [{"content": "wrong merged text", "bbox": [[0, 0], [45, 45]]}],
                              "sourceBlocks": [{"content": "微控制器的应用开发和寄存器的配置" * 3,
                                                "bbox": [[40, 30], [320, 144]]},
                                               {"content": "☑ Board Support", "bbox": [[40, 160], [176, 186]]}]})
            doc.save(source)
        write_pdfs(paths, source, pages)
        with fitz.open(source) as original, fitz.open(paths["layered"]) as layered, fitz.open(paths["text"]) as text:
            for a, b, c in zip(original, layered, text, strict=True):
                self.assertEqual(a.get_pixmap().samples, b.get_pixmap().samples)
                self.assertEqual(b.rect, c.rect)
                for page in (b, c):
                    lines = [l for block in page.get_text("dict", flags=0)["blocks"] for l in block["lines"]]
                    self.assertGreaterEqual(len(lines), 4)
                    self.assertIn("☑", page.get_text())
                    self.assertNotIn("wrong", page.get_text())
                    for line in lines:
                        box = fitz.Rect(line["bbox"]) * page.rotation_matrix
                        if box.y0 < 75:
                            self.assertTrue(fitz.Rect(20, 15, 160, 72).contains(box), box)
                            self.assertGreater(line["spans"][0]["size"], 8)
                        else:
                            self.assertTrue(fitz.Rect(20, 80, 88, 93).contains(box), box)

    def test_pdf_figures_show_jpegli_with_searchable_labels(self):
        import pymupdf as fitz
        from win32_PaddleOCRVL_1_6.document_export import write_pdfs
        source = self.root / "figures.pdf"
        paths = {name: self.root / (name + ".pdf") for name in ("text", "layered")}
        pages, boxes = [], []
        with fitz.open() as doc:
            for angle in (0, 90, 180, 270):
                p = doc.new_page(width=270, height=320)
                p.set_cropbox(fitz.Rect(15, 24, 251, 300))
                p.draw_rect(p.rect, fill=(1, 0, 0), color=None)
                region = fitz.Rect(30, 40, 160, 112)
                p.draw_rect(region, fill=(0, 0, 1), color=None)
                p.set_rotation(angle)
                box = region * p.rotation_matrix
                boxes.append(box)
                pages.append({"page": len(doc), "width": p.rect.width * 2, "height": p.rect.height * 2,
                              "blocks": [{"content": "stale", "bbox": [[0, 0], [50, 50]]}],
                              "sourceBlocks": [
                                  {"category": "figure", "content": "图内标注",
                                   "bbox": [[box.x0*2, box.y0*2], [box.x1*2, box.y1*2]]},
                                  {"category": "text", "content": "PIN",
                                   "bbox": [[box.x0*2+10, box.y0*2+10], [box.x0*2+72, box.y0*2+30]]},
                                  {"category": "caption", "content": "图题", "bbox": [[40, 4], [156, 40]]}]})
            doc.save(source)
        write_pdfs(paths, source, pages)
        with fitz.open(source) as original, fitz.open(paths["layered"]) as layered, fitz.open(paths["text"]) as text:
            for a, b, c, box in zip(original, layered, text, boxes, strict=True):
                self.assertEqual(a.get_pixmap().samples, b.get_pixmap().samples)
                self.assertEqual(len(c.get_images()), 1)
                for term in ("图内标注", "PIN"):
                    hits = c.search_for(term)
                    self.assertEqual(len(hits), 1)
                    self.assertTrue(box.contains(hits[0]))
                caption = c.get_pixmap(clip=fitz.Rect(20, 2, 78, 20))
                self.assertTrue(c.search_for("图题"))
                self.assertLess(min(caption.samples), 128)

    def test_text_pdf_preserves_image_only_blocks_without_exported_assets(self):
        import pymupdf as fitz
        from PIL import Image
        from win32_PaddleOCRVL_1_6.page import StructuredDocumentPage
        source = self.root / "chart.png"
        with Image.new("RGB", (240, 180), "red") as bitmap:
            bitmap.paste("blue", (40, 50, 200, 140))
            bitmap.save(source)
        block = {"category": "header", "label": "header_image", "bbox": [[20, 25], [100, 70]], "content": ""}
        page = {"page": 1, "width": 120, "height": 90, "blocks": [block], "resources": []}
        result = {"code": 101, "metadata": {"source": str(source)}, "data": {"pages": [page]}}
        controller = StructuredDocumentPage("test", None)
        options = {"formats": ["text"], "ignoreBlank": True}
        exported = controller.exportResult(result, self.root, options)
        self.assertTrue(exported["ok"], exported)
        target = self.root / "chart.text.pdf"
        with fitz.open(target) as doc:
            p = doc[0]
            self.assertEqual(len(p.get_images()), 1)
            self.assertEqual(p.get_text().strip(), "")
            self.assertEqual(p.get_pixmap(clip=fitz.Rect(0, 0, 4, 4)).samples, b"\xff" * 48)
        block.update(category="figure", label="chart", content="示波器")
        exported = controller.exportResult(result, self.root, {"formats": ["text", "layered"]})
        self.assertTrue(exported["ok"], exported)
        for kind in ("text", "layered"):
            with fitz.open(self.root / ("chart." + kind + ".pdf")) as doc:
                self.assertTrue(doc[0].search_for("示波器"))
                if kind == "layered":
                    self.assertEqual(doc[0].get_pixmap(clip=fitz.Rect(24, 30, 96, 60)).samples, b"\x00\x00\xff" * 72 * 30)
        previous = target.read_bytes()
        source.unlink()
        self.assertFalse(controller.exportResult(result, self.root, options)["ok"])
        self.assertEqual(target.read_bytes(), previous)

    def test_async_export_cache_and_close(self):
        from win32_PaddleOCRVL_1_6.page import StructuredDocumentPage
        connector = Mock()
        page = StructuredDocumentPage("doc", connector)
        source = str(self.root / "report.pdf")
        result = {"code": 100, "data": {"pages": [{"page": 1, "text": "cached"}]},
                  "metadata": {"source": source}, "markdown": "cached"}
        page._deliverMission(0, "onMissionGet", "id", source, result)
        queued = threading.Event()
        connector.callFunc.side_effect = lambda *args: queued.set()
        self.assertTrue(page.startExport(source, str(self.root), {"formats": ["md"]}))
        self.assertFalse(page.startExport(source, str(self.root), {"formats": ["md"]}))
        self.assertTrue(queued.wait(5))
        callback, path, reply = connector.callFunc.call_args.args
        self.assertTrue(reply["ok"])
        self.assertEqual((self.root / "report.md").read_text(), "cached")
        page.close()
        callback(path, reply)
        connector.callQml.assert_called_once_with("doc", "onMissionGet", "id", source, result)

    def test_all_user_chinese_messages_are_stable_templates(self):
        import ast
        import re
        han = re.compile(r"[㐀-鿿]")
        residual = []
        for path in Path(self.checks.PLUGIN_DIR).glob("*.py"):
            if path.name == "runtime_archive_bootstrap.py":
                continue  # 容器完整性诊断先于翻译器加载；由独立归档完整性回归覆盖。
            tree = ast.parse(path.read_text(encoding="utf-8"))
            docstrings = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                    docstrings.add(id(node.body[0].value))
            def visit(node):
                if id(node) in docstrings:
                    return
                if isinstance(node, ast.FunctionDef) and node.name in ("tr", "_error_type"):
                    return  # 翻译器自身及错误分类匹配词不是用户文案
                is_tr = isinstance(node, ast.Call) and (isinstance(node.func, ast.Name) and node.func.id == "tr" or isinstance(node.func, ast.Attribute) and node.func.attr == "tr")
                # 共用检查器的 fail(code, template, **values) 在内部调用 tr；
                # 只识别这个固定模块/入口，仍拒绝动态模板并检查插值参数。
                is_cuda_fail = (path.name == "cuda_runtime_check.py" and isinstance(node, ast.Call)
                                and isinstance(node.func, ast.Name) and node.func.id == "fail")
                if is_tr or is_cuda_fail:
                    index = 1 if is_cuda_fail else 0
                    if len(node.args) > index and isinstance(node.args[index], ast.JoinedStr):
                        residual.append((path.name,node.lineno,"dynamic tr template"))
                    if is_cuda_fail and (len(node.args) <= index or not isinstance(node.args[index], ast.Constant)
                                         or not isinstance(node.args[index].value, str)):
                        residual.append((path.name,node.lineno,"nonliteral CUDA failure template"))
                    for keyword in node.keywords:
                        visit(keyword.value)
                    return
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and han.search(node.value):
                    residual.append((path.name,node.lineno,node.value[:100]))
                for child in ast.iter_child_nodes(node):
                    visit(child)
            visit(tree)
        self.assertEqual(residual, [])

    def test_named_templates_translate_before_interpolation(self):
        from win32_PaddleOCRVL_1_6.page import StructuredDocumentPage
        templates = {"[Error] 没有选择任何文档。":"[Error] No document selected.", "{key} 必须是整数。":"{key} must be an integer."}
        fake = SimpleNamespace(LangCode="en", Translator=lambda *args:lambda message:templates.get(message,message))
        with patch.dict(sys.modules,{"plugin_i18n":fake,"py_src.imports.plugin_i18n":fake}), patch.dict(self.checks._translationCache,{},clear=True):
            self.assertEqual(StructuredDocumentPage("test",None).parseDocuments([]),"[Error] No document selected.")
            with self.assertRaises(self.checks.CheckError) as caught:
                self.checks.timeoutSeconds({"resources.timeoutSeconds":"invalid"})
            self.assertEqual(caught.exception.message,"resources.timeoutSeconds must be an integer.")
            self.assertEqual(caught.exception.errorType,"INVALID_CONFIGURATION")
            self.assertEqual(self.worker._error_type("INVALID_MODEL_OUTPUT: detail"),"INVALID_MODEL_OUTPUT")

    def test_plain_host_language_wins_over_duplicate_canonical_module(self):
        from win32_PaddleOCRVL_1_6.api import _WorkerClient
        plain = SimpleNamespace(LangCode="ta", Translator=lambda *args:lambda text:"TA:" + text)
        canonical = SimpleNamespace(LangCode="", Translator=lambda *args:lambda text:"WRONG:" + text)
        with patch.dict(sys.modules,{"plugin_i18n":plain,"py_src.imports.plugin_i18n":canonical}), patch.dict(self.checks._translationCache,{},clear=True):
            self.assertEqual(self.checks.tr("message"),"TA:message")
            self.assertEqual(_WorkerClient._environment()["UMI_PLUGIN_LANGUAGE"],"ta")
            plain.LangCode = "ja_JP"
            self.assertEqual(_WorkerClient._environment()["UMI_PLUGIN_LANGUAGE"],"ja_JP")
            self.assertEqual(canonical.LangCode,"")

    def test_shared_worker_requires_isolated_bundled_interpreter(self):
        from win32_PaddleOCRVL_1_6 import api

        data = self.root / 'UmiOCR-data'
        plugin = data / 'plugins/win32_PaddleOCRVL_1_6'
        plugin.mkdir(parents=True)
        script = plugin / 'worker.py'
        manifest = {'runtime': {'shared_runtime': {}}}
        with patch.object(api, 'WORKER', script), patch.object(self.checks, 'loadManifest', return_value=manifest):
            with self.assertRaisesRegex(RuntimeError, '配套本体'):
                api._WorkerClient._workerCommand()
            runtime = data / 'runtime'
            runtime.mkdir()
            bundled = runtime / ('python.exe' if os.name == 'nt' else 'python')
            bundled.write_bytes(b'fixture only')
            self.assertEqual(api._WorkerClient._workerCommand(), [str(bundled), '-I', '-B', '-S', '-X', 'utf8', '-u', str(script)])
        with patch.object(api, 'WORKER', script), patch.object(self.checks, 'loadManifest', return_value={}):
            self.assertEqual(api._WorkerClient._workerCommand(), [str(bundled), '-u', str(script)])

    def test_manifest_keys_and_legacy(self):
        manifest = self.checks.loadManifest()
        defaults = self.checks.manifestDefaults()
        self.assertEqual(defaults["resources.contextLength"], 57344)
        service = manifest["services"][0]["config"]
        self.assertNotIn("notice", service)
        self.assertNotIn("notice", defaults)
        self.assertEqual(service["service"]["mainModel"]["download"], "paddlevl-main")
        self.assertEqual(service["service"]["mmprojModel"]["download"], "paddlevl-mmproj")
        self.assertNotIn("gpuLayers", service["resources"])
        self.assertIn("PaddleOCR-VL-1.8-GGUF.gguf", service["service"]["mainModel"]["toolTip"])
        self.assertIn("PaddleOCR-VL-1.8-GGUF-mmproj.gguf", service["service"]["mmprojModel"]["toolTip"])
        self.assertEqual(service["resources"]["maxOutputTokens"]["default"], 32768)
        self.assertIn("服务端最大输出 token", service["resources"]["maxOutputTokens"]["toolTip"])
        for key in self.checks.RETIRED_KEYS:
            self.assertNotIn(key, defaults)
            self.assertNotIn(key, self.checks.mergeArgd({key: "malicious"}))
        for value in ("all", "auto", 12, 0):
            self.assertNotIn("resources.gpuLayers", self.checks.mergeArgd({"resources.gpuLayers": value}))
        capabilities = {item["type"]: item for item in manifest["capabilities"]}
        ocr = capabilities["ocr"]
        self.assertEqual(ocr["meta"]["settingsOrder"], 20)
        self.assertIn("serviceRefs", ocr["meta"])
        self.assertIn("服务端最大输出 token", ocr["config"]["local_options"]["maxOutputTokens"]["toolTip"])
        document = capabilities["document"]
        pipeline = document["config"]["global_options"]["pipeline"]
        self.assertNotIn("cudaDevice", pipeline)
        self.assertEqual(pipeline["layoutDevice"]["default"], "gpu")
        self.assertEqual(pipeline["layoutAdapterIndex"]["default"], -1)
        self.assertEqual(ocr["config"]["local_options"]["maxOutputTokens"]["default"], 32768)
        options = document["config"]["local_options"]
        self.assertEqual(options["maxOutputTokens"]["default"], 16384)
        self.assertEqual(options["imageMaxOutputTokens"]["default"], 4096)
        self.assertTrue(options["imageMaxOutputTokens"]["advanced"])
        self.assertEqual(options["pageRange"]["default"], "1:max")
        for key in ("layoutDeform", "recognizeCharts", "recognizeSeals", "ocrImageBlocks"):
            self.assertIs(options[key]["default"], True)
        self.assertEqual(options["layoutDeform"]["title"], "页面形变矫正")
        self.assertIn("服务端最大输出 token", document["config"]["local_options"]["maxOutputTokens"]["toolTip"])
        self.assertEqual(self.checks.endpoint({"service.host": "0.0.0.0", "service.port": 18888}), ("127.0.0.1", 18888, "http://127.0.0.1:18888/v1"))
        self.assertEqual(self.checks.endpoint({})[1], 9931)

    def test_bundle_integrity_cache(self):
        plugin, runtime, _ = self.bundle()
        with patch.object(self.checks, "PLUGIN_DIR", str(plugin)), patch.object(self.checks.hashlib, "sha256", wraps=hashlib.sha256) as digest:
            first = self.checks.bundledRuntime()
            self.assertEqual(first["path"], str(runtime / "llama-server.exe"))
            first_calls = digest.call_count
            self.checks.bundledRuntime()
            self.assertEqual(digest.call_count - first_calls, 1, "第二次仅摘要小清单，不重读 EXE/DLL")
            (runtime / "ggml-cuda.dll").write_bytes(b"bad")
            with self.assertRaises(self.checks.CheckError):
                self.checks.bundledRuntime()

    def test_bundle_extra_dll_and_traversal(self):
        plugin, runtime, manifest = self.bundle()
        with patch.object(self.checks, "PLUGIN_DIR", str(plugin)):
            (runtime / "evil.dll").write_bytes(b"x")
            with self.assertRaises(self.checks.CheckError):
                self.checks.bundledRuntime()
            (runtime / "evil.dll").unlink()  # 只删除本测试新建的小文件
            for name in ("../escape.dll", "C:/escape.dll", "sub\\evil.dll", "llama-server.exe:stream"):
                changed = json.loads(json.dumps(manifest))
                changed["files"][0]["path"] = name
                (runtime / "runtime-manifest.json").write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaises(self.checks.CheckError):
                    self.checks.bundledRuntime()

    def test_native_only_manifest_requires_external_dlls_to_stay_outside(self):
        plugin, runtime, manifest = self.bundle()
        path = runtime / "runtime-manifest.json"
        manifest["schemaVersion"] = 2
        manifest["externalDependencies"] = ["cublas64_13.dll", "vcruntime140.dll"]
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with patch.object(self.checks, "PLUGIN_DIR", str(plugin)):
            self.assertEqual(self.checks.bundledRuntime()["externalDependencies"], manifest["externalDependencies"])
            dll = runtime / "vcruntime140.dll"
            dll.write_bytes(b"outside only")
            manifest["files"].append({"path": dll.name, "size": dll.stat().st_size,
                                      "sha256": hashlib.sha256(dll.read_bytes()).hexdigest()})
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(self.checks.CheckError, "external prerequisites may not be bundled"):
                self.checks.bundledRuntime()

    def test_windows_cli_and_server_report_runtime_load_failures(self):
        completed = SimpleNamespace(returncode=0xC0000135, stdout=b"")
        path = self.root / "llama-server.exe"
        with patch.object(self.checks.os, "name", "nt"), patch.object(self.checks.subprocess, "run", return_value=completed) as run:
            with self.assertRaises(self.checks.CheckError) as caught:
                self.checks.checkServerBinary(str(path))
            self.assertEqual(caught.exception.errorType, "LLAMA_RUNTIME_DEPENDENCY")
            self.assertIn("cuBLAS", caught.exception.message)
            self.assertEqual(run.call_args.kwargs["cwd"], str(self.root))
            self.assertEqual(self.checks.llamaRuntimeLoadError(-1073741515).errorType, "LLAMA_RUNTIME_DEPENDENCY")
            self.assertIsNone(self.checks.llamaRuntimeLoadError(1))
            service = self.runtime.RuntimeService()
            service._process = Mock(returncode=0xC06D007E)
            service._process.poll.return_value = service._process.returncode
            result = service._waitReady("http://127.0.0.1:9931/v1", 1)
            self.assertEqual(result["errorType"], "LLAMA_RUNTIME_DEPENDENCY")
            self.assertIn("Visual C++", result["message"])

    def test_bundle_reparse_point(self):
        plugin, runtime, _ = self.bundle()
        original = Path.lstat
        def mocked(path, *args, **kwargs):
            result = original(path, *args, **kwargs)
            if path == runtime:
                return SimpleNamespace(st_mode=result.st_mode, st_file_attributes=0x400)
            return result
        with patch.object(self.checks, "PLUGIN_DIR", str(plugin)), patch.object(Path, "lstat", mocked):
            with self.assertRaises(self.checks.CheckError):
                self.checks.bundledRuntime()

    def test_worker_translations_and_values(self):
        empty = self.root / "empty"
        empty.touch()
        service = self.runtime.RuntimeService()
        service._logPath = str(empty)
        service._effective = dict(context=16384, output=13824, batch=2048)
        with (
            patch.dict(sys.modules, {"plugin_i18n": None, "py_src.imports.plugin_i18n": None}),
            patch.dict(os.environ, {"UMI_PLUGIN_LANGUAGE": "en_US"}),
            patch.dict(self.checks._translationCache, {}, clear=True),
            patch.object(service, "_isOwnedRunning", return_value=True),
        ):
            self.assertIn("Context 16384", service.get_execution_info()["model"])
            with self.assertRaisesRegex(self.budgets.BudgetError, "input file .*2 GiB"):
                self.budgets.check_file(empty, self.budgets.MAX_DOCUMENT_FILE_BYTES)
            self.assertEqual(self.checks.tr("张量 {name} 的形状或类型不匹配。", name="x"),
                             "Shape or type mismatch for tensor x.")

    def test_document_page_bounds(self):
        selected = self.budgets.selected_pages
        self.assertEqual(selected("1:max", 4), [1, 2, 3, 4])
        self.assertEqual(selected("2:max", 4), [2, 3, 4])
        self.assertEqual(selected("max:max", 4), [4])
        self.assertEqual(selected("37:38", 466), [37, 38])
        for value in ("0:1", "max:1", "3:2", "1:Max", "m:2", "1:2.5", "1:", "1e1:14"):
            with self.assertRaises(self.budgets.BudgetError, msg=value):
                selected(value, 4)

    def test_joint_budget(self):
        default = self.checks.resourceBudget(self.checks.mergeArgd({}))
        self.assertEqual(default["contextLength"], 57344)
        self.assertEqual(default["maxOutputTokens"], 32768)
        self.assertEqual(default["slots"], 1)
        self.assertEqual(default["reservedInputTokens"], 2560)
        # Explicit legacy values still enforce the original per-slot limit.
        legacy = {"resources.contextLength":16384, "resources.maxOutputTokens":4096, "maxOutputTokens":4096}
        for values in ({"resources.contextLength": 16384, "resources.slots": 3}, {"resources.contextLength": 8192, "resources.slots": 2}, {"maxOutputTokens": 5000}, {"resources.contextLength": 4096}, {"maxOutputTokens": float("nan")}, {"resources.slots": True}):
            with self.assertRaises(self.checks.CheckError, msg=str(values)):
                self.checks.resourceBudget(self.checks.mergeArgd({**legacy, **values}))
        two_slots = self.checks.mergeArgd({"resources.contextLength": 16384, "resources.slots": 2})
        self.assertEqual(self.checks.resourceBudget(two_slots)["perSlotContext"], 8192)
        explicit_8192 = self.checks.resourceBudget(self.checks.mergeArgd({"resources.contextLength": 8192}))
        self.assertEqual(explicit_8192["contextLength"], 8192)
        self.assertEqual(explicit_8192["maxOutputTokens"], 8192 - 2560)
        self.assertEqual(self.checks.resourceBudget(two_slots)["maxOutputTokens"], 8192 - 2560)
        self.assertEqual(self.checks.resourceBudget({**legacy,"resources.contextLength":8192})["maxOutputTokens"], 4096)
        exact_limit = self.checks.mergeArgd({**legacy, "resources.maxOutputTokens": 13824, "maxOutputTokens": 13824})
        self.assertEqual(self.checks.resourceBudget(exact_limit)["maxOutputTokens"], 13824)
        over_limit = self.checks.mergeArgd({**legacy, "resources.maxOutputTokens": 13825, "maxOutputTokens": 13825})
        with self.assertRaises(self.checks.CheckError):
            self.checks.resourceBudget(over_limit)
        service_limited = self.checks.mergeArgd({"resources.maxOutputTokens": 8192, "maxOutputTokens": 8193})
        with self.assertRaises(self.checks.CheckError):
            self.checks.resourceBudget(service_limited)

    def test_retired_gpu_layers_cannot_change_command_or_fingerprint(self):
        service = self.runtime.RuntimeService()
        flags = {
            "alias": True, "special": True, "batch": True, "ubatch": True,
            "flashAttention": True, "mmprojOffload": True, "kvOffload": True,
            "cacheKey": True, "cacheValue": True, "jinja": True,
            "noUi": True, "verbosity": True,
        }
        values = ("all", "auto", 12, 0)
        with patch.object(self.checks, "bundledRuntime", return_value={"path": "llama-server.exe", "identity": {}, "manifestSha256": "test"}), \
                patch.object(self.checks, "requireFile", side_effect=lambda _argd, key, *_args, **_kwargs: key + ".gguf"), \
                patch.object(self.checks, "checkGguf"), \
                patch.object(self.checks, "checkServerBinary", return_value={"flags": flags}):
            commands = [service.buildCommand({"resources.gpuLayers": value})[0] for value in values]
            configured = service.buildCommand({"resources.contextLength": 8192, "resources.maxOutputTokens": 4096, "resources.batchSize": 3072})[0]
        for flag, expected in [("-c", "8192"), ("-n", "4096"), ("-b", "3072")]:
            self.assertEqual(configured[configured.index(flag) + 1], expected)
        self.assertEqual(service.outputLimit(32000), 4096)
        self.assertTrue(all(command == commands[0] for command in commands))
        self.assertEqual(commands[0][commands[0].index("-ngl") + 1], "all")
        with patch.object(self.checks, "bundledRuntimeStamp", return_value=("runtime", "stable")):
            fingerprints = [service._fingerprintFor({"resources.gpuLayers": value}) for value in values]
        self.assertTrue(all(value == fingerprints[0] for value in fingerprints))

    def test_external_port_never_reused(self):
        service = self.runtime.RuntimeService()
        with patch.object(self.checks, "bundledRuntime", return_value={}), patch.object(self.checks, "isPortBusy", return_value=True), patch.object(self.checks, "probeService") as probe, patch("subprocess.Popen") as popen:
            result = service.ensure_ready({"service.mode": "existing"})
        self.assertEqual(result["errorType"], "PORT_CONFLICT")
        probe.assert_not_called()
        popen.assert_not_called()
        self.assertFalse(service.get_status()["external"])

    @patch("subprocess.check_output", side_effect=AssertionError("Startup queried free VRAM"))
    def test_own_start_and_cleanup_gates(self, memory):
        service = self.runtime.RuntimeService()
        process = Mock(pid=123, stdout=io.BytesIO())
        process.poll.return_value = None
        stopped = threading.Event()
        process.terminate.side_effect = stopped.set
        process.wait.side_effect = lambda *a, **kw: stopped.wait(3)
        with patch.object(self.checks, "bundledRuntime", return_value={}), patch.object(self.checks, "isPortBusy", return_value=False), patch.object(self.checks, "probeService", return_value=self.checks.ok("ready")), patch.object(service, "buildCommand", return_value=(["fixed.exe"], "127.0.0.1", 9931, {}, [])), patch.object(service, "get_execution_info", return_value={"device":"GPU"}), patch.object(self.runtime, "tempRoot", return_value=self.root), patch("subprocess.Popen", return_value=process) as spawn:
            self.assertTrue(service.ensure_ready({})["ok"])
            memory.assert_not_called()
            self.assertFalse(spawn.call_args.kwargs["shell"])
            service._leaseQueue.append("queued")
            self.assertFalse(service.stop_owned()["ok"])
            self.assertFalse(service.maintain({"reason": "memory"})["ok"])
            process.terminate.assert_not_called()
            service._leaseQueue.clear()
            service._leases.add("active")
            self.assertFalse(service.release()["ok"])
            service.release("active")
            self.assertTrue(service.maintain({"reason": "idle"})["ok"])
            process.terminate.assert_called_once()

    def test_native_output_modes_and_unexpected_exit(self):
        import logging
        from win32_PaddleOCRVL_1_6.process_log import ProcessLog
        for level in ("ERROR", "DEBUG"):
            process = Mock(pid=42)
            process.wait.return_value = 37
            messages = io.BytesIO(b"offloaded 5/5 layers to GPU\nusing CUDA backend\n"
                                  b"normal progress\nERROR: out of memory\n"
                                  b'Traceback (most recent call last):\n  File "x", line 22\nValueError: bad\n')
            with self.assertLogs("Umi-OCR.native.test", level=level) as logs:
                capture = ProcessLog("test", process, messages)
                capture.finish()
            self.assertEqual(capture.device(), "GPU")
            output = "\n".join(logs.output)
            self.assertEqual("normal progress" in output, level == "DEBUG")
            self.assertIn("out of memory", output)
            self.assertIn("line 22", output)
            self.assertIn("Unexpected exit pid=42 exitCode=37", output)

    def test_cuda_unconfirmed_never_ready(self):
        service = self.runtime.RuntimeService()
        process = Mock(pid=123)
        process.poll.return_value = None
        service._process = process
        with patch.object(self.checks, "probeService", return_value=self.checks.ok("ready")), patch.object(service, "get_execution_info", return_value={"device":"设备未确认"}):
            result = service._waitReady("http://127.0.0.1:9931/v1", 1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["errorType"],"GPU_INITIALIZATION_FAILED")
        process.terminate.assert_called_once()

    def test_fifo_and_queue_cancel(self):
        service = self.runtime.RuntimeService()
        cancelled = threading.Event()
        result = []
        with patch.object(service, "ensure_ready", return_value=self.checks.ok("ready")):
            first = service.acquire("ocr", {"resources.timeoutSeconds": 5})
            def queued():
                try:
                    service.acquire("document", {"resources.timeoutSeconds": 5}, cancel=cancelled)
                except self.checks.CheckError as exc:
                    result.append(exc.errorType)
            thread = threading.Thread(target=queued)
            thread.start()
            limit = time.monotonic() + 2
            while service.get_status()["waitingRequests"] != 1 and time.monotonic() < limit:
                threading.Event().wait(0.005)
            cancelled.set()
            thread.join(2)
            self.assertEqual(result, ["CANCELLED"])
            self.assertEqual(service.get_status()["waitingRequests"], 0)
            service.release(first)

    def test_tile_geometry_and_bounds(self):
        for width, height in ((80, 40), (1200, 7000), (5000, 700), (2300, 2400)):
            boxes = self.budgets.tile_boxes(width, height)
            self.assertLessEqual(len(boxes), 32)
            self.assertEqual(min(b[0] for b in boxes), 0)
            self.assertEqual(min(b[1] for b in boxes), 0)
            self.assertEqual(max(b[2] for b in boxes), width)
            self.assertEqual(max(b[3] for b in boxes), height)
            self.assertTrue(all((b[2]-b[0])*(b[3]-b[1]) <= self.worker.SPOTTING_MAX_PIXELS for b in boxes))
        with self.assertRaises(self.budgets.BudgetError):
            self.budgets.check_size(100000, 10)
        with self.assertRaises(self.budgets.BudgetError):
            self.budgets.tile_boxes(2600, 12000)

    def test_spotting_tiles_restore_and_single(self):
        from PIL import Image
        calls = []
        def predict(path, **kwargs):
            with Image.open(path) as image:
                calls.append((image.size, kwargs))
            return [{"spotting_res": {"rec_texts": ["x"], "rec_polys": [[[5, 5], [25, 5], [25, 20], [5, 20]]]}}]
        for size in ((80, 40), (1200, 3200)):
            calls.clear()
            source = self.image(size)
            with patch.object(self.worker, "_engine", SimpleNamespace(predict=predict)), patch.object(self.worker, "_mode", "spotting"), patch.object(self.worker, "_config", {"tempRoot": str(self.root)}), patch.object(self.worker, "_progress"):
                result = self.worker._spotting({"path": str(source)})
            self.assertEqual(result["code"], 100)
            self.assertFalse(result["partial"])
            self.assertEqual(len(calls), result["metadata"]["textRecognition"]["initialTiles"])
            self.assertTrue(all(call[1]["max_pixels"] == 1605632 for call in calls))
            self.assertTrue(all(item["score"] is None for item in result["data"]))
            self.assertTrue(all(0 <= x <= size[0] and 0 <= y <= size[1] for item in result["data"] for x,y in item["polygon"]))
            if size == (80, 40):
                self.assertEqual(len(calls), 1)
            else:
                self.assertGreater(max(point[1] for block in result["data"] for point in block["polygon"]), 1200)
            self.assertTrue(source.exists())
            self.assertFalse(list(self.root.glob("spotting-*")))

    def test_dedup_repeated_text_different_positions(self):
        def block(x, y, tile):
            return {"text": "same", "polygon": [[x,y],[x+50,y],[x+50,y+20],[x,y+20]], "score": None, "_tile": tile}
        result = self.worker._deduplicate_blocks([block(10,10,1), block(12,11,2), block(10,100,3)])
        self.assertEqual(len(result), 2)
        self.assertEqual([b["polygon"][0][1] for b in result], [10,100])

    def test_truncation_retiles_is_explicit(self):
        source = self.image((900, 700))
        calls = []
        def predict(path, **kwargs):
            calls.append(path)
            return [{"finish_reason": "length" if len(calls) == 1 else "stop", "spotting_res": {"rec_texts": ["x"], "rec_polys": [[[0,0],[20,0],[20,20],[0,20]]]}}]
        with patch.object(self.worker, "_engine", SimpleNamespace(predict=predict)), patch.object(self.worker, "_mode", "spotting"), patch.object(self.worker, "_config", {"tempRoot": str(self.root)}), patch.object(self.worker, "_progress"):
            result = self.worker._spotting({"path": str(source)})
        self.assertEqual(len(calls), 3)
        self.assertTrue(result["partial"])
        self.assertTrue(result["warnings"])

    def test_blank_and_all_failed_are_distinct(self):
        source = self.image()
        with patch.object(self.worker, "_engine", SimpleNamespace(predict=lambda *a, **k: [{"spotting_res": {"rec_texts": [], "rec_polys": []}}])), patch.object(self.worker, "_mode", "spotting"), patch.object(self.worker, "_config", {"tempRoot": str(self.root)}), patch.object(self.worker, "_progress"):
            self.assertEqual(self.worker._spotting({"path": str(source)})["code"], 101)
        with patch.object(self.worker, "_engine", SimpleNamespace(predict=Mock(side_effect=RuntimeError("HTTP error")))), patch.object(self.worker, "_mode", "spotting"), patch.object(self.worker, "_config", {"tempRoot": str(self.root)}), patch.object(self.worker, "_progress"):
            with self.assertRaises(RuntimeError):
                self.worker._spotting({"path": str(source)})

    def test_real_client_hook_overrides_vendor_600(self):
        create = Mock(return_value="future")
        model = SimpleNamespace(genai_client=SimpleNamespace(create_chat_completion=create), _doc_vlm_genai_collect_responses=lambda x: x)
        self.worker._task_deadline = time.monotonic() + 2
        self.worker._request_timeout = 0.5
        self.worker._install_client_limits(SimpleNamespace(vl_rec_model=model))
        model.genai_client.create_chat_completion([], timeout=600, return_future=True)
        self.assertLessEqual(create.call_args.kwargs["timeout"], 0.5)
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason="length", message=SimpleNamespace(content="partial"))], usage=SimpleNamespace(completion_tokens=4096))
        future = Mock()
        future.result.return_value = response
        self.assertEqual(model._doc_vlm_genai_collect_responses([future]), ["partial"])
        self.assertTrue(self.worker._truncated({}, self.worker._generation_signals))

    def test_document_polygon_clips_actual_negative_page_edge(self):
        polygon = [[0,-35],[17,1433],[527,1418],[644,1456],[1017,1456],[1077,1341],[1011,1008],[1044,553],[1099,799],[1077,-35]]
        raw = {"width":1100,"height":1500,"parsing_res_list":[{
            "block_label":"table","block_bbox":[0,0,1100,1457],"block_polygon_points":polygon,
            "block_content":"<table><tr><td>PAGE20001</td></tr></table>","block_id":7,"block_order":None,"group_id":4,
        }]}
        original = json.loads(json.dumps(raw))
        blocks, warnings = self.worker._document_blocks(raw, 2)
        self.assertEqual(warnings, [])
        self.assertEqual(len(blocks), 1)
        block = blocks[0]
        self.assertTrue(all(0 <= x <= 1100 and 0 <= y <= 1500 for x,y in block["polygon"]))
        self.assertNotEqual(block["polygon"], block["bbox"], "preserve the meaningful nonrectangular polygon")
        self.assertGreater(len(block["polygon"]), 4)
        self.assertEqual((block["id"],block["groupId"],block["category"]),(7,4,"table"))
        self.assertIn("PAGE20001", block["content"])
        self.assertEqual(block["official"]["block_polygon_points"], polygon)
        self.assertEqual(raw, original, "the official diagnostic input must stay untouched")

    def test_document_polygon_clips_right_bottom_and_intersects_edges(self):
        raw = {"width":100,"height":80,"parsing_res_list":[{
            "block_label":"text","block_bbox":[10,10,130,110],
            "block_polygon_points":[[10,10],[130,30],[70,110],[20,70]],"block_content":"edge",
        }]}
        original = json.loads(json.dumps(raw))
        blocks, warnings = self.worker._document_blocks(raw, 2)
        self.assertEqual(warnings, [])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["bbox"], [[10,10],[100,10],[100,80],[10,80]])
        self.assertTrue(all(0 <= x <= 100 and 0 <= y <= 80 for x,y in blocks[0]["polygon"]))
        self.assertIn([100,25], blocks[0]["polygon"], "intersect the polygon edge, do not just clamp its vertex")
        self.assertNotEqual(blocks[0]["polygon"], blocks[0]["bbox"])
        self.assertEqual(raw, original)

    def test_document_polygon_outside_or_degenerate_remains_only_in_raw(self):
        for polygon in ([[-40,-40],[-10,-40],[-10,-10],[-40,-10]], [[10,10],[20,20],[30,30]], [[101,10],[120,10],[120,20],[101,20]]):
            raw = {"width":100,"height":80,"parsing_res_list":[{
                "block_label":"text","block_bbox":[-40,-40,120,90],"block_polygon_points":polygon,"block_content":"unmappable",
            }]}
            original = json.loads(json.dumps(raw))
            blocks, warnings = self.worker._document_blocks(raw, 2)
            self.assertEqual(blocks, [], str(polygon))
            self.assertTrue(warnings)
            self.assertEqual(raw, original)

    def test_document_unknown_page_size_never_fabricates_mapped_bounds(self):
        for dimensions in ({}, {"width":0,"height":80}, {"width":100,"height":-1}):
            raw = {**dimensions,"parsing_res_list":[{
                "block_label":"text","block_bbox":[0,0,20,10],"block_polygon_points":[[0,-2],[20,-2],[20,10],[0,10]],"block_content":"unknown page",
            }]}
            original = json.loads(json.dumps(raw))
            blocks, warnings = self.worker._document_blocks(raw, 2)
            self.assertEqual(blocks, [])
            self.assertTrue(warnings, "unknown dimensions are not reported as validated coordinates")
            self.assertEqual(raw, original)

    def test_document_in_bounds_polygon_and_fields_are_unchanged(self):
        polygon = [[5,5],[70,8],[90,30],[60,65],[5,40]]
        raw = {"width":100,"height":80,"parsing_res_list":[{
            "block_label":"figure","block_bbox":[5,5,90,65],"block_polygon_points":polygon,
            "block_content":"figure resource","block_id":8,"block_order":None,"group_id":4,
        }]}
        blocks, warnings = self.worker._document_blocks(raw, 3)
        self.assertEqual(warnings, [])
        self.assertEqual(blocks[0]["polygon"], polygon)
        self.assertEqual((blocks[0]["id"],blocks[0]["groupId"],blocks[0]["content"]),(8,4,"figure resource"))
        self.assertEqual(blocks[0]["official"], raw["parsing_res_list"][0])

    def test_document_restructure_uses_real_page_size_without_changing_raw(self):
        item = {"block_label":"text","block_bbox":[0,0,110,90],"block_polygon_points":[[5,-10],[110,10],[75,90],[5,60]],"block_content":"kept"}
        raws = [{"parsing_res_list":[dict(item)]} for _ in range(2)]
        results = [{"warnings":[],"data":{"pages":[{"page":number,"width":100,"height":80,"raw":dict(raw),"blocks":[],"resources":[{"source":"figure.png","uri":"file:///owned/figure.png"}]}],"blocks":[]}} for number,raw in zip((2,3),raws)]
        engine = SimpleNamespace(restructure_pages=lambda *a,**k:raws)
        with patch.object(self.worker,"_engine",engine), patch.object(self.worker,"_markdown_of",return_value=("![figure](figure.png)",{})):
            self.worker._restructure_completed(results,{})
        for number,result in zip((2,3),results):
            page = result["data"]["pages"][0]
            self.assertEqual((page["page"],page["width"],page["height"]),(number,100,80))
            self.assertEqual(len(page["blocks"]),1)
            self.assertTrue(all(0 <= x <= 100 and 0 <= y <= 80 for x,y in page["blocks"][0]["polygon"]))
            self.assertEqual(page["raw"]["parsing_res_list"][0],item)
            self.assertNotIn("width",page["raw"],"do not falsify the official restructured raw")
            self.assertEqual(page["resources"],[{"source":"figure.png","uri":"file:///owned/figure.png"}])
            self.assertIn("file:///owned/figure.png",page["markdown"])
            self.assertEqual(result["data"]["blocks"][0]["page"],number)

    def test_export_resources_with_same_basename_use_relative_paths(self):
        from win32_PaddleOCRVL_1_6.page import StructuredDocumentPage as Page
        records = []
        for n in (1, 2):
            folder = self.root / str(n)
            folder.mkdir()
            path = folder / "figure.png"
            path.write_bytes(bytes([n]))
            records.append({"path": str(path), "source": "imgs/figure.jpg", "uri": path.as_uri()})
        text = " ".join(r["uri"] for r in records)
        assets, markdown, refs = Page._copyAssets(records, self.root, "doc", text)
        self.assertNotEqual(assets[0]["uri"], assets[1]["uri"])
        for n, item in enumerate(Page._replaceResources(records, refs), 1):
            self.assertFalse(Path(item["path"]).is_absolute())
            self.assertEqual(item["uri"], item["path"])
            self.assertIn(item["uri"], markdown)
            self.assertEqual((self.root/item["path"]).read_bytes(),bytes([n]))
        with self.assertRaises(ValueError):
            Page._copyAssets(records, self.root, "doc", "imgs/figure.jpg")

    def test_restructure_keeps_page_local_crop_reference(self):
        crop = "imgs/box_41.jpg"
        results = []
        for n in (2, 3):
            raw = {"parsing_res_list": [{"block_id":0,"block_label":"image",
                                        "block_bbox":[10,10,80,70],"block_content":""}]}
            resources = [{"source":crop, "uri":f"file:///page{n}.png"}]
            results.append({"data":{"pages":[dict(page=n,width=90,height=80,raw=raw,resources=resources)]}})
        def reconstruct(pages, **options):
            for page in pages:
                block = page["res"]["parsing_res_list"][0]
                self.assertEqual(block["image"], {"path":crop,"img":None})
                yield page["res"]
        with patch.object(self.worker, "_engine", SimpleNamespace(restructure_pages=reconstruct)), patch.object(
                self.worker, "_markdown_of", return_value=(f"![fig]({crop})",{crop:None})):
            self.worker._restructure_completed(results, {}, {2:{0:crop},3:{0:crop}})
        for n, result in enumerate(results, 2):
            page = result["data"]["pages"][0]
            self.assertEqual(page["markdown"],f"![fig](file:///page{n}.png)")
            self.assertNotIn("image",page["raw"]["parsing_res_list"][0])
            self.assertFalse(result.get("warnings"))

    def test_document_restructure_unknown_bounds_propagate_partial_warning(self):
        raw = {"parsing_res_list":[{"block_label":"text","block_bbox":[0,0,20,10],"block_content":"raw retained"}]}
        results = [{"warnings":[],"data":{"pages":[{"page":number,"width":0,"height":0,"raw":dict(raw),"blocks":[],"resources":[]}],"blocks":[]}} for number in (2,3)]
        engine = SimpleNamespace(restructure_pages=lambda *a,**k:[raw,raw])
        with patch.object(self.worker,"_engine",engine), patch.object(self.worker,"_markdown_of",return_value=("raw retained",{})):
            self.worker._restructure_completed(results,{})
        combined = self.worker._combine_document(self.root/"fixture.pdf",results,[],2)
        self.assertTrue(combined["partial"])
        self.assertTrue(combined["warnings"])
        self.assertEqual(combined["data"]["blocks"],[])
        self.assertEqual([page["page"] for page in combined["data"]["pages"]],[2,3])
        self.assertTrue(all(page["raw"]["parsing_res_list"] for page in combined["data"]["pages"]))

    def test_document_page_range_before_prediction_and_progress(self):
        from PIL import Image
        source = self.root / "pages.tiff"
        frames = [Image.new("RGB", (40,30), (index,0,0)) for index in range(4)]
        frames[0].save(source, save_all=True, append_images=frames[1:])
        for frame in frames:
            frame.close()
        seen, events = [], []
        def page(path, options, number):
            self.assertTrue(Path(path).is_file())
            seen.append(number)
            record = {"page": number, "text": str(number), "markdown": str(number), "blocks": [], "resources": [], "raw": {}}
            return {"code":100, "data":{"pages":[record],"blocks":[],"assets":[]},"warnings":[],"metadata":{}}
        with patch.object(self.worker, "_engine", object()), patch.object(self.worker, "_mode", "document"), patch.object(self.worker, "_config", {"tempRoot":str(self.root)}), patch.object(self.worker, "_document_page", side_effect=page), patch.object(self.worker, "_restructure_completed"), patch.object(self.worker, "_progress", side_effect=lambda stage, **kw: events.append(kw)):
            result = self.worker._document({"path":str(source),"options":{"pageRange":[2,3]}})
        self.assertEqual(seen,[2,3])
        self.assertEqual([p["page"] for p in result["data"]["pages"]],[2,3])
        self.assertEqual([e["page"] for e in events],[2,3])
        self.assertFalse(result["partial"])
        self.assertTrue(source.exists())
        self.assertFalse(list(self.root.glob("document-pages-*")))

    def test_document_frame_failure_skips_one_page(self):
        from PIL import Image
        from py_src.utils import image_formats
        source = self.root / "three.tiff"
        with Image.new("RGB", (40001, 2)) as frame:
            frame.save(source, save_all=True, append_images=[frame,frame])
        events = []
        def page(path, options, number):
            record = {"page":number, "text":"ok", "markdown":"ok", "blocks":[], "resources":[], "raw":{}}
            return {"code":100, "data":{"pages":[record],"blocks":[],"assets":[]}, "warnings":[], "metadata":{}}
        with (patch.object(self.worker, "_engine", object()), patch.object(self.worker, "_mode", "document"),
              patch.object(self.worker, "_config", {"tempRoot":str(self.root)}),
              patch.object(self.worker, "_document_page", side_effect=page),
              patch.object(self.worker, "_restructure_completed"),
              patch.object(self.worker, "_progress", side_effect=lambda stage, **kw: events.append(kw)),
              patch.object(image_formats, "document_pixel_capacity", side_effect=[100000, 100, 100000])):
            result = self.worker._document({"path":str(source), "taskTimeoutSeconds":7200})
        self.assertTrue(result["partial"])
        self.assertEqual([p["page"] for p in result["data"]["pages"]], [1,3])
        self.assertEqual([p["page"] for p in result["metadata"]["failedPages"]], [2])
        self.assertIn("DOCUMENT_FRAME_MEMORY", result["metadata"]["failedPages"][0]["error"])
        self.assertEqual([e["failed"] for e in events], [False, True, False])

    def test_document_deadline_preserves_completed_page(self):
        from PIL import Image
        source = self.root / "deadline.tiff"
        first, second = Image.new("RGB",(30,20)), Image.new("RGB",(30,20))
        first.save(source, save_all=True, append_images=[second])
        first.close(); second.close()
        def page(path, options, number):
            record = {"page":number,"text":"one","markdown":"one","blocks":[],"resources":[],"raw":{}}
            self.worker._task_deadline = time.monotonic() - 1
            return {"code":100,"data":{"pages":[record],"blocks":[],"assets":[]},"warnings":[],"metadata":{}}
        with patch.object(self.worker, "_engine", object()), patch.object(self.worker, "_mode", "document"), patch.object(self.worker, "_config", {"tempRoot":str(self.root)}), patch.object(self.worker, "_document_page", side_effect=page), patch.object(self.worker, "_restructure_completed"), patch.object(self.worker, "_progress"):
            result = self.worker._document({"path":str(source)})
        self.assertEqual(result["code"],100)
        self.assertTrue(result["partial"])
        self.assertEqual(result["metadata"]["failedPages"][0]["page"],2)
        self.assertEqual(result["data"]["pages"][0]["page"],1)

    def test_invalid_page_range_fails(self):
        for page_range in ([0,1],[3,2],[1,"2"],[1,2,3],[True,2]):
            with self.assertRaises(self.budgets.BudgetError):
                self.budgets.selected_pages(page_range, 4)

    def test_pdf_range_renders_selected_only(self):
        from unittest.mock import MagicMock
        source = self.root / "placeholder.pdf"
        source.write_bytes(b"stub")
        doc = MagicMock(needs_pass=False)
        doc.__enter__.return_value = doc
        doc.__len__.return_value = 5
        page = doc.__getitem__.return_value
        page.rect = SimpleNamespace(width=20, height=10)
        page.get_pixmap.return_value.save.side_effect = lambda name: Path(name).touch()
        adapter = SimpleNamespace(open=Mock(return_value=doc), Matrix=lambda x,y: (x,y))
        with patch.dict(sys.modules, {"pymupdf": adapter}):
            with self.budgets.document_pages(source, [2,3], self.root, time.monotonic()+5) as (selection, inputs):
                self.assertEqual(selection,[2,3])
                doc.__getitem__.assert_not_called()
                for number, target in inputs:
                    self.assertTrue(target.is_file())
                    self.assertEqual(target.name, f"page-{number}.png")
            self.assertEqual([call.args[0] for call in doc.__getitem__.call_args_list], [1,2])
            self.assertEqual(page.get_pixmap.call_count, 2)
            page.get_pixmap.assert_called_with(matrix=(2,2), alpha=False)
            doc.__exit__.assert_called_once()
            with self.budgets.document_pages(source, [2,3], self.root, time.monotonic()+5) as (_, inputs):
                _, target = next(inputs)
            self.assertFalse(target.exists(), "early exit must release the current page")
        self.assertTrue(source.is_file())
        self.assertFalse(list(self.root.glob("page-*.png")))

    def test_document_limits_and_jpegli(self):
        from win32_PaddleOCRVL_1_6 import asset_paths
        from PIL import Image
        import imagecodecs
        self.assertEqual(self.budgets.MAX_DOCUMENT_FILE_BYTES, 2 * 1024**3)
        self.assertEqual(len(self.budgets.selected_pages(None, 2000)), 2000)
        with self.assertRaises(self.budgets.BudgetError):
            self.budgets.selected_pages(None, 2001)
        self.assertEqual(len(self.budgets.selected_pages(None, 2001, 2001)), 2001)
        self.assertEqual(asset_paths.MAX_JOB_BYTES, 1024**3)
        self.assertEqual(asset_paths.MAX_ASSETS, 5000)
        owned = self.root / "assets"
        self.worker._asset_output_root = asset_paths.output_root(owned)
        with Image.new("RGB", (32, 32), (4, 108, 222)) as image:
            with patch.object(self.worker, "_asset_max_count", 1), patch.object(
                    imagecodecs, "jpegli_encode", wraps=imagecodecs.jpegli_encode) as encoder:
                md, assets, warnings = self.worker._materialize_assets(
                    "![a](a.png) text ![caption](b.png)", {"a.png":image, "b.png":image}, "page")
                self.assertEqual(len(assets), 1)
                target = Path(assets[0]["path"])
                self.assertEqual(target.suffix, ".jpg")
                encoder.assert_called_once()
                self.assertEqual(encoder.call_args.kwargs["level"], 95)
                self.assertGreater(target.stat().st_size, 0)
                self.assertIn("ASSET_COUNT_LIMIT", warnings[0])
                self.assertNotIn("b.png", md)
                self.assertIn("text caption", md)
                md, _, _ = self.worker._materialize_assets("text ![c](c.png)", {"c.png":image}, "page2")
                self.assertEqual(md, "text c")
            self.worker._asset_budget_exhausted = False
            self.worker._asset_output_count = 5001
            with patch.object(self.worker, "_asset_max_count", 0):
                _, more, warnings = self.worker._materialize_assets("![d](d.png)", {"d.png":image}, "page3")
                self.assertEqual(len(more), 1)
                self.assertFalse(warnings)

    def test_job_assets_are_owned_and_junction_rejected(self):
        from win32_PaddleOCRVL_1_6 import asset_paths
        from PIL import Image
        owned = self.root / "assets"
        self.worker._asset_output_root = asset_paths.output_root(owned)
        image = Image.new("RGB", (20,10), "white")
        try:
            markdown, assets, warnings = self.worker._materialize_assets("![x](a.jpg)", {"a.jpg":image}, "page")
        finally:
            image.close()
        self.assertFalse(warnings)
        target = Path(assets[0]["path"])
        self.assertTrue(target.is_relative_to(owned))
        self.assertTrue(target.is_file())
        self.assertIn(target.resolve().as_uri(), markdown)
        original = Path.lstat
        def mocked(path, *args, **kwargs):
            info = original(path, *args, **kwargs)
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=0x400) if path == owned else info
        with patch.object(Path, "lstat", mocked):
            with self.assertRaises(ValueError):
                asset_paths.output_root(owned)
        with self.assertRaises(ValueError):
            asset_paths.output_root("relative/assets")

    def test_asset_byte_budget_blocks_before_unbounded_write(self):
        from win32_PaddleOCRVL_1_6 import asset_paths
        owned = self.root / "assets"
        self.worker._asset_output_root = asset_paths.output_root(owned)
        with patch.object(asset_paths, "encode_illustration", return_value=b"x"*20), patch.object(self.worker, "_asset_max_bytes", 32):
            _, assets, warnings = self.worker._materialize_assets("a.png b.png", {"a.png":object(), "b.png":object()}, "page")
        self.assertEqual(len(assets), 1)
        self.assertEqual(self.worker._asset_output_bytes, 20)
        self.assertTrue(self.worker._asset_budget_exhausted)
        self.assertTrue(warnings)
        self.assertEqual(sum(path.stat().st_size for path in owned.rglob("*") if path.is_file()), 20)
        self.assertFalse(list(owned.rglob("*.tmp")))

    def test_asset_count_budget_is_finite(self):
        from win32_PaddleOCRVL_1_6 import asset_paths
        from PIL import Image
        owned = self.root / "assets"
        self.worker._asset_output_root = asset_paths.output_root(owned)
        self.worker._asset_output_count = 5000
        image = Image.new("RGB", (10,10))
        try:
            _, assets, warnings = self.worker._materialize_assets("x.png", {"x.png":image}, "page")
        finally:
            image.close()
        self.assertEqual(assets, [])
        self.assertTrue(self.worker._asset_budget_exhausted)
        self.assertTrue(warnings)
        self.assertFalse([p for p in owned.rglob("*") if p.is_file()])

    def test_progress_does_not_extend_ipc_deadline(self):
        from win32_PaddleOCRVL_1_6.api import _WorkerClient
        client = _WorkerClient()
        client.process = Mock()
        client.process.poll.return_value = None
        client.process.stdin = io.StringIO()
        with patch.object(client, "stop") as stop:
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                client.request({"op":"document"}, 0.05)
            self.assertLess(time.monotonic() - started, 0.5)
            stop.assert_called_once()

    def test_ipc_progress_keeps_structured_payload(self):
        from win32_PaddleOCRVL_1_6.api import _WorkerClient
        client = _WorkerClient()
        stages, partial = [], []
        client.on_progress, client.on_partial = stages.append, partial.append
        event = {"event":"progress","stage":"page","page":2,"result":{"data":{"pages":[{"page":2}]}}}
        client._read(io.StringIO(json.dumps(event)+"\n"+json.dumps({"ok":True,"result":42})+"\n"))
        self.assertEqual(stages,["page"])
        self.assertEqual(partial,[event])
        self.assertEqual(client.responses.get_nowait()["result"],42)


def run(plugin_root, work_root, report=None):
    global WORK_ROOT
    WORK_ROOT = Path(work_root).resolve()
    if not WORK_ROOT.is_dir():
        raise FileNotFoundError(WORK_ROOT)
    sys.path.insert(0, str(Path(plugin_root).resolve().parent))
    # 嵌入式解释器的 _pth 不自动载入宿主 site-packages；只读取匹配解释器旁的依赖。
    host_packages = Path(sys.executable).parent.parent / "site-packages"
    if host_packages.is_dir():
        sys.path.append(str(host_packages))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(VLTests))
    print(stream.getvalue())
    if report:
        from datetime import datetime, timezone
        root = Path(plugin_root)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")}
        hashes["umi-plugin.json"] = hashlib.sha256((root / "umi-plugin.json").read_bytes()).hexdigest()
        Path(report).write_text(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "python":sys.executable,
            "pluginRoot":str(root.resolve()), "workRoot":str(WORK_ROOT), "testsRun":result.testsRun,
            "failures":len(result.failures), "errors":len(result.errors), "skipped":len(result.skipped), "successful":result.wasSuccessful(),
            "sourceSha256":hashes, "output":stream.getvalue()}, ensure_ascii=False, indent=2), encoding="utf-8")
    return result.wasSuccessful()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plugin_root", type=Path)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    sys.exit(0 if run(args.plugin_root, args.work_root, args.report) else 1)

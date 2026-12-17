"""WinML 版面结果、共享服务取消和部分结果的定向契约。使用插件内置文档处理代码，无实际模型加载。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from win32_PaddleOCRVL_1_6 import api, budgets, checks, page, runtime, winml_layout as layout


class WindowsMlLayoutContract(unittest.TestCase):
    def test_image_ocr_budget_limits_split_retry_and_leaves_text_budget(self):
        from win32_PaddleOCRVL_1_6 import worker
        import numpy as np

        image = np.full((120, 30, 3), 255, np.uint8)
        code = np.full((660, 50, 3), 255, np.uint8)
        calls = []

        def predict(payloads, **options):
            payload, = payloads
            calls.append((payload["query"], payload["image"].shape[0], options["max_new_tokens"],
                          options.get("repetition_penalty")))
            if payload["query"] == "figure" and payload["image"] is image:
                return [{"result": "truncated", "finish_reason": "length"}]
            return [{"result": "line"}]

        class Engine:
            vl_rec_model = SimpleNamespace(predict=predict)

            def _paddleocr_vl_run_vl_recognition_batches(self, *_args):
                raise AssertionError("The region isolation wrapper is required")

        engine = worker._install_document_failure_isolation(Engine())
        image_group = {"images": [image], "queries": ["figure"], "vlm_block_ids": [(0, 6)]}
        text_group = {"images": [image], "queries": ["body"], "vlm_block_ids": [(0, 7)]}
        code_group = {"images": [code], "queries": ["code"], "vlm_block_ids": [(0, 8)]}
        groups = {(1, 2, "image"): image_group, (1, 2): text_group, (1, 2, "algorithm"): code_group}
        with patch.object(worker, "_progress") as progress:
            engine._paddleocr_vl_run_vl_recognition_batches(groups, False, {"source_page": 162})
        self.assertEqual(calls, [("figure", 120, 4096, None), ("figure", 60, 2048, 1.12),
                                 ("figure", 60, 2048, 1.12), ("body", 120, 16384, None),
                                 ("code", 330, 8192, None), ("code", 330, 8192, None)])
        self.assertEqual(image_group["vlm_results"], [{"result": "line\nline"}])
        self.assertEqual(progress.call_args_list[1].args[0], worker.tr(
            '第 {page} 页区域 {region}（第 {attempt} 次识别）', page=162, region=6, attempt=2
        ))
        calls.clear()
        with patch.object(worker, "_progress"):
            engine._paddleocr_vl_run_vl_recognition_batches(
                groups, False, {"image_max_output_tokens": 1536, "max_new_tokens": 1280}
            )
        self.assertEqual([call[2] for call in calls], [1280, 640, 640, 1280, 640, 640])

    def test_contents_generation_guard_is_request_local(self):
        from win32_PaddleOCRVL_1_6.doc_core import support
        import numpy as np

        predictor = support.LocalPredictor(9999, lambda: 1)
        image = np.zeros((20, 20, 3), np.uint8)
        with patch.object(support.http.client, "HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": "Entry .... 42"}}],
            }).encode()
            for query, multiplier in (("OCR:", 0.8), ("OCR:", 0), ("Table Recognition:", 0.4), ("Spotting:", 0)):
                result, = predictor.predict([{"image": image, "query": query}], dry_multiplier=multiplier)
                self.assertEqual(result["result"], "Entry .... 42")
            bodies = [json.loads(call.args[2]) for call in connection.return_value.request.call_args_list]
        self.assertEqual(bodies[0]["dry_allowed_length"], 12)
        self.assertEqual([body.get("dry_multiplier") for body in bodies], [0.8, None, 0.4, None])

    def test_document_dry_settings_validate_and_cover_every_model_label(self):
        self.assertEqual([option["id"] for option in checks.documentDryRegionOptions()], layout.LABELS)
        self.assertEqual(checks.documentDryOptions({}), {"dryMultiplier": 0.8, "dryRegions": "content"})
        self.assertEqual(checks.documentDryOptions({"dryMultiplier": 0, "dryRegions": ""}),
                         {"dryMultiplier": 0.0, "dryRegions": ""})
        self.assertEqual(checks.documentDryOptions({"dryMultiplier": 0.4, "dryRegions": "text, table,text"}),
                         {"dryMultiplier": 0.4, "dryRegions": "table,text"})
        for bad in ({"dryMultiplier": True}, {"dryMultiplier": float("nan")}, {"dryMultiplier": -1},
                    {"dryMultiplier": 11}, {"dryRegions": ["content"]}, {"dryRegions": "unknown"}):
            with self.subTest(bad=bad), self.assertRaises(checks.CheckError):
                checks.documentDryOptions(bad)

    def test_document_dry_sampling_is_selected_by_block_label(self):
        from win32_PaddleOCRVL_1_6 import worker
        from win32_PaddleOCRVL_1_6.doc_core.pipeline import _PaddleOCRVLPipeline

        calls = []
        def predict(payloads, **options):
            calls.append((payloads[0]["query"], options.get("dry_multiplier")))
            return [{"result": "text"}]

        engine = SimpleNamespace(vl_rec_model=SimpleNamespace(predict=predict),
                                 _paddleocr_vl_run_vl_recognition_batches=lambda *_: None)
        worker._install_document_failure_isolation(engine)
        labels = ["content", "text", "image", "table"]
        prompts = ["OCR:", "OCR:", "OCR:", "Table Recognition:"]
        # 同一像素组也可以有不同版面类别。
        entries = [(0, j, object(), query, (1, 2), {}) for j, query in enumerate(prompts)]
        _, _, _, grouped, _ = _PaddleOCRVLPipeline._paddleocr_vl_aggregate_vlm_batches(
            None, [(0, [{"label": label} for label in labels], entries, False, set())]
        )
        for config, expected in (({}, [0.8, None, None, None]),
                                 ({"dryMultiplier": 0.4, "dryRegions": "text,table"}, [None, 0.4, None, 0.4]),
                                 ({"dryRegions": ""}, [None] * 4),
                                 ({"dryMultiplier": 0}, [None] * 4)):
            calls.clear()
            with patch.object(worker, "_progress"):
                engine._paddleocr_vl_run_vl_recognition_batches(grouped, False, config)
            self.assertEqual(calls, list(zip(prompts, expected)))

    def test_contents_retries_only_with_safe_split_and_preserves_order(self):
        from win32_PaddleOCRVL_1_6 import worker
        import numpy as np

        contents = np.zeros((120, 80, 3), np.uint8)
        contents[57:64] = 255
        solid = np.zeros_like(contents)
        calls = []

        def predict(payloads, **options):
            payload, = payloads
            image, query = payload["image"], payload["query"]
            calls.append((query, image.shape[0], options["max_new_tokens"], options.get("dry_multiplier")))
            if query == "Table Recognition:" or image.shape[0] == 120:
                return [{"result": "incomplete", "finish_reason": "length"}]
            return [{"result": "Top .... 1" if len(calls) == 2 else "Bottom .... 2"}]

        engine = SimpleNamespace(vl_rec_model=SimpleNamespace(predict=predict),
                                 _paddleocr_vl_run_vl_recognition_batches=lambda *_: None)
        worker._install_document_failure_isolation(engine)
        directory = {"images": [contents, solid], "queries": ["OCR:"] * 2, "vlm_block_ids": [(0, 0), (0, 1)]}
        table = {"images": [solid], "queries": ["Table Recognition:"], "vlm_block_ids": [(0, 2)]}
        with patch.object(worker, "_progress"), patch.object(worker, "_partial_failures", []) as failures:
            engine._paddleocr_vl_run_vl_recognition_batches(
                {(1, 2, "contents"): directory, (1, 2, "table"): table}, False, {"max_new_tokens": 1024}
            )
            self.assertEqual([(item["blockIndex"], item["retries"]) for item in failures], [(1, 0), (2, 0)])
            self.assertTrue(all("OUTPUT_TRUNCATED" in item["error"] for item in failures))
        self.assertEqual(calls, [("OCR:", 120, 1024, 0.8), ("OCR:", 60, 512, 0.8),
                                 ("OCR:", 60, 512, 0.8), ("OCR:", 120, 1024, 0.8),
                                 ("Table Recognition:", 120, 1024, None)])
        self.assertEqual(directory["vlm_results"], [{"result": "Top .... 1\nBottom .... 2"}, {"result": ""}])
        self.assertEqual(table["vlm_results"], [{"result": ""}])

    def test_low_confidence_code_extends_incomplete_table_only_over_text_rows(self):
        import numpy as np

        image = np.full((200, 140, 3), 255, np.uint8)
        boxes = np.array([[21, .3635, 20, 20, 100, 65], [1, .2787, 18, 18, 120, 165]], np.float32)
        for has_text in (False, True):
            with self.subTest(has_text=has_text):
                if has_text:
                    for row in (80, 100, 120):
                        image[row:row+3, 24:70] = 0
                prediction = {"boxes": boxes.copy(), "quad": np.zeros((2, 8)), "qi": np.array([30, 71])}
                threshold = layout._recover_code_extent(prediction, image, .30)
                self.assertEqual(threshold, 0.0 if has_text else .30)
                self.assertEqual(prediction["qi"].tolist(), [71] if has_text else [30, 71])
                if has_text:
                    self.assertEqual(prediction["boxes"][0, 1], boxes[1, 1])

    def test_320_never_falls_back_to_legacy_paddle(self):
        for profile in (None, 'paddle-gpu', 'unknown'):
            with self.subTest(profile=profile), patch.object(checks, 'loadManifest', return_value={
                    'version': '3.2.0', 'runtime': {'vl_pipeline': profile}}), self.assertRaises(checks.CheckError) as error:
                checks.layoutWorkerConfig({'pipeline.cudaDevice': 'gpu:0'})
            self.assertEqual(error.exception.code, 905)
        with patch.object(checks, 'loadManifest', return_value={'version': '3.1.5', 'runtime': {}}):
            self.assertFalse(checks.usesWinML())  # 仅用于历史源码回归。
        self.assertTrue(checks.usesWinML())

    def test_page_model_precheck_rejects_old_layout_and_checks_only_size(self):
        view = page.StructuredDocumentPage('page', None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'inference.pdiparams').write_bytes(b'legacy')
            self.assertEqual(view.checkLayoutModel(str(root))['errorType'], 'LAYOUT_MODEL_MISSING')
            nested = root / 'document_layout'
            nested.mkdir()
            (nested / 'inference.onnx').write_bytes(b'fixture')
            self.assertFalse(view.checkLayoutModel(str(nested))['ok'])
            with patch.object(layout, 'LAYOUT_BYTES', 7):
                self.assertTrue(view.checkLayoutModel(str(root))['ok'])
                with self.assertRaisesRegex(ValueError, '摘要不匹配'):
                    layout.verify_model(root)

    def test_document_size_is_separate_from_spotting_and_prepared(self):
        self.assertEqual(budgets.MAX_DOCUMENT_FILE_BYTES, 1073741824)
        source = Path('large.pdf')
        for limit in (budgets.MAX_FILE_BYTES, budgets.MAX_PREPARED_BYTES, budgets.MAX_DOCUMENT_FILE_BYTES):
            with self.subTest(limit=limit):
                with patch.object(Path, 'stat', return_value=SimpleNamespace(st_size=limit)):
                    budgets.check_file(source, limit)
                with patch.object(Path, 'stat', return_value=SimpleNamespace(st_size=limit + 1)):
                    with self.assertRaises(budgets.BudgetError):
                        budgets.check_file(source, limit)
        size = 65 * 1024**2
        with patch.object(Path, 'stat', return_value=SimpleNamespace(st_size=size)):
            with self.assertRaisesRegex(budgets.BudgetError, '64 MiB'):
                budgets.check_file(source)
            budgets.check_file(source, budgets.MAX_DOCUMENT_FILE_BYTES)

    def test_original_boxes_but_not_input_pixels_are_serialized(self):
        from win32_PaddleOCRVL_1_6 import worker as _worker  # 初始化与实际子进程相同的依赖路径。
        import numpy as np

        worker = Mock()
        worker.load.return_value = {'inputs': [{'name': name, 'type': 'float32', 'shape': shape}
                                               for name, shape in layout.INPUTS.items()],
                                   'outputs': [{'name': name, 'type': dtype, 'shape': shape}
                                               for name, (dtype, shape) in layout.OUTPUTS.items()]}
        worker.run.return_value = {'fetch_name_0': np.array([[22, .98, 2, 4, 18, 5, 20, 26, 2, 28]], np.float32),
                                  'fetch_name_1': np.array([1], np.int32),
                                  'fetch_name_2': np.arange(300, dtype=np.int64)[None, :],
                                  'fetch_name_3': np.zeros((1, 300, 300), np.float32),
                                  'fetch_name_4': np.zeros((1, 300, 300), np.float32),
                                  'fetch_name_5': np.zeros((1, 5), np.float32)}
        predictor = layout.LayoutPredictor(worker, {'threshold': .5, 'layout_nms': False,
                                            'layout_unclip_ratio': 1, 'layout_merge_bboxes_mode': 'large'}, lambda: 2)
        polygon = [[2, 4], [18, 5], [20, 26], [16, 30], [2, 28]]
        boxes = [{'cls_id': 22, 'label': 'text', 'order': 0, 'score': .98,
                  'coordinate': [2, 4, 20, 30], 'polygon_points': polygon}]
        predictor._post = Mock(return_value=[boxes])
        pixels = np.zeros((32, 40, 3), dtype=np.uint8)
        result, = predictor([pixels], layout_shape_mode='poly')
        from doc_core.support import LayoutResult
        self.assertIsInstance(result, LayoutResult)
        self.assertIs(result['input_img'], pixels)
        public = result.json['res']
        self.assertNotIn('input_img', public)
        self.assertEqual(public['boxes'], boxes)
        self.assertLess(len(json.dumps(public)), 1024)


    def test_equal_size_projector_is_verified_by_content(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"renamed.gguf"
            good = b"new eighteen"
            row = {"bytes": len(good), "sha256": hashlib.sha256(good).hexdigest(), "name": "1.8-mmproj.gguf"}
            manifest = {"model_downloads": {"paddlevl-mmproj": {"files": [row]}}}
            header = {"version": 3, "architecture": "clip", "keys": []}
            with patch.object(checks, "loadManifest", return_value=manifest), patch.object(checks, "readGgufHeader", return_value=header):
                path.write_bytes(b"x" * len(good))
                with self.assertRaises(checks.CheckError) as error:
                    checks.checkGguf(path, "mmproj", True)
                self.assertEqual(error.exception.details["option"], "service.mmprojModel")
                path.write_bytes(good)
                self.assertEqual(checks.checkGguf(path, "mmproj", True), header)


class SharedServiceCancellation(unittest.TestCase):
    def test_already_cancelled_request_cannot_change_shared_service(self):
        instance = runtime.RuntimeService()
        cancelled = threading.Event()
        cancelled.set()
        with patch.object(instance, '_fingerprintFor') as fingerprint, patch.object(instance, '_stopOwnedLocked') as stop:
            reply = instance.ensure_ready({'service.port': 4321}, cancel=cancelled)
        self.assertEqual(reply['errorType'], 'CANCELLED')
        fingerprint.assert_not_called()
        stop.assert_not_called()

    def test_cancellation_during_readiness_preserves_reused_service(self):
        instance = runtime.RuntimeService()
        cancel = threading.Event()
        process = Mock(pid=42)
        process.poll.return_value = None
        instance._process = process
        instance._fingerprint = ('fixed',)
        instance._state = 'ready'

        def probe(url, timeout):
            cancel.set()
            return checks.ok('ready')

        with patch.object(checks, 'bundledRuntime'), patch.object(instance, '_fingerprintFor', return_value=('fixed',)), \
             patch.object(checks, 'probeService', side_effect=probe):
            answer = instance.ensure_ready(cancel=cancel)
        self.assertEqual(answer['errorType'], 'CANCELLED')
        self.assertEqual(instance.get_status()['pid'], 42)
        process.terminate.assert_not_called()

    def test_cancellation_can_reap_own_new_start(self):
        instance = runtime.RuntimeService()
        cancelled = threading.Event()
        cancelled.set()
        with patch.object(instance, '_stopOwnedLocked') as stop:
            self.assertEqual(instance._waitReady('http://127.0.0.1:1/v1', 1, cancelled)['errorType'], 'CANCELLED')
        stop.assert_called_once()

    def test_cancelled_document_keeps_schema_and_completed_block_zero(self):
        document = api.Api({})
        document._partialResults = {1: {'data': {'pages': [{'page': 1, 'text': '一', 'markdown': '一'}],
                                     'blocks': [{'page': 1, 'id': 0}]}}}
        result = document._partialFailure(Path('sample.tiff'), 'cancelled', 'CANCELLED')
        self.assertEqual((result['code'], result['partial'], result['metadata']['schema']), (100, True, 'DocumentResultV1'))
        self.assertEqual(result['data']['blocks'], [{'page': 1, 'id': 0}])


if __name__ == '__main__':
    unittest.main(verbosity=2)

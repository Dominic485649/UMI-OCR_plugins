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

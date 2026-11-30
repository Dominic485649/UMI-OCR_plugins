"""WinML 版面结果、共享服务取消和部分结果的定向契约。使用候选固定 PaddleX，无实际模型加载。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock, patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from win32_PaddleOCRVL_1_6 import api, checks, runtime, winml_layout as layout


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

    def test_original_boxes_but_not_input_pixels_are_serialized(self):
        import numpy as np
        from paddlex.inference.models.layout_analysis.result import LayoutAnalysisResult

        worker = Mock()
        worker.load.return_value = {'inputs': [{'name': name, 'type': 'float32', 'shape': shape}
                                               for name, shape in layout.INPUTS.items()],
                                   'outputs': [{'name': name, 'type': dtype, 'shape': shape}
                                               for name, (dtype, shape) in layout.OUTPUTS.items()]}
        worker.run.return_value = {'fetch_name_0': np.array([[22, .98, 2, 4, 20, 30, 0]], np.float32),
                                  'fetch_name_1': np.array([1], np.int32),
                                  'fetch_name_2': np.ones((1, 200, 200), np.int32)}
        predictor = layout.LayoutPredictor(worker, {'threshold': .5, 'layout_nms': False,
                                            'layout_unclip_ratio': 1, 'layout_merge_bboxes_mode': 'large'}, lambda: 2)
        polygon = [[2, 4], [18, 5], [20, 26], [16, 30], [2, 28]]
        boxes = [{'cls_id': 22, 'label': 'text', 'order': 0, 'score': .98,
                  'coordinate': [2, 4, 20, 30], 'polygon_points': polygon}]
        predictor._pre = ()
        predictor._batch = Mock(return_value=(None, None, None))
        predictor._post = Mock(return_value=[boxes])
        pixels = np.zeros((32, 40, 3), dtype=np.uint8)
        result, = predictor([pixels], layout_shape_mode='poly')
        self.assertIsInstance(result, LayoutAnalysisResult)
        self.assertIs(result['input_img'], pixels)
        public = result.json['res']
        self.assertNotIn('input_img', public)
        self.assertEqual(public['boxes'], boxes)
        self.assertLess(len(json.dumps(public)), 1024)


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

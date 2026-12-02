"""Windows ML 本地分包、参数与原图分块边界的定向验证。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path, PurePosixPath
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / 'win32_PaddleOCRv6_WinML'


def module(path):
    spec = importlib.util.spec_from_file_location(f'_winml_test_{path.stem}', path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


class PluginOptions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = module(PLUGIN / 'config.py')
        cls.tiles = module(PLUGIN / 'image_tiles.py')

    def test_explicit_cpu_and_gpu_are_distinct(self):
        cpu, _ = self.config.normalize({'device': 'cpu', 'adapterIndex': 2}, {})
        gpu, seconds = self.config.normalize({'device': 'gpu:2'}, {'taskTimeoutSeconds': 11})
        self.assertEqual((cpu['device'], cpu['adapterIndex']), ('cpu', -1))
        self.assertEqual((gpu['device'], gpu['adapterIndex'], seconds), ('gpu', 2, 11))
        for args in ({'adapterIndex': 257}, {'device': 'gpu:u'}, {'device': 'gpu:2', 'adapterIndex': 1}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.config.normalize(args, {})

    def test_automatic_batch_options_and_finite_values(self):
        screen, _ = self.config.normalize({}, {'textlineOrientation': 'auto'})
        batch, _ = self.config.normalize({}, {'textlineOrientation': 'auto', 'taskType': 'batch'})
        self.assertTrue(screen['useDocUnwarping'])
        self.assertFalse(screen['useTextlineOrientation'])
        self.assertTrue(batch['useDocUnwarping'] and batch['useTextlineOrientation'])
        for args in ({'longSide': 640.2}, {'recBatchSize': True}, {'taskTimeoutSeconds': float('inf')},
                     {'scoreThreshold': float('nan')}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.config.normalize({}, args)

    def test_long_image_keeps_coordinates_and_repeated_text(self):
        regions = self.tiles.tiles(500, 1400, 640)
        self.assertEqual(regions[0][0:2], (0, 0))
        self.assertEqual(regions[-1][-2:], (500, 1400))
        self.assertTrue(all(right[1] < left[3] for left, right in zip(regions, regions[1:])))
        def block(y, score):
            return {'text': '重复', 'score': score, 'box': [[0, y], [20, y], [20, y + 10], [0, y + 10]]}
        self.assertEqual(self.tiles.merge([block(90, .6), block(91, .8), block(200, .7)]),
                         [block(91, .8), block(200, .7)])



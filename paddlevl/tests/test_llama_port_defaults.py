"""llama.cpp 默认端口的定向回归，不启动服务或加载模型。"""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from win32_PaddleOCRVL_1_6 import checks


class PortDefaultsTests(unittest.TestCase):
    def test_manifest_default(self):
        manifest = json.loads(Path(checks.MANIFEST_PATH).read_text("utf-8"))
        self.assertEqual(manifest["services"][0]["config"]["service"]["port"]["default"], 9931)

    def test_endpoint_default(self):
        self.assertEqual(checks.endpoint({"service.host": "127.0.0.1"}), ("127.0.0.1", 9931, "http://127.0.0.1:9931/v1"))

    def test_merged_default(self):
        self.assertEqual(checks.endpoint(checks.mergeArgd({}))[1], 9931)

    def test_explicit_legacy_port_is_preserved(self):
        self.assertEqual(checks.endpoint(checks.mergeArgd({"service.port": 8080}))[1], 8080)

    def test_explicit_custom_port_is_preserved(self):
        self.assertEqual(checks.endpoint(checks.mergeArgd({"service.port": 18872}))[1], 18872)

    def test_retired_ipv6_host_is_ignored(self):
        self.assertEqual(checks.endpoint({"service.host": "http://[::1]"}), ("127.0.0.1", 9931, "http://127.0.0.1:9931/v1"))


if __name__ == "__main__":
    unittest.main()

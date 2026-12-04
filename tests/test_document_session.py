"""Run with the installed runtime/python.exe from UmiOCR-data in a UI-enabled test installation."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

CHANGED = {"document.pageRange": "4:7", "document.maxOutputTokens": 768,
           "document.imageMaxOutputTokens": 2048,
           "document.layoutDeform": False, "document.recognizeCharts": False,
           "output.destination": "choose", "output.files.layered": True,
           "output.files.md": False, "output.files.json": False, "output.ignoreBlank": False}
DEFAULT = {"document.pageRange": "1:max", "document.maxOutputTokens": 16384,
           "document.imageMaxOutputTokens": 4096,
           "document.layoutDeform": True, "document.recognizeCharts": True,
           "output.destination": "sourceFolder", "output.files.layered": False,
           "output.files.md": True, "output.files.json": True, "output.ignoreBlank": True}


def run_process(folder, mode):
    sys.path.insert(0, os.getcwd())
    import main
    main.initRuntimeEnvironment()
    sys.path[:0] = ["py_src/imports", "plugins"]
    import umi_about
    from py_src.utils import pre_configs
    from py_src.run import runQml
    from PySide6.QtCore import QTimer, QSettings
    from PySide6.QtQml import QQmlEngine, QQmlExpression
    from PySide6.QtWidgets import QApplication

    pre_configs._FileName = str(folder / "pre-settings.json")
    assert umi_about.init("../Umi-OCR.exe", deferSystemInfo=True)
    path = str(folder / "session.testsettings")
    config = QSettings(path, QSettings.IniFormat)
    service_key = "Global/pluginServices.win32_PaddleOCRVL_1_6.paddlevl.resources.maxOutputTokens"
    if mode == "edit":
        config.setValue("Global/server.enable", False)
        config.setValue("Global/document.api", "win32_PaddleOCRVL_1_6")
        config.setValue(service_key, 8192)
        for key, val in CHANGED.items():
            config.setValue("StructuredDocument/" + key, val)
        config.sync()
    phase = 0
    errors = []
    ready_by = time.monotonic() + 12
    def tick():
        nonlocal phase
        app = QApplication.instance()
        root = app.qmlEngine.rootObjects()[0]
        def js(code):
            expr = QQmlExpression(QQmlEngine.contextForObject(root), root,
                "(function(){const t=qmlapp.tab; const p=t.openTabPageByKey('StructuredDocument'); const c=p.configsComp;" + code + "})()")
            value, _ = expr.evaluate()
            if expr.hasError():
                raise ValueError(expr.error().toString())
            return value
        try:
            observed = json.loads(js("return JSON.stringify(c.getValueDict());"))
            if "document.maxOutputTokens" not in observed and time.monotonic() < ready_by:
                QTimer.singleShot(200, tick)
                return
            assert js("return c.originDict['document.imageMaxOutputTokens'].advanced;")
            expected = DEFAULT if phase == 0 else CHANGED
            assert {k:observed.get(k) for k in expected} == expected, observed
            if mode == "edit" and phase == 0:
                js("for(const [k,v] of Object.entries("+json.dumps(CHANGED)+")) c.setValue(k,v,true);")
                js("c.settingsReload();")
                phase = 1
            elif mode == "edit" and phase == 1:
                js("t.closeTabPage(t.getTabPageIndex(p));")
                phase = 2
            else:
                js("UmiSettings.sync();")
                disk = QSettings(path, QSettings.IniFormat)
                disk.sync()
                assert not any(k.startswith(("StructuredDocument/document.", "StructuredDocument/output.")) for k in disk.allKeys())
                assert int(disk.value(service_key)) == 8192
                print(mode, "PASS", flush=True)
                app.quit()
                return
            QTimer.singleShot(800, tick)
        except Exception:
            errors.append(traceback.format_exc())
            app.quit()
    original = QApplication.exec
    def execute(app):
        QTimer.singleShot(1200, tick)
        return original()
    QApplication.exec = execute
    runQml("site-packages/PySide6/qml", settingsPath=path)
    if errors:
        raise AssertionError(errors[0])


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run_process(Path(sys.argv[1]), sys.argv[2])
    else:
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("edit", "restart"):
                subprocess.run([sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), tmp, mode],
                               check=True, timeout=60)

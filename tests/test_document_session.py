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
           "document.dryMultiplier": 0.4, "document.dryRegions": "",
           "document.layoutDeform": False, "document.recognizeCharts": False,
           "output.destination": "choose", "output.files.layered": True,
           "output.files.md": False, "output.files.json": False, "output.ignoreBlank": False}
DEFAULT = {"document.pageRange": "1:max", "document.maxOutputTokens": 16384,
           "document.imageMaxOutputTokens": 4096,
           "document.dryMultiplier": 0.8, "document.dryRegions": "content",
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
    from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, QPointF, Qt, QTimer, QSettings
    from PySide6.QtGui import QKeyEvent, QMouseEvent
    from PySide6.QtQuick import QQuickItem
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
            assert js("return c.originDict['document.dryMultiplier'].advanced && c.originDict['document.dryRegions'].advanced;")
            assert js("return p.dryRegionOptions.length === 25;")
            if mode == "edit" and phase == 0:
                assert js("c.ensurePanel(); c.advanced = true; const r=c.compDict['document.dryRegions'];"
                          "return r.objectName === 'documentDryRegions' && r.selectedIds.join(',') === 'content';")
                assert js("const r=c.compDict['document.dryRegions']; const b=r.children.find(x=>x.objectName==='documentDryRegionsButton');"
                          "const e=c.compDict['output.destination'].children.find(x=>x.objectName==='configEditor');"
                          "b.clicked(); return b.background.border.width === e.background.border.width && b.width === e.width;")
                popup = root.findChild(QObject, 'documentDryRegionsPopup')
                assert popup and popup.property('visible') and not popup.property('opened')

                def until(condition):
                    deadline = time.monotonic() + 2
                    loop = QEventLoop()
                    while not condition():
                        assert time.monotonic() < deadline, '下拉框动画未结束'
                        QTimer.singleShot(16, loop.quit)
                        loop.exec()

                until(lambda: popup.property('opened'))
                expr = QQmlExpression(QQmlEngine.contextForObject(popup), popup,
                    "(function(){const option=contentItem.itemAtIndex(0);"
                    "return option.height === size_.line + size_.spacing"
                    " && option.contentItem.children[1].font.pixelSize === size_.text"
                    " && option.contentItem.children[0].width < size_.line;})()")
                matches, _ = expr.evaluate()
                assert not expr.hasError(), expr.error().toString()
                assert matches
                def press(key):
                    for event in (QEvent.KeyPress, QEvent.KeyRelease):
                        QCoreApplication.sendEvent(root, QKeyEvent(event, key, Qt.NoModifier))
                press(Qt.Key_Space)
                assert js("return c.getValue('document.dryRegions') === 'abstract,content';")
                assert popup.property('visible')
                row_expr = QQmlExpression(QQmlEngine.contextForObject(popup), popup, 'contentItem.itemAtIndex(0)')
                row, _ = row_expr.evaluate()
                assert isinstance(row, QQuickItem), row_expr.error().toString()
                # 点击远离勾选框的行尾空白，确认整行都能切换。
                point = row.mapToScene(QPointF(row.width() - 8, row.height() / 2))
                screen = QPointF(root.mapToGlobal(point.toPoint()))
                for event, buttons in ((QEvent.MouseButtonPress, Qt.LeftButton), (QEvent.MouseButtonRelease, Qt.NoButton)):
                    QCoreApplication.sendEvent(root, QMouseEvent(event, point, screen, Qt.LeftButton, buttons, Qt.NoModifier))
                assert js("return c.getValue('document.dryRegions') === 'content';")
                assert popup.property('visible')
                press(Qt.Key_Escape)
                assert popup.property('visible') and not popup.property('opened')
                until(lambda: not popup.property('visible'))
                assert js("const r=c.compDict['document.dryRegions']; r.setChecked('content', false);"
                          "return c.getValue('document.dryRegions') === '';")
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

"""PaddleOCR-VL 1.8 的完整文档解析 capability。"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import logging
import uuid
from .process_log import ProcessLog
import threading
import time
from pathlib import Path

from . import asset_paths, budgets, checks
from .checks import tr
from .checks import CheckError
from .runtime import RuntimeService, getService, tempRoot

log = logging.getLogger("Umi-OCR.paddlevl")

WORKER = Path(__file__).with_name("worker.py")


class _WorkerClient:
    """独立 Paddle worker 的小型 JSON-lines 客户端，按 capability 惰性启动。"""

    def __init__(self):
        self.process = None
        self.responses = queue.Queue()
        self.reader = None
        self.capture = None
        self.lock = threading.RLock()

    @staticmethod
    def _workerCommand():
        bundled = WORKER.parents[2] / "runtime" / ("python.exe" if os.name == "nt" else "python")
        shared = 'shared_runtime' in checks.loadManifest().get('runtime', {})
        if shared or checks.usesWinML():
            if not bundled.is_file() or any(path.is_symlink() or path.is_junction() for path in (bundled, *bundled.parents)):
                raise RuntimeError(tr('PaddleOCR-VL 瘦包缺少配套本体的 Python 运行时，请完整重装。'))
            return [str(bundled), '-I', '-B', '-S', '-X', 'utf8', '-u', str(WORKER)]
        return [str(bundled if bundled.is_file() else Path(sys.executable)), '-u', str(WORKER)]

    @staticmethod
    def _environment():
        environment = os.environ.copy()
        try:
            try:
                from plugin_i18n import LangCode
            except ImportError:
                from py_src.imports.plugin_i18n import LangCode
            environment["UMI_PLUGIN_LANGUAGE"] = LangCode
        except ImportError:
            pass
        return environment

    @staticmethod
    def _tail(text, limit=2000):
        # Worker stderr can include native-library diagnostics.  Keep the
        # useful tail but apply the same local-path/secret redaction used for
        # llama-server failures before it crosses the process boundary.
        return RuntimeService._redactLog(str(text or "")[-limit:])

    @classmethod
    def probe(cls, config, timeout):
        """Check the isolated Paddle environment without creating a pipeline.

        The worker's interpreter is deliberately used here: importing Paddle
        in the host process would inspect a different Python environment and
        could trigger CUDA initialization in Umi-OCR itself.
        """
        command = cls._workerCommand()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        payload = json.dumps({"op": "probe", "config": dict(config or {})}, ensure_ascii=False) + "\n"
        try:
            completed = subprocess.run(
                command,
                cwd=str(WORKER.parent), input=payload, text=True, encoding="utf-8",
                errors="replace", stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=max(5, float(timeout)), shell=False, creationflags=flags, env=cls._environment(),
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(tr('PaddleOCR-VL 依赖检查在超时前没有返回。')) from exc
        except OSError as exc:
            raise RuntimeError(tr('无法启动 PaddleOCR-VL 依赖检查进程：{error}', error=exc)) from exc

        if completed.stderr or completed.returncode:
            report = log.error if completed.returncode else log.debug
            report("VL probe exitCode=%d %s", completed.returncode, completed.stderr)
        response = None
        for line in reversed(completed.stdout.splitlines()):
            try:
                parsed = json.loads(line)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict):
                response = parsed
                break
        if isinstance(response, dict):
            if response.get("ok"):
                return response.get("result") or {}
            raise RuntimeError(str(response.get("error") or tr('PaddleOCR-VL 依赖检查失败')))
        tail = cls._tail(completed.stderr)
        suffix = f"\n{tail}" if tail else ""
        raise RuntimeError(
            tr('PaddleOCR-VL 依赖检查进程异常退出（代码 {returncode}）。{suffix}', returncode=completed.returncode, suffix=suffix)
        )

    def start(self, config, timeout):
        with self.lock:
            self.stop()
            self.responses = queue.Queue()
            command = self._workerCommand()
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            self.process = subprocess.Popen(
                command,
                cwd=str(WORKER.parent), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                shell=False, creationflags=flags, env=self._environment(),
            )
            self.capture = ProcessLog("vl-worker", self.process, self.process.stderr)
            self.reader = threading.Thread(target=self._read, args=(self.process.stdout, self.responses), daemon=True, name="UmiOCR-PaddleVL-worker")
            self.reader.start()
            response = self.request({"op": "start", "config": config}, timeout)
            if not response.get("ok"):
                raise RuntimeError(response.get("error") or tr('PaddleOCR-VL worker 初始化失败'))
            return response

    on_progress = None
    on_partial = None

    def _read(self, stream=None, responses=None):
        stream = stream or (self.process.stdout if self.process else None)
        responses = responses if responses is not None else self.responses
        if stream is None:
            return
        for line in stream:
            try:
                payload = json.loads(line)
                if payload.get("event") == "progress":
                    # 展示回调出错不能污染结果队列，也不能让一次 progress 延长请求时限。
                    try:
                        if callable(self.on_progress):
                            self.on_progress(str(payload.get("stage", "")))
                        if "page" in payload and callable(self.on_partial):
                            self.on_partial(payload)
                    except Exception:
                        log.exception("Failed to deliver task progress")
                else:
                    responses.put(payload)
            except Exception as exc:
                responses.put({"ok": False, "error": tr('worker 返回无效 JSON：{error}', error=exc)})

        responses.put({"ok": False, "error": tr('PaddleOCR-VL worker 已退出，请重试并检查工作进程日志。')})

    def request(self, payload, timeout):
        with self.lock:
            if not self.process or self.process.poll() is not None or not self.process.stdin:
                raise RuntimeError(tr('PaddleOCR-VL worker 未运行'))
            self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
            try:
                response = self.responses.get(timeout=max(0.01, float(timeout)))
            except queue.Empty as exc:
                self.stop()
                raise TimeoutError(tr('PaddleOCR-VL worker 在请求超时前没有返回')) from exc
            if not isinstance(response, dict):
                raise RuntimeError(tr('PaddleOCR-VL worker 返回了非对象'))
            return response

    def stop(self):
        with self.lock:
            process, self.process = self.process, None
            if process is None:
                return
            if self.capture:
                self.capture.expected.set()
            try:
                if process.poll() is None and process.stdin:
                    try:
                        process.stdin.write('{"op":"stop"}\n')
                        process.stdin.flush()
                    except OSError:
                        pass
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
            finally:
                for stream in (process.stdin, process.stdout):
                    try:
                        if stream:
                            stream.close()
                    except OSError:
                        pass
                if self.capture:
                    self.capture.finish()
                    self.capture = None


def _sharedService():
    try:
        from py_src.plugins_controller.services import PluginServices

        return PluginServices.get(checks.PLUGIN_ID, "paddlevl")
    except Exception:
        return getService()


class Api:
    """完整 Pipeline：版面检测在 worker，VLM 请求复用插件级 llama-server。"""

    def __init__(self, argd):
        self._globalArgd = dict(argd or {})
        self._argd = checks.mergeArgd(self._globalArgd, capability_type="document")
        self._worker = _WorkerClient()
        self._workerKey = None
        self._cancelled = threading.Event()
        self._runtime = _sharedService()
        self._lock = threading.RLock()
        self._state = "unloaded"
        self._error = ""
        self._lastUsedAt = None
        self._partialResults = {}

    def get_status(self):
        runtime = self._runtime.get_status()
        idle = 0 if self._lastUsedAt is None else max(0, time.monotonic() - self._lastUsedAt)
        return {
            "state": self._state if self._state != "unloaded" else runtime.get("state", "unloaded"),
            "idleSeconds": round(idle, 3), "error": self._error or runtime.get("error", ""),
            "service": runtime,
        }

    def start(self, argd):
        self._cancelled.clear()
        merged = checks.mergeArgd(self._globalArgd, argd, capability_type="document")
        with self._lock:
            self._argd = merged
            try:
                self._validateDocumentConfig(merged)
                if callable(getattr(self, "on_progress", None)): self.on_progress(tr('启动模型服务'))
                self._worker.on_progress = getattr(self, "on_progress", None)
                self._worker.on_partial = self._onPartial
                ready = self._runtime.ensure_ready(merged, cancel=self._cancelled)
                if not ready.get("ok"):
                    details = dict(ready.get("details") or {})
                    details.setdefault("errorType", ready.get("errorType"))
                    raise CheckError(ready["message"], 902, **details)
                if self._cancelled.is_set(): raise RuntimeError(tr('文档解析已取消'))
                self._ensureWorker(merged)
            except CheckError as exc:
                self._state, self._error = "unavailable", f"[Error] {exc.message}"
                return self._error
            except Exception as exc:
                self._state, self._error = "unavailable", tr('[Error] 文档解析后端启动失败：{error}', error=exc)
                return self._error
            self._state, self._error = "loaded", ""
            self._lastUsedAt = time.monotonic()
            return ""

    def warmup(self, argd):
        msg = self.start(argd)
        return msg or tr('[Success] 文档解析后端已预热。')

    def cancel(self):
        self._cancelled.set()
        process = self._worker.process
        if process is not None and process.poll() is None:
            if self._worker.capture:
                self._worker.capture.expected.set()
            process.terminate()
            self._worker.responses.put({"ok": False, "error": tr('文档解析已取消'), "errorType": "CANCELLED"})

    def parseDoc(self, msn):
        from py_src.document.image_input import prepared_document_input
        source = Path(str((msn or {}).get("path", "") or "")).expanduser()
        if not source.is_file():
            return {
                "code": 901,
                "data": tr('[Error] 待解析文档不存在：{path} 。', path=source),
                "errorType": checks.errorTypeFor(901),
            }
        try:
            input_limit = msn.get("documentInputBytes", budgets.MAX_DOCUMENT_FILE_BYTES)
            budgets.check_file(source, input_limit)
        except budgets.BudgetError as exc:
            return {"code": 901, "data": f"[Error] {source.name}：{exc}", "errorType": "INPUT_FILE_BUDGET"}
        except OSError as exc:
            return {"code": 901, "data": f"[Error] {source.name}：{exc}", "errorType": checks.errorTypeFor(901)}
        with self._lock:
            if self._worker.process is None or self._worker.process.poll() is not None:
                return {
                    "code": 903,
                    "data": tr('[Error] 文档解析后端尚未启动。请先应用全局设置后重试。'),
                    "errorType": checks.errorTypeFor(903),
                }
            lease = None
            self._partialResults = {}
            try:
                budget = checks.resourceBudget(self._argd, default_output=16384)
                asset_root = asset_paths.output_root(msn["assetOutputRoot"]) if (msn or {}).get("assetOutputRoot") else None
                if asset_root is None:
                    from py_src.document.projects import Project
                    project = Project()
                    asset_root = asset_paths.output_root(str(project.path / "assets"))
                limits = {key: checks.timeoutSeconds(self._argd, key, default, low, 2147483647)
                          for key, default, low in (("maxPages", 2000, 1), ("maxAssetMiB", 1024, 1), ("maxAssets", 5000, 0))}
                task_seconds = checks.timeoutSeconds(msn or {}, "taskTimeoutSeconds",
                    checks.timeoutSeconds(self._argd, "taskTimeoutSeconds", 3600, 1, 2147483647), 1, 2147483647)
                lease = self._runtime.acquire("document", self._argd, cancel=self._cancelled)
                deadline = time.monotonic() + task_seconds
                self._task_id = uuid.uuid4().hex[:12]
                self._started = time.monotonic()
                log.debug("document start job=%s inputBytes=%d range=%s taskSeconds=%s limits=%s",
                          self._task_id, source.stat().st_size, msn.get("pageRange", self._argd.get("pageRange")), task_seconds, limits)
                self._documentSource = source.resolve()
                with prepared_document_input(source, asset_root.parent, deadline, self._cancelled.is_set, max_bytes=input_limit) as prepared:
                    response = self._worker.request(
                        {
                            "op": "document",
                            "path": prepared["path"],
                            "originalPath": str(source.resolve()),
                            "preparedInput": prepared["prepared"],
                            "documentInputBytes": input_limit,
                            "taskTimeoutSeconds": task_seconds,
                            "deadlineMonotonic": deadline,
                            "assetOutputRoot": str(asset_root) if asset_root is not None else None,
                            "options": {
                                **limits,
                                **checks.documentDryOptions(self._argd),
                                "layoutDeform": self._argd.get("layoutDeform", True), "docOrientation": self._argd.get("docOrientation", True), "undistort": self._argd.get("undistort", True), "maxOutputTokens": self._runtime.outputLimit(budget["maxOutputTokens"]),
                                "pageRange": (msn or {}).get("pageRange", self._argd.get("pageRange")),
                                "recognizeCharts": self._argd.get("recognizeCharts", True),
                                "recognizeSeals": self._argd.get("recognizeSeals", True),
                                "ocrImageBlocks": self._argd.get("ocrImageBlocks", True),
                                "imageMaxOutputTokens": checks.timeoutSeconds(
                                    self._argd, "imageMaxOutputTokens", checks.DEFAULT_IMAGE_OUTPUT_TOKENS, 256, 65536
                                ),
                                "mergeTables": bool(self._argd.get("mergeTables", True)),
                                "relevelTitles": bool(self._argd.get("relevelTitles", True)),
                                "concatenatePages": bool(self._argd.get("concatenatePages", True)),
                                "exportAssets": bool(self._argd.get("exportAssets", True)),
                            },
                        },
                        max(0.01, deadline - time.monotonic()) + 5,
                    )
                # 进程 EOF 与取消回执可能同时抵达；不把已明确取消报成 Pipeline 故障。
                if self._cancelled.is_set():
                    raise CheckError(tr('文档解析已取消'), 904, errorType="CANCELLED")
                if not response.get("ok"):
                    raise CheckError(
                        str(response.get("error") or tr('文档 Pipeline 返回错误')),
                        904,
                        errorType=response.get("errorType") or "PIPELINE_ERROR",
                    )
                result = response.get("result")
                if not isinstance(result, dict) or result.get("code") not in (100, 101, 904, 908):
                    raise CheckError(
                        tr('INVALID_MODEL_OUTPUT：文档 Pipeline 返回了无效结果。'),
                        904,
                        errorType="INVALID_MODEL_OUTPUT",
                    )
                meta = result.get("metadata", {})
                failed = meta.get("failedPages") or []
                blocks = meta.get("partialBlocks") or []
                report = log.error if failed or blocks or result.get("code", 0) >= 900 or meta.get("assetBudget", {}).get("exhausted") else log.debug
                report("document end job=%s seconds=%.2f code=%s partial=%s completed=%s/%s "
                       "blocks=%s failedPages=%d first=%s last=%s failedRegions=%d assets=%s warnings=%s",
                       self._task_id, time.monotonic()-self._started, result.get("code"), result.get("partial"),
                       meta.get("pageCount"), meta.get("selectedPageCount"), meta.get("blockCount"),
                       len(failed), failed[:1], failed[-1:], len(blocks), meta.get("assetBudget"), result.get("warnings", [])[:5])
                return result
            except CheckError as exc:
                if exc.errorType != "CANCELLED":
                    log.error("document rejected code=%s type=%s completed=%d error=%s", exc.code, exc.errorType, len(self._partialResults), exc.message)
                self._error = f"[Error] {exc.message}"
                if self._partialResults:
                    return self._partialFailure(source, self._error, exc.errorType)
                return {"code": exc.code, "data": self._error, "errorType": exc.errorType}
            except TimeoutError as exc:
                log.exception("document timeout job=%s completed=%d", getattr(self, "_task_id", "?"), len(self._partialResults))
                self._error = tr('[Error] 请求超时：{error}', error=exc)
                if self._partialResults:
                    return self._partialFailure(source, self._error, "REQUEST_TIMEOUT")
                return {"code": 908, "data": self._error, "errorType": checks.errorTypeFor(908)}
            except Exception as exc:
                log.exception("document failed job=%s", getattr(self, "_task_id", "?"))
                self._error = tr('[Error] 文档解析失败：{error}', error=exc)
                return {"code": 904, "data": self._error, "errorType": checks.errorTypeFor(904)}
            finally:
                if self._cancelled.is_set():
                    self._releaseWorker()  # 取消后的 CUDA/HTTP 工作结束前不能释放租约
                if lease:
                    self._runtime.release(lease)
                self._lastUsedAt = time.monotonic()

    def health(self, argd):
        merged = checks.mergeArgd(self._globalArgd, argd, capability_type="document")
        details = {"worker": str(WORKER), "workerExists": WORKER.is_file()}
        if not WORKER.is_file() or not (WORKER.parent / "vendor").is_dir():
            return checks.fail(tr('PaddleOCR-VL worker 或私有 vendor 闭包缺失，请重新完整解压插件归档。'), errorType="PIPELINE_DEPENDENCY_MISSING", **details)
        try:
            layout = checks.layoutWorkerConfig(merged)
            details.update(layoutModelDir=layout['layoutModelDir'], device=layout['device'])
            _, _, _, flags, warnings = self._runtime.buildCommand(merged)
            details["llamaFlags"] = flags
            details["warnings"] = warnings
            details["dependencies"] = self._worker.probe(layout, min(30, checks.timeoutSeconds(merged)))
        except CheckError as exc:
            return checks.fail(exc.message, **details, **exc.details)
        except TimeoutError:
            return checks.fail(
                tr('PaddleOCR-VL 依赖与 GPU 检查超时。请确认 NVIDIA 驱动、Paddle CUDA 运行时和版面检测设备可用。'),
                errorType="REQUEST_TIMEOUT",
                **details,
            )
        except RuntimeError as exc:
            return checks.fail(
                tr('PaddleOCR-VL 私有依赖或 GPU 初始化失败：{error}', error=exc),
                errorType="GPU_INITIALIZATION_FAILED",
                **details,
            )
        service = self._runtime.health(merged)
        return {**service, "details": {**details, **service.get("details", {})}}

    def release(self):
        with self._lock:
            active = self._worker.process is not None
            self._releaseWorker()
            self._state, self._error = "unloaded", ""
        # The llama-server belongs to the plugin-level service, not to this
        # short-lived document capability.  Its lifecycle is controlled from
        # global settings / application shutdown so an OCR backend can reuse
        # the already loaded GGUF immediately.
        return tr('[Success] 已释放文档 Pipeline worker。') if active else tr('[Success] 文档 Pipeline worker 尚未加载。')

    def stop(self):
        with self._lock:
            self._releaseWorker()
            self._state = "unloaded"

    def serviceController(self):
        return self._runtime

    def _onPartial(self, event):
        result_meta = (event.get("result") or {}).get("metadata") or {}
        emit = log.error if event.get("failed") or result_meta.get("partialBlocks") else log.debug
        emit("document page job=%s page=%s completed=%s/%s seconds=%.2f blocks=%s failed=%s warnings=%s",
             getattr(self, "_task_id", "?"), event.get("page"), event.get("completedPages"), event.get("totalPages"),
             time.monotonic()-getattr(self, "_started", time.monotonic()), result_meta.get("blockCount"),
             event.get("failed"), event.get("warnings"))
        result = event.get("result")
        if isinstance(result, dict) and isinstance(result.get("data"), dict):
            self._partialResults[event["page"]] = result
        callback = getattr(self, "on_partial", None)
        if callable(callback):
            callback(event)

    def _partialFailure(self, source, message, error_type):
        # worker 异常退出仍保留已回传的页，不能降格成完整成功或丢掉成果。
        pages, blocks, assets, warnings = [], [], [], [message]
        for _, result in sorted(self._partialResults.items()):
            data = result["data"]
            pages.extend(data.get("pages", []))
            blocks.extend(data.get("blocks", []))
            assets.extend(data.get("assets", []))
            warnings.extend(result.get("warnings", []))
        return {"code": 100, "partial": True, "errorType": error_type, "warnings": warnings,
            "text": "\n\n".join(page.get("text", "") for page in pages),
            "markdown": "\n\n".join(page.get("markdown", "") for page in pages),
            "data": {"schemaVersion": 1, "pages": pages, "blocks": blocks, "assets": assets},
            "metadata": {"schema": "DocumentResultV1", "source": str(source), "sourceStem": source.stem,
                         "pageCount": len(pages), "incomplete": True}}

    def _validateDocumentConfig(self, argd):
        checks.resourceBudget(argd, default_output=16384)
        checks.timeoutSeconds(argd, "imageMaxOutputTokens", checks.DEFAULT_IMAGE_OUTPUT_TOKENS, 256, 65536)
        checks.documentDryOptions(argd)
        try:
            budgets.page_bounds(argd.get("pageRange"))
        except budgets.BudgetError as exc:
            raise CheckError(str(exc), option="pageRange") from exc
        checks.layoutWorkerConfig(argd)

    def _ensureWorker(self, argd):
        layout = checks.layoutWorkerConfig(argd)
        _, _, baseUrl = checks.endpoint(argd)
        key = (tuple(sorted(layout.items())), baseUrl, checks.timeoutSeconds(argd), self._worker._environment().get("UMI_PLUGIN_LANGUAGE", ""))
        if self._worker.process and self._worker.process.poll() is None and self._workerKey == key:
            return
        self._releaseWorker()
        config = {
            **layout, "timeout": checks.timeoutSeconds(argd), "concurrency": 1,
            "baseUrl": baseUrl, "model": "paddlevl", "tempRoot": str(tempRoot()),
        }
        self._state = "warming"
        self._worker.start(config, max(15, checks.timeoutSeconds(argd)))
        self._workerKey = key

    def _releaseWorker(self):
        self._worker.stop()
        self._workerKey = None

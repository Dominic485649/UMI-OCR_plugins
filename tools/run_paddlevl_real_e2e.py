"""Run the packaged PaddleOCR-VL worker against a real local llama-server.

This is an acceptance helper, not an application inference path.  It keeps the
same RuntimeService/JSON-lines boundary as Umi-OCR and always shuts down only
the server process it started.
"""

from __future__ import annotations

import argparse
import ctypes
import http.client
import json
import queue
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def _request(process, responses, payload, timeout):
    process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
    process.stdin.flush()
    started = time.perf_counter()
    stages = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"worker response timed out after {timeout} seconds")
        try:
            line = responses.get(timeout=min(0.25, remaining))
        except queue.Empty:
            if process.poll() is not None:
                raise RuntimeError(f"worker exited before replying (code {process.returncode})")
            continue
        if line is None:
            raise RuntimeError(f"worker closed stdout before replying (code {process.poll()})")
        result = json.loads(line)
        if result.get("event") == "progress":
            stages.append(result)
            continue
        result["elapsed_seconds"] = time.perf_counter() - started
        result["progress"] = stages
        return result


class _FaultProxyHandler(BaseHTTPRequestHandler):
    upstream_port = 0
    fail_at = 0
    request_count = 0
    failed_requests = []
    counter_lock = threading.Lock()

    def log_message(self, *_args):
        pass

    def _handle(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else None
        with type(self).counter_lock:
            type(self).request_count += 1
            index = type(self).request_count
        if self.command == "POST" and type(self).fail_at <= index <= type(self).fail_at + 1:
            type(self).failed_requests.append(index)
            payload = b'{"error":{"message":"injected region failure","type":"server_error"}}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        connection = http.client.HTTPConnection("127.0.0.1", type(self).upstream_port, timeout=600)
        headers = {
            key: value for key, value in self.headers.items()
            if key.lower() not in {"host", "connection", "content-length", "accept-encoding"}
        }
        try:
            connection.request(self.command, self.path, body=body, headers=headers)
            response = connection.getresponse()
            payload = response.read()
            self.send_response(response.status)
            for key, value in response.getheaders():
                if key.lower() not in {"connection", "content-length", "transfer-encoding", "content-encoding"}:
                    self.send_header(key, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        finally:
            connection.close()

    do_GET = _handle
    do_POST = _handle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("spotting", "document", "both"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--document-source", type=Path)
    parser.add_argument("--plugin-root", type=Path, required=True)
    parser.add_argument("--worker-python", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--mmproj", type=Path, required=True)
    parser.add_argument("--layout-model", type=Path)
    parser.add_argument("--port", type=int, default=9931)
    parser.add_argument("--startup-timeout", type=int, default=180)
    parser.add_argument("--request-timeout", type=int, default=300)
    parser.add_argument("--fail-region-request", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for name in ("source", "document_source", "plugin_root", "worker_python", "server", "model", "mmproj", "layout_model", "output"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())

    for path in (args.source, args.plugin_root, args.worker_python, args.server, args.model, args.mmproj):
        if not path.exists():
            parser.error(f"path does not exist: {path}")
    if args.mode in ("document", "both") and (not args.layout_model or not args.layout_model.is_dir()):
        parser.error("--layout-model is required for document mode")
    if args.mode == "both" and (not args.document_source or not args.document_source.is_file()):
        parser.error("--document-source is required for both mode")

    sys.path.insert(0, str(args.plugin_root.parent))
    from win32_PaddleOCRVL_1_6.runtime import RuntimeService

    service_config = {
        "service.mode": "managed",
        "service.serverExecutable": str(args.server),
        "service.mainModel": str(args.model),
        "service.mmprojModel": str(args.mmproj),
        "service.host": "127.0.0.1",
        "service.port": args.port,
        "resources.contextLength": 8192,
        "resources.gpuLayers": "all",
        "resources.maxOutputTokens": 4096,
        "resources.slots": 1,
        "resources.batchSize": 2048,
        "resources.ubatchSize": 512,
        "resources.imageMaxTokens": 2048,
        "resources.flashAttention": "auto",
        "resources.mmprojOffload": True,
        "resources.kvOffload": True,
        "resources.cacheKeyType": "f16",
        "resources.cacheValueType": "f16",
        "resources.startupTimeoutSeconds": args.startup_timeout,
        "resources.timeoutSeconds": args.request_timeout,
        "lifecycle.autoStopMode": "never",
    }
    worker_config = {
        "mode": "spotting" if args.mode == "both" else args.mode,
        "baseUrl": f"http://127.0.0.1:{args.port}/v1",
        "timeout": args.request_timeout,
        "device": "gpu:0",
        "concurrency": 1,
        "model": "paddlevl",
    }
    if args.layout_model:
        worker_config["layoutModelDir"] = str(args.layout_model)

    service = RuntimeService()
    process = None
    proxy = None
    evidence = {"mode": args.mode, "source": str(args.source.resolve())}
    monitor_stop = threading.Event()
    peak_vram = [0]
    def sample_vram():
        try:
            library = ctypes.WinDLL("nvml.dll")
            handle = ctypes.c_void_p()
            if library.nvmlInit_v2() or library.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(handle)): return
            class Memory(ctypes.Structure):
                _fields_ = [("total",ctypes.c_uint64),("free",ctypes.c_uint64),("used",ctypes.c_uint64)]
            while not monitor_stop.wait(.02):
                value = Memory()
                if library.nvmlDeviceGetMemoryInfo(handle,ctypes.byref(value)) == 0:
                    peak_vram[0] = max(peak_vram[0],value.used)
        except (OSError,AttributeError): pass
    monitor = threading.Thread(target=sample_vram,daemon=True); monitor.start()
    started = time.perf_counter()
    try:
        evidence["serviceReady"] = service.ensure_ready(service_config)
        evidence["serviceReadySeconds"] = time.perf_counter() - started
        if not evidence["serviceReady"].get("ok"):
            raise RuntimeError(evidence["serviceReady"].get("message"))
        if args.fail_region_request:
            if args.mode != "document":
                parser.error("--fail-region-request is only valid in document mode")
            _FaultProxyHandler.upstream_port = args.port
            _FaultProxyHandler.fail_at = args.fail_region_request
            _FaultProxyHandler.request_count = 0
            _FaultProxyHandler.failed_requests = []
            proxy = ThreadingHTTPServer(("127.0.0.1", 0), _FaultProxyHandler)
            threading.Thread(target=proxy.serve_forever, daemon=True).start()
            worker_config["baseUrl"] = f"http://127.0.0.1:{proxy.server_port}/v1"
        process = subprocess.Popen(
            [str(args.worker_python), "-u", str(args.plugin_root / "worker.py")],
            cwd=str(args.plugin_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            shell=False,
        )
        responses = queue.Queue()
        def read_responses():
            for line in process.stdout:
                responses.put(line)
            responses.put(None)

        threading.Thread(target=read_responses, daemon=True).start()
        evidence["workerStart"] = _request(
            process, responses, {"op": "start", "config": worker_config}, args.request_timeout
        )
        if not evidence["workerStart"].get("ok"):
            raise RuntimeError(evidence["workerStart"].get("error"))
        evidence["response"] = _request(
            process,
            responses,
            {
                "op": worker_config["mode"],
                "path": str(args.source.resolve()),
                "options": {
                    "maxOutputTokens": 4096,
                    "mergeTables": True,
                    "relevelTitles": True,
                    "concatenatePages": True,
                    "exportAssets": True,
                },
            },
            args.request_timeout,
        )
        if args.mode == "both":
            evidence["spottingResponse"] = evidence["response"]
            if not evidence["spottingResponse"].get("ok"):
                raise RuntimeError(evidence["spottingResponse"].get("error"))
            evidence["pidAfterSpotting"] = service.get_status().get("pid")
            worker_config["mode"] = "document"
            evidence["documentWorkerStart"] = _request(
                process, responses, {"op": "start", "config": worker_config}, args.request_timeout
            )
            if not evidence["documentWorkerStart"].get("ok"):
                raise RuntimeError(evidence["documentWorkerStart"].get("error"))
            evidence["response"] = _request(
                process,
                responses,
                {
                    "op": "document",
                    "path": str(args.document_source),
                    "options": {
                        "maxOutputTokens": 4096,
                        "mergeTables": True,
                        "relevelTitles": True,
                        "concatenatePages": True,
                        "exportAssets": True,
                    },
                },
                args.request_timeout,
            )
            evidence["documentResponse"] = evidence["response"]
            evidence["pidAfterDocument"] = service.get_status().get("pid")
            evidence["sameServerPid"] = (
                evidence["pidAfterSpotting"] > 0
                and evidence["pidAfterSpotting"] == evidence["pidAfterDocument"]
            )
        if sys.platform == "win32":
            class Counters(ctypes.Structure):
                _fields_ = [("cb",ctypes.c_uint32),("faults",ctypes.c_uint32)]+[(n,ctypes.c_size_t) for n in ("peak","working","a","b","c","d","private","e")]
            ctypes.windll.kernel32.OpenProcess.restype = ctypes.c_void_p
            evidence["peak_rss_mb"] = {}
            for name,pid in (("worker",process.pid),("llama_server",service.get_status()["pid"])):
                handle = ctypes.windll.kernel32.OpenProcess(0x410,False,pid)
                counter = Counters(); counter.cb=ctypes.sizeof(counter)
                if handle and ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle),ctypes.byref(counter),counter.cb):
                    evidence["peak_rss_mb"][name] = counter.peak/1048576
                if handle: ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(handle))
        evidence["execution"] = service.get_execution_info()
        evidence["workerStop"] = _request(process, responses, {"op": "stop"}, 15)
        process.wait(timeout=15)
    except Exception as exc:
        evidence["runnerError"] = f"{type(exc).__name__}: {exc}"
    finally:
        monitor_stop.set(); monitor.join(2)
        evidence["device_total_peak_vram_mb"] = peak_vram[0]/1048576 if peak_vram[0] else None
        evidence["vram_scope"] = "entire device, includes desktop/browser allocations; serial OCR"
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=15)
            evidence["workerExitCode"] = process.returncode
            evidence["workerStderrTail"] = process.stderr.read()[-8000:]
        if proxy is not None:
            evidence["faultProxy"] = {
                "requestCount": _FaultProxyHandler.request_count,
                "failedRequests": list(_FaultProxyHandler.failed_requests),
            }
            proxy.shutdown()
            proxy.server_close()
        evidence["serviceStop"] = service.shutdown_owned()
        log_path = Path(str((evidence.get("serviceReady") or {}).get("details", {}).get("logPath") or ""))
        if log_path.is_file():
            server_log = log_path.read_text(encoding="utf-8", errors="replace")
            evidence["serverRequestCount"] = len(re.findall(r"processing task", server_log))
            evidence["serverPromptTokenCounts"] = [
                int(value) for value in re.findall(r"prompt eval time\s*=.*?/\s+(\d+) tokens", server_log)
            ]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
    response = evidence.get("response") or {}
    result = response.get("result") or {}
    print(json.dumps({
        "ok": bool(response.get("ok")),
        "code": result.get("code"),
        "items": len(result.get("data", [])) if isinstance(result.get("data"), list) else None,
        "pages": len((result.get("data") or {}).get("pages", [])) if isinstance(result.get("data"), dict) else None,
        "output": str(args.output.resolve()),
        "runnerError": evidence.get("runnerError"),
    }, ensure_ascii=False))
    return 0 if response.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

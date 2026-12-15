"""Drain child pipes independently of the user's logging level and the service lock."""
from collections import deque
import logging
import re
import threading

_ERROR = re.compile(r"^(?:\S+\s+[EF]\s+|\[?[EF]:|Traceback |.*(?:Error|Exception):\s)|"
                    r"(?:^|\s)\[?(?:error|fatal)(?:\]|:|\s)|\b(?:out of memory|assertion failed|unhandled exception)\b", re.I)
_LAYERS = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
_VISION = re.compile(r"using (\S+) backend")


class ProcessLog:
    def __init__(self, source, process, stream):
        self.logger = logging.getLogger("Umi-OCR.native." + source)
        self.process = process
        self.tail = deque(maxlen=40)
        self.layers = self.vision = None
        self.detected = threading.Event()
        self.expected = threading.Event()
        self.thread = threading.Thread(target=self._read, args=(stream,), daemon=True,
                                       name="log-" + source)
        self.thread.start()

    def _read(self, stream):
        try:
            traceback = False
            for raw in stream:
                line = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw).rstrip()
                if not line:
                    continue
                self.tail.append(line[-2048:])
                if not self.detected.is_set():
                    self.layers = self.layers or _LAYERS.search(line)
                    self.vision = self.vision or _VISION.search(line)
                    if self.layers and self.vision:
                        self.detected.set()
                traceback = traceback or line.startswith("Traceback (most recent call last)")
                if traceback or _ERROR.search(line):
                    self.logger.error("pid=%d %s", self.process.pid, line)
                    if traceback and not line.startswith((" ", "Traceback ")):
                        traceback = False
                else:
                    self.logger.debug("pid=%d %s", self.process.pid, line)
        except (OSError, ValueError):
            if not self.expected.is_set():
                self.logger.exception("Failed to read child process output")
        finally:
            stream.close()
            if not self.expected.is_set():
                code = self.process.wait()
                if not self.expected.is_set():
                    self.logger.error("Unexpected exit pid=%s exitCode=%s", self.process.pid, code)

    def device(self):
        if not self.detected.wait(1):
            return None
        count, total = map(int, self.layers.groups())
        vision_gpu = "CPU" not in self.vision.group(1).upper()
        return "GPU" if count == total and vision_gpu else "CPU" if count == 0 and not vision_gpu else "GPU+CPU"

    def finish(self):
        self.thread.join(timeout=2)

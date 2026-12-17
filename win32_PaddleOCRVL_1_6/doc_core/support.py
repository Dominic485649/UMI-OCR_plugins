"""Single-page adapter for the extracted PaddleX algorithms."""
import base64
import http.client
import io
import json
import logging
from pathlib import Path
import numpy as np
import cv2
from PIL import Image


class BasePipeline:
    def __init__(self, **options):
        pass


class BaseResult(dict):
    @property
    def json(self):
        return self._to_json()

    @property
    def markdown(self):
        return self._to_markdown()


class LayoutResult(BaseResult):
    def _to_json(self):
        return {"res": {k:v for k,v in self.items() if k != 'input_img'}}


class Batch:
    def __init__(self, item):
        self.instances = [item]
        self.input_paths = [item if isinstance(item, str) else None]
        self.page_indexes = [None]
        self.page_counts = [None]

    def __len__(self):
        return 1


class ImageBatchSampler:
    def __init__(self, batch_size):
        self.batch_size = 1

    def __call__(self, item):
        yield Batch(item)


class ReadImage:
    def __init__(self, format):
        self.format = format

    def __call__(self, items):
        return [cv2.imdecode(np.fromfile(x, np.uint8), cv2.IMREAD_COLOR)
                if isinstance(x, str) else x for x in items]


def load_pipeline_config(name):
    return json.loads(Path(__file__).with_name("config.json").read_text("utf8"),
                      object_hook=lambda d: {int(k) if k.isdigit() else k: v for k,v in d.items()})


class LocalPredictor:
    def __init__(self, port, remaining):
        self.port = port
        self.remaining = remaining
        self.signals = []

    def predict(self, inputs, **options):
        for item in inputs:
            out = io.BytesIO()
            Image.fromarray(cv2.cvtColor(item["image"], cv2.COLOR_BGR2RGB)).save(out, "PNG")
            image = "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()
            body = {"model":"paddlevl", "temperature":0, "max_tokens":options.get("max_new_tokens") or 4096,
                    "messages":[{"role":"user","content":[
                        {"type":"image_url","image_url":{"url":image}},
                        {"type":"text","text":item["query"]}]}]}
            if options.get("repetition_penalty") is not None:
                body.update(repeat_penalty=options["repetition_penalty"], repeat_last_n=128)
            if options.get("dry_multiplier", 0) > 0:
                # 允许正常的短重复；只对持续重复的 token 序列逐步加大惩罚。
                body.update(dry_multiplier=options["dry_multiplier"], dry_allowed_length=12, dry_penalty_last_n=128)
            client = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.remaining())
            try:
                client.request("POST","/v1/chat/completions",json.dumps(body),{"Content-Type":"application/json"})
                response = client.getresponse()
                if response.status != 200:
                    raise RuntimeError(f"llama.cpp HTTP {response.status}: {response.read(512)!r}")
                data = json.loads(response.read(8 << 20))
            finally:
                client.close()
            choice = data["choices"][0]
            self.signals.append({"finishReason":choice["finish_reason"],
                                 "completionTokens":data.get("usage", {}).get("completion_tokens")})
            yield {"result":choice["message"]["content"]}

    def close(self):
        pass


def heading_centers(values, k):
    # One-dimensional greedy k-means++ with the upstream seed and Lloyd updates.
    x = np.asarray(values, dtype=float).ravel()
    rng = np.random.RandomState(42)
    centers = [x[rng.choice(len(x), p=np.full(len(x), 1 / len(x)))]]
    dist = (x - centers[0]) ** 2
    for _ in range(1, k):
        picks = np.searchsorted(dist.cumsum(), rng.random_sample(2 + int(np.log(k))) * dist.sum())
        candidates = x[picks.clip(max=len(x)-1)]
        scores = np.minimum(dist, (candidates[:,None]-x)**2)
        best = scores.sum(axis=1).argmin()
        centers.append(candidates[best])
        dist = scores[best]
    centers = np.array(centers)
    for _ in range(300):
        labels = np.abs(x[:,None]-centers).argmin(axis=1)
        updated = np.array([x[labels==i].mean() if np.any(labels==i) else centers[i] for i in range(k)])
        shift = np.sum((updated-centers)**2)
        centers = updated
        if shift <= np.var(x)*1e-4:
            break
    return centers

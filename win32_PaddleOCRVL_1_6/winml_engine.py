"""只替换版面执行器，使用既有 PaddleX 文档编排和本机 llama.cpp 客户端。"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .checks import tr
    from .winml_layout import LayoutPredictor, verify_model
else:
    from checks import tr
    from winml_layout import LayoutPredictor, verify_model


PADDLEX_VERSION = '3.8.0'


def _components():
    from doc_core.pipeline import _PaddleOCRVLPipeline
    from doc_core.support import load_pipeline_config, LocalPredictor
    return load_pipeline_config, LocalPredictor, _PaddleOCRVLPipeline


def _worker(runtime, config, root=None):
    if __package__:
        from .winml_native import WinMLWorker
        from .winml_job import attach
    else:
        from winml_native import WinMLWorker
        from winml_job import attach

    class OwnedLayoutWorker(WinMLWorker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            try:
                self._close_job = attach(self._process.pid)
            except OSError:
                super().close()
                raise

        def close(self):
            try:
                super().close()
            finally:
                close_job, self._close_job = self._close_job, None
                if close_job is not None:
                    close_job()

    root = root or verify_model(config['layoutModelDir'])
    device, adapter = config.get('device', 'gpu'), config.get('adapterIndex', -1)
    worker = OwnedLayoutWorker(runtime['worker'], root, device=device, adapter=adapter)
    try:
        status = worker.status()
        if status.get('runtime') != runtime['onnxRuntime'] or status.get('device') != device.upper():
            raise RuntimeError(tr('GPU_INITIALIZATION_FAILED：版面 worker 运行时或设备不匹配。'))
        return worker, status
    except BaseException:
        worker.close()
        raise


def probe(runtime, config):
    load_pipeline_config, _, _ = _components()
    config = config or {}
    result = {'docCore': PADDLEX_VERSION, 'pipeline': 'winml-ort-v1', 'paddleRequired': False}
    # Spotting 不需要版面模型，也不打开版面设备。
    if config.get('mode') == 'document':
        worker, status = _worker(runtime, config)
        with worker:
            options = load_pipeline_config('PaddleOCR-VL-1.8')['SubModules']['LayoutDetection']
            layout = LayoutPredictor(worker, options, lambda: 30)
            result.update(layout=status, placement=layout.placement['providers'])
    return result


def create(runtime, config, remaining):
    load_pipeline_config, DocVLMGenAIClientPredictor, Pipeline = _components()
    mode = config.get('mode')
    if mode not in ('document', 'spotting'):
        raise ValueError(tr('INVALID_CONFIGURATION：未知 WinML 文档模式。'))
    base_url = config.get('baseUrl')
    endpoint = urlsplit(base_url or '')
    if (endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1' or not endpoint.port
            or endpoint.username or endpoint.password or endpoint.path.rstrip('/') != '/v1' or endpoint.query or endpoint.fragment):
        raise ValueError(tr('INVALID_CONFIGURATION：区域识别仅使用本宿主拥有的本机 llama.cpp 端点。'))
    pipeline = load_pipeline_config('PaddleOCR-VL-1.8')
    document = mode == 'document'
    pipeline.update(use_doc_postprocess=True, doc_postprocess_device="cpu",
                    doc_postprocess_models_dir=str(Path(__file__).parent / "resources" / "doc-postprocess"),
                    use_doc_preprocessor=False, use_layout_detection=document, use_chart_recognition=document,
                    use_seal_recognition=document, use_ocr_for_image_block=document, format_block_content=False,
                    merge_layout_blocks=True, layout_prep_cpu_workers=0, use_queues=False)
    layout = worker = None
    if document:
        worker, _ = _worker(runtime, config)
    try:
        class WinMLPipeline(Pipeline):
            prep = None

            def predict(self, source, preprocess_options=None, **kwargs):
                import time
                import json
                from pathlib import Path
                from vision.preprocess import Preprocessor
                from vision.coordinates import restore_polygon
                options = preprocess_options or {}
                if document:
                    kwargs["use_layout_deform"] = bool(options.get("layoutDeform", False))
                flags = dict(docOrientation=options.get("docOrientation", True),
                             useDocUnwarping=options.get("undistort", True) and not kwargs.get("use_layout_deform", False))
                if not any(flags.values()):
                    yield from super().predict(source, **kwargs)
                    return
                if self.prep is None:
                    root = Path(__file__).parent / "models"
                    prep = Preprocessor()
                    prep._model_config = json.loads((root / "model-config.json").read_text("utf8"))
                    prep._graphs = {}
                    prep._worker, _ = _worker(runtime, config, root)
                    self.prep = prep
                prep = self.prep
                prep._options = flags
                for role, enabled in zip(("doc_orientation","doc_unwarp"), flags.values()):
                    if enabled and role not in prep._graphs:
                        prep._graphs[role] = prep._worker.load(role)
                image, undo = prep._preprocess(self.img_reader([source])[0], time.monotonic()+remaining())
                for result in super().predict(image, **kwargs):
                    result["input_path"] = source
                    result["width"], result["height"] = undo["original_size"]
                    spotting = result.get("spotting_res")
                    if spotting:
                        spotting["rec_polys"] = [restore_polygon(poly, **undo) for poly in spotting["rec_polys"]]
                    for block in result.get("parsing_res_list", []):
                        x,y,r,b = block.bbox
                        pts = block.polygon_points
                        if pts is None or not len(pts):
                            pts = [(x,y),(r,y),(r,b),(x,b)]
                        block.polygon_points = restore_polygon(pts, **undo)
                        xs,ys = zip(*block.polygon_points)
                        block.bbox = [min(xs),min(ys),max(xs),max(ys)]
                    for box in (result.get("layout_det_res") or {}).get("boxes", []):
                        x, y, r, b = box["coordinate"]
                        points = box.get("polygon_points")
                        if points is None or not len(points):
                            points = [(x,y),(r,y),(r,b),(x,b)]
                        box["polygon_points"] = restore_polygon(points, **undo)
                        xs, ys = zip(*box["polygon_points"])
                        box["coordinate"] = [min(xs),min(ys),max(xs),max(ys)]
                        if box.get("quad") is not None:
                            box["quad"] = restore_polygon(box["quad"], **undo)
                    yield result

            def create_model(self, conf, **options):
                nonlocal layout
                model_name = conf['model_name']
                if model_name == 'PP-DocLayoutV4' and document:
                    layout = LayoutPredictor(worker, options, remaining)
                    return layout
                if model_name == 'PaddleOCR-VL-1.8-0.9B':
                    return DocVLMGenAIClientPredictor(endpoint.port, remaining)
                raise RuntimeError(tr('PIPELINE_DEPENDENCY_MISSING：不从外部下载或初始化其它模型。'))

            def close(self):
                try:
                    super().close()
                finally:
                    if self.prep is not None:
                        self.prep._worker.close()
                    if layout is not None:
                        layout.close()

        return WinMLPipeline(pipeline, device='cpu')
    except BaseException:
        if worker is not None:
            worker.close()
        raise

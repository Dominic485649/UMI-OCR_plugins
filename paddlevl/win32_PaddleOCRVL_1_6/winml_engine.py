"""只替换版面执行器，使用既有 PaddleX 文档编排和本机 llama.cpp 客户端。"""
from __future__ import annotations

from urllib.parse import urlsplit

if __package__:
    from .checks import tr
    from .winml_layout import LayoutPredictor, verify_model
else:
    from checks import tr
    from winml_layout import LayoutPredictor, verify_model


PADDLEX_VERSION = '3.7.2'


def _components():
    import paddlex
    from paddlex.inference import load_pipeline_config
    from paddlex.inference.models.doc_vlm.predictor import DocVLMGenAIClientPredictor
    from paddlex.inference.pipelines.paddleocr_vl.pipeline import _PaddleOCRVLPipeline

    if paddlex.__version__ != PADDLEX_VERSION:
        raise RuntimeError(tr('PIPELINE_DEPENDENCY_MISSING：编排器的固定 PaddleX 版本不匹配。'))
    return load_pipeline_config, DocVLMGenAIClientPredictor, _PaddleOCRVLPipeline


def _worker(runtime, config):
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

    root = verify_model(config['layoutModelDir'])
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
    result = {'paddlex': PADDLEX_VERSION, 'pipeline': 'winml-ort-v1', 'paddleRequired': False}
    # Spotting 不需要版面模型，也不打开版面设备。
    if config.get('mode') == 'document':
        worker, status = _worker(runtime, config)
        with worker:
            options = load_pipeline_config('PaddleOCR-VL-1.6')['SubModules']['LayoutDetection']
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
    pipeline = load_pipeline_config('PaddleOCR-VL-1.6')
    document = mode == 'document'
    pipeline.update(use_doc_preprocessor=False, use_layout_detection=document, use_chart_recognition=document,
                    use_seal_recognition=document, use_ocr_for_image_block=document, format_block_content=False,
                    merge_layout_blocks=True, layout_prep_cpu_workers=0, use_queues=False)
    layout = worker = None
    if document:
        worker, _ = _worker(runtime, config)
    try:
        class WinMLPipeline(Pipeline):
            def create_model(self, conf, **options):
                nonlocal layout
                model_name = conf['model_name']
                if model_name == 'PP-DocLayoutV3' and document:
                    layout = LayoutPredictor(worker, options, remaining)
                    return layout
                if model_name == 'PaddleOCR-VL-1.6-0.9B':
                    return DocVLMGenAIClientPredictor(model_name=model_name, batch_size=1, engine_config={
                        'backend': 'llama-cpp-server', 'server_url': base_url, 'max_concurrency': 1,
                        'client_kwargs': {'model_name': 'paddlevl', 'timeout': int(config.get('timeout', 120)), 'max_retries': 0},
                    })
                raise RuntimeError(tr('PIPELINE_DEPENDENCY_MISSING：不从外部下载或初始化其它模型。'))

            def close(self):
                try:
                    super().close()
                finally:
                    if layout is not None:
                        layout.close()

        return WinMLPipeline(pipeline, device='cpu')
    except BaseException:
        if worker is not None:
            worker.close()
        raise

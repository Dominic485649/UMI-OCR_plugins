"""在同一锁定 PaddleX 后处理下对照 Paddle GPU、WinML CPU 与 WinML DirectML。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time


PLUGIN = 'win32_PaddleOCRVL_1_6'
SOURCE = Path(__file__).resolve().parents[1] / PLUGIN


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def locked_copy(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def boot(installed, audit):
    audit.mkdir()
    for folder in ('cache', 'cuda-cache', 'tmp'):
        (audit / folder).mkdir()
    os.environ.update(PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK='True', PADDLE_PDX_DISABLE_DEVICE_FALLBACK='True',
                      PADDLE_PDX_CACHE_HOME=str(audit / 'cache'), PADDLE_HOME=str(audit / 'cache'),
                      HF_HOME=str(audit / 'cache'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      CUDA_CACHE_PATH=str(audit / 'cuda-cache'), TEMP=str(audit / 'tmp'), TMP=str(audit / 'tmp'))
    def local_only(event, args):
        if (event == 'socket.connect' and isinstance(args[1], tuple) and args[1][0] not in ('127.0.0.1', '::1')
                or event == 'socket.getaddrinfo' and args[0] not in (None, '127.0.0.1', '::1', 'localhost')):
            raise RuntimeError('版面对照不访问外部网络。')
    sys.addaudithook(local_only)
    loader = load(installed / 'runtime_archive_bootstrap.py', '_installed_vl_bootstrap')
    archives = loader.prepare_archives(installed)
    vendor = installed / 'vendor'
    shared = loader.prepare_shared(installed, archives) if hasattr(loader, 'prepare_shared') else None
    sites = [str(group.site) for group in shared[0]] if shared else []
    sys.path[:0] = [*sites, *archives, str(vendor)]
    if shared:
        return loader.mount_shared_worker(shared)
    # 固定旧包在独立进程内使用私有 CUDA 闭包。仅为旧版对照按该包的 worker 布局引导。
    candidates = [vendor / 'paddle/base', *sorted((vendor / 'nvidia').iterdir())]
    directories = [path / 'bin' if (path / 'bin').is_dir() else path for path in candidates]
    directories = [path for path in directories if path.is_dir()]
    os.environ['PATH'] = os.pathsep.join([*(str(path) for path in reversed(directories)), os.environ.get('PATH', '')])
    return [os.add_dll_directory(str(path)) for path in directories]


def generated_sample():
    import cv2
    import numpy as np
    image = np.full((1100, 1440, 3), 255, np.uint8)
    cv2.putText(image, 'MULTICOLUMN REPORT', (120, 126), 0, 2.6, (25, 25, 25), 4, cv2.LINE_AA)
    for x, heading in ((95, 'LEFT SECTION'), (800, 'RIGHT SECTION')):
        cv2.putText(image, heading, (x, 224), 0, 1.25, (25, 25, 25), 3, cv2.LINE_AA)
        for y, text in zip(range(290, 520, 56), ('Regional totals and changes', 'Current quarter is higher',
                                                  'Source totals are recorded', 'Next review is in January', 'End of this section')):
            cv2.putText(image, text, (x, y), 0, 0.94, (40, 42, 75), 2, cv2.LINE_AA)
        cv2.line(image, (x, 570), (x + 460, 570), (0, 0, 0), 2)
    for y in range(615, 846, 46):
        cv2.line(image, (99, y), (746, y), (0, 0, 0), 2)
    for x in (99, 300, 527, 746):
        cv2.line(image, (x, 615), (x, 845), (0, 0, 0), 2)
    for row in range(5):
        for i, x in enumerate((110, 313, 539)):
            cv2.putText(image, ['Region', 'Volume', 'Amount'][i] if row == 0 else f'{row * (10 + i)}',
                        (x, 644 + row * 46), 0, 0.88, (30, 30, 30), 2, cv2.LINE_AA)
    return image


def serial_boxes(boxes):
    import numpy as np
    return [{'class': int(b['cls_id']), 'label': b['label'], 'order': b.get('order'), 'score': float(b['score']),
             'bbox': [int(v) for v in b['coordinate']], 'polygon': np.asarray(b['polygon_points']).tolist()}
            for b in boxes]


def polygon_iou(a, b, shape):
    import cv2
    import numpy as np
    height, width = shape[:2]
    scale = min(1, 1000 / max(height, width))
    dims = (int(height * scale) + 2, int(width * scale) + 2)
    masks = []
    for polygon in (a, b):
        mask = np.zeros(dims, np.uint8)
        cv2.fillPoly(mask, [np.rint(np.asarray(polygon) * scale).astype(np.int32)], 1)
        masks.append(mask)
    u, v = masks
    size = (u | v).sum()
    return float((u & v).sum() / size) if size else 0


def compare(old, new, shape):
    dimensions = max(shape[:2])
    rows = []
    for a, b in zip(old, new):
        same = (a['class'], a['label'], a['order']) == (b['class'], b['label'], b['order'])
        delta = abs(a['score'] - b['score'])
        edges = max(abs(x - y) for x, y in zip(a['bbox'], b['bbox'], strict=True))
        polygons = polygon_iou(a['polygon'], b['polygon'], shape)
        rows.append({'label': a['label'], 'matchesClassAndOrder': same, 'scoreDelta': delta, 'bboxEdgeDelta': edges,
                     'polygonIou': polygons, 'passes': same and delta <= 0.03 and edges <= max(3, 0.005 * dimensions)
                     and polygons >= 0.85})
    return {'baselineCount': len(old), 'winmlCount': len(new), 'comparisons': rows,
            'matched': len(old) == len(new) and bool(rows) and all(row['passes'] for row in rows)}


def run(args, audit):
    import cv2
    import numpy as np
    import paddlex
    from paddlex import create_predictor
    from paddlex.inference import load_pipeline_config

    winml = load(args.winml_client, '_winml_worker_client')
    layout = load(SOURCE / 'winml_layout.py', '_winml_layout')
    model_root = layout.verify_model(args.onnx_models)
    options = load_pipeline_config('PaddleOCR-VL-1.6')['SubModules']['LayoutDetection']
    settings = {name: options[name] for name in ('threshold', 'layout_nms', 'layout_unclip_ratio', 'layout_merge_bboxes_mode')}
    fixed_paddle = {'inference.json': '2b68367c5b312a03de5a6e1642c597c8f95165a7e40cd59c6700cf4a5042f4fd',
                    'inference.pdiparams': '70bd316b0582769ec968829fd1feb1a6a58b7c941b938327e551b6b12b45c137'}
    for name, checksum in fixed_paddle.items():
        if locked_copy(args.paddle_models / name) != checksum:
            raise ValueError(f'固定 Paddle 基线已变化：{name}')
    page = cv2.imdecode(np.fromfile(args.image, np.uint8), cv2.IMREAD_COLOR)
    if page is None:
        raise ValueError('原有结构文档样本无法解码。')
    pages = {'existingComplex': page, 'multicolumnLandscape': generated_sample()}
    new_page = audit / 'multicolumn-landscape.png'
    if not cv2.imwrite(str(new_page), pages['multicolumnLandscape']):
        raise IOError('无法保存可重现的多栏样本。')
    baseline = create_predictor(model_name='PP-DocLayoutV3', model_dir=str(args.paddle_models), device=args.paddle_device, **settings)
    verdict = {'paddlexVersion': paddlex.__version__, 'paddleModel': fixed_paddle, 'winmlModel': layout.LAYOUT_SHA256,
               'inputs': {'existingComplex': locked_copy(args.image), 'multicolumnLandscape': locked_copy(new_page)},
               'pages': {}}
    for name, image in pages.items():
        result, = baseline([image], layout_shape_mode='poly', filter_overlap_boxes=False)
        verdict['pages'][name] = {'size': list(image.shape[:2]), 'paddle': serial_boxes(result['boxes']), 'modes': {}}
    baseline.close()
    del baseline
    for mode in ('cpu', 'gpu'):
        profile = audit / mode
        profile.mkdir()
        with winml.WinMLWorker(args.worker, model_root, device=mode, adapter=args.adapter if mode == 'gpu' else -1,
                               profile_dir=profile) as worker:
            model = layout.LayoutPredictor(worker, settings, lambda: 90)
            runtime = worker.status()
            for name, image in pages.items():
                now = time.perf_counter()
                result, = model([image], layout_shape_mode='poly', filter_overlap_boxes=False)
                boxes = serial_boxes(result['boxes'])
                row = verdict['pages'][name]
                row['modes'][mode] = {'boxes': boxes, 'comparison': compare(row['paddle'], boxes, image.shape),
                                     'ms': round((time.perf_counter() - now) * 1000, 2), 'runtime': runtime,
                                     'placement': model.placement['providers']}
    verdict['passed'] = all(result['comparison']['matched'] for item in verdict['pages'].values() for result in item['modes'].values())
    return verdict


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ('installed', 'paddle-models', 'onnx-models', 'worker', 'winml-client', 'image', 'output'):
        parser.add_argument('--' + item, type=Path, required=True)
    parser.add_argument('--adapter', type=int, default=-1)
    parser.add_argument('--paddle-device', default='gpu:0')
    args = parser.parse_args()
    handles = boot(args.installed, args.output)
    result = run(args, args.output)
    with (args.output / 'results.json').open('x', encoding='utf-8') as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    print(json.dumps({name: {mode: value['comparison'] for mode, value in row['modes'].items()} for name, row in result['pages'].items()}, ensure_ascii=False))
    raise SystemExit(0 if result['passed'] else 2)

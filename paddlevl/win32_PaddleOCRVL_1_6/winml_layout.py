"""用 Windows ML 替换 PP-DocLayoutV3 的张量执行；保留锁定 PaddleX 版面后处理。"""
from __future__ import annotations

import hashlib
from pathlib import Path
import stat
import sys


def tr(template, **values):
    # 构建和版面对照可按文件加载本模块，不要求挂载宿主翻译器。
    checks = sys.modules.get(f'{__package__}.checks' if __package__ else 'checks')
    return checks.tr(template, **values) if checks else template.format(**values)


ROLE = 'document_layout'
LAYOUT_SHA256 = '45bf71750b00739a41fc209f132eb104a4d6b5bb29483c9078164d8b87cf28ba'
LAYOUT_BYTES = 130502049
LAYOUT_REVISION = '46bbdf188bb0a772c08aed74882ce7e51a8f1ea6'
SIZE = 800
LABELS = ['abstract', 'algorithm', 'aside_text', 'chart', 'content', 'display_formula', 'doc_title',
          'figure_title', 'footer', 'footer_image', 'footnote', 'formula_number', 'header', 'header_image',
          'image', 'inline_formula', 'number', 'paragraph_title', 'reference', 'reference_content', 'seal',
          'table', 'text', 'vertical_text', 'vision_footnote']
INPUTS = {'im_shape': [-1, 2], 'image': [-1, 3, SIZE, SIZE], 'scale_factor': [-1, 2]}
OUTPUTS = {'fetch_name_0': ('float32', [-1, 7]), 'fetch_name_1': ('int32', [-1]),
           'fetch_name_2': ('int32', [-1, 200, 200])}


def verify_model(root, *, digest=True):
    root = Path(root).absolute()
    file = root / ROLE / 'inference.onnx'
    if '..' in root.parts or str(root).startswith('\\\\'):
        raise ValueError(tr('LAYOUT_MODEL_MISSING：请选择本地 PP-DocLayoutV3 ONNX 模型根。'))
    for part in (file, *file.parents):
        try:
            info = part.lstat()
        except FileNotFoundError as exc:
            raise ValueError(tr('LAYOUT_MODEL_MISSING：模型根应含 document_layout/inference.onnx。')) from exc
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError(tr('LAYOUT_MODEL_MISSING：不接受经链接加载的版面模型。'))
    file_info = file.lstat()
    if not stat.S_ISREG(file_info.st_mode) or file_info.st_size != LAYOUT_BYTES:
        raise ValueError(tr('LAYOUT_MODEL_MISSING：PP-DocLayoutV3 ONNX 字节数不匹配。'))
    if digest:
        with file.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != LAYOUT_SHA256:
                raise ValueError(tr('LAYOUT_MODEL_MISSING：PP-DocLayoutV3 ONNX 摘要不匹配。'))
    return root


class LayoutPredictor:
    def __init__(self, worker, options, remaining):
        from paddlex.inference.models.layout_analysis.processors import LayoutAnalysisProcess
        from paddlex.inference.models.layout_analysis.result import LayoutAnalysisResult
        from paddlex.inference.models.object_detection import processors

        self._result = LayoutAnalysisResult
        # 版面配置固定为 official inference.yml: RGB、BICUBIC、非等比 800²、[0,1]、无 padding。
        self._pre = (processors.ReadImage(format='RGB'), processors.Resize((SIZE, SIZE), keep_ratio=False, interp='BICUBIC'),
                     processors.Normalize(mean=[0.0] * 3, std=[1.0] * 3, scale=1 / 255), processors.ToCHWImage())
        self._batch = processors.ToBatch(('img_size', 'img', 'scale_factors'))
        self._post = LayoutAnalysisProcess(labels=list(LABELS), scale_size=[SIZE, SIZE])
        self._options = options
        self._remaining = remaining
        self._worker = worker
        graph = worker.load(ROLE)
        if ({row['name']: (row['type'], row['shape']) for row in graph['inputs']} !=
                {name: ('float32', shape) for name, shape in INPUTS.items()}
                or {row['name']: (row['type'], row['shape']) for row in graph['outputs']} != OUTPUTS):
            raise ValueError(tr('INVALID_MODEL_OUTPUT：PP-DocLayoutV3 ONNX 输入或输出契约不匹配。'))
        self.placement = graph

    def __call__(self, images, *, threshold=None, layout_nms=False, layout_unclip_ratio=None,
                 layout_merge_bboxes_mode=None, layout_shape_mode='auto', filter_overlap_boxes=True, skip_order_labels=None):
        import numpy as np

        for image in images:
            self._remaining()
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(tr('INVALID_MODEL_OUTPUT：版面输入必须是 BGR uint8 页面。'))
            datas = [image]
            for transform in self._pre:
                datas = transform(datas)
            image_shape, image_tensor, scale_factor = self._batch(datas)
            tensors = self._worker.run(ROLE, dict(im_shape=image_shape, image=image_tensor, scale_factor=scale_factor),
                                       timeout=self._remaining())
            boxes, counts, masks = unpack_outputs(tensors)
            box_result, = self._post([{'boxes': boxes, 'masks': masks}], datas,
                                     threshold=self._options['threshold'] if threshold is None else threshold,
                                     layout_nms=layout_nms or self._options['layout_nms'],
                                     layout_unclip_ratio=layout_unclip_ratio or self._options['layout_unclip_ratio'],
                                     layout_merge_bboxes_mode=layout_merge_bboxes_mode or self._options['layout_merge_bboxes_mode'],
                                     layout_shape_mode=layout_shape_mode, filter_overlap_boxes=filter_overlap_boxes,
                                     skip_order_labels=skip_order_labels)
            if layout_shape_mode == 'poly' and any(len(box.get('polygon_points', [])) < 4 for box in box_result):
                raise ValueError(tr('INVALID_MODEL_OUTPUT：版面模型没有恢复选中区域的多边形。'))
            # 使用与原预测器相同的结果类型：内部可绘制原图，公开 JSON 只含版面数据。
            yield self._result({'input_path': None, 'page_index': None, 'input_img': image, 'boxes': box_result})

    def close(self):
        self._worker.close()


def unpack_outputs(tensors):
    import numpy as np

    if set(tensors) != set(OUTPUTS):
        raise ValueError(tr('INVALID_MODEL_OUTPUT：版面输出张量集合有变化。'))
    boxes, counts, masks = (tensors[name] for name in OUTPUTS)
    if (counts.shape != (1,) or counts.dtype != np.int32 or boxes.ndim != 2 or boxes.shape[1] != 7
            or boxes.dtype != np.float32 or masks.dtype != np.int32 or masks.shape != (len(boxes), 200, 200)
            or not 0 <= counts[0] == len(boxes) <= 300 or not np.isfinite(boxes).all()):
        raise ValueError(tr('INVALID_MODEL_OUTPUT：版面框、计数和掩码不匹配。'))
    labels, scores, order = boxes[:, 0], boxes[:, 1], boxes[:, 6]
    valid = labels >= 0
    if ((labels < -1).any() or (labels >= len(LABELS)).any() or (labels != np.floor(labels)).any()
            or (scores[valid] < 0).any() or (scores[valid] > 1).any() or (order[valid] != np.floor(order[valid])).any()
            or (masks.size and (masks.min() < 0 or masks.max() > 1))):
        raise ValueError(tr('INVALID_MODEL_OUTPUT：版面类别、置信度、阅读顺序或二值掩码无效。'))
    # PaddleX 原后处理就地舍入框。保留未经改变的推理张量供审计。
    return boxes.copy(), counts, masks

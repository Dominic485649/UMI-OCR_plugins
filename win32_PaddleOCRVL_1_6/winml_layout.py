"""用 Windows ML 替换 PP-DocLayoutV4 的张量执行；保留锁定 PaddleX 版面后处理。"""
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
LAYOUT_SHA256 = '88729081d05408c7435a0c8766dc62f03d655767cca220bae00742e7a0cdf49a'
LAYOUT_BYTES = 136864450
LAYOUT_REVISION = '70eac53301e3c064b848e7c9ec89b30a6f8d65ff'
SIZE = 800
# 顺序对应模型的 cls_id；设置菜单也使用这份类别表。
LABEL_NAMES = {
    'abstract': '摘要', 'algorithm': '算法或代码', 'aside_text': '旁注', 'chart': '图表',
    'content': '目录', 'display_formula': '独立公式', 'doc_title': '文档标题',
    'figure_title': '图片标题', 'footer': '页脚', 'footer_image': '页脚图片',
    'footnote': '脚注', 'formula_number': '公式编号', 'header': '页眉', 'header_image': '页眉图片',
    'image': '图片', 'inline_formula': '行内公式', 'number': '页码', 'paragraph_title': '段落标题',
    'reference': '参考文献标题', 'reference_content': '参考文献正文', 'seal': '印章',
    'table': '表格', 'text': '正文', 'vertical_text': '竖排文字', 'vision_footnote': '图片注释',
}
LABELS = list(LABEL_NAMES)
INPUTS = {'im_shape': [-1, 2], 'image': [-1, 3, SIZE, SIZE], 'scale_factor': [-1, 2]}
OUTPUTS = {
    'fetch_name_0': ('float32', [-1, 10]),
    'fetch_name_1': ('int32', [-1]),
    'fetch_name_2': ('int64', [-1, 300]),
    'fetch_name_3': ('float32', [-1, 300, 300]),
    'fetch_name_4': ('float32', [-1, 300, 300]),
    'fetch_name_5': ('float32', [-1, 5]),
}


def verify_model(root, *, digest=True):
    root = Path(root).absolute()
    file = root / ROLE / 'inference.onnx'
    if '..' in root.parts or str(root).startswith('\\\\'):
        raise ValueError(tr('LAYOUT_MODEL_MISSING：请选择本地 PP-DocLayoutV4 ONNX 模型根。'))
    for part in (file, *file.parents):
        try:
            info = part.lstat()
        except FileNotFoundError as exc:
            raise ValueError(tr('LAYOUT_MODEL_MISSING：模型根应含 document_layout/inference.onnx。')) from exc
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError(tr('LAYOUT_MODEL_MISSING：不接受经链接加载的版面模型。'))
    file_info = file.lstat()
    if not stat.S_ISREG(file_info.st_mode) or file_info.st_size != LAYOUT_BYTES:
        raise ValueError(tr('LAYOUT_MODEL_MISSING：PP-DocLayoutV4 ONNX 字节数不匹配。'))
    if digest:
        with file.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != LAYOUT_SHA256:
                raise ValueError(tr('LAYOUT_MODEL_MISSING：PP-DocLayoutV4 ONNX 摘要不匹配。'))
    return root


def _recover_code_extent(prediction, image, threshold):
    if threshold != 0.30:
        return threshold
    import cv2
    import numpy as np

    boxes = prediction['boxes']
    labels, scores, coords = boxes[:, 0], boxes[:, 1], boxes[:, 2:]
    keep = (scores > threshold) & (labels >= 0)
    widths, heights = (coords[:, 2:] - coords[:, :2]).T
    areas = widths * heights
    table_label = LABELS.index('table')
    candidates = np.flatnonzero((labels == LABELS.index('algorithm')) & (scores > 0.27) & ~keep)
    recovered = False
    for index in candidates[np.argsort(-scores[candidates])]:
        x0, y0, x1, y1 = coords[index]
        overlap = (np.minimum(coords[:, 2:], [x1, y1]) - np.maximum(coords[:, :2], [x0, y0])).clip(0).prod(axis=1)
        # The longer code box must extend one incomplete table without covering another block.
        included = keep & (overlap > 0) & (overlap >= 0.5 * areas)
        if np.count_nonzero(included) != 1:
            continue
        table = np.flatnonzero(included)[0]
        if (labels[table] != table_label or overlap[table] < 0.9 * areas[table]
                or abs(y0 - coords[table, 1]) > 0.25 * heights[table]
                or y1 - coords[table, 3] < 0.5 * heights[table]):
            continue
        left, top, right, bottom = np.clip(
            [x0, coords[table, 3], x1, y1], 0, [image.shape[1], image.shape[0]] * 2
        ).astype(int)
        tail = image[top:bottom, left:right]
        if not tail.size:
            continue
        gray = cv2.cvtColor(tail, cv2.COLOR_BGR2GRAY)
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        rows = (ink > 0).mean(axis=1) >= 0.02
        if np.count_nonzero(rows & ~np.r_[False, rows[:-1]]) < 3:
            continue
        keep[table], keep[index] = False, True
        recovered = True
    if recovered:
        for key in ('boxes', 'quad', 'qi'):
            prediction[key] = prediction[key][keep]
        return 0.0
    return threshold


class LayoutPredictor:
    def __init__(self, worker, options, remaining):
        from doc_core.layout import LayoutAnalysisProcess
        from doc_core.support import LayoutResult
        self._result = LayoutResult
        self._post = LayoutAnalysisProcess(labels=list(LABELS), scale_size=[SIZE, SIZE])
        self._options = options
        self._remaining = remaining
        self._worker = worker
        graph = worker.load(ROLE)
        if ({row['name']: (row['type'], row['shape']) for row in graph['inputs']} !=
                {name: ('float32', shape) for name, shape in INPUTS.items()}
                or {row['name']: (row['type'], row['shape']) for row in graph['outputs']} != OUTPUTS):
            raise ValueError(tr('INVALID_MODEL_OUTPUT：PP-DocLayoutV4 ONNX 输入或输出契约不匹配。'))
        self.placement = graph

    def __call__(self, images, *, threshold=None, layout_nms=False, layout_unclip_ratio=None,
                 layout_merge_bboxes_mode=None, layout_shape_mode='auto', filter_overlap_boxes=True, skip_order_labels=None, layout_split_formula=False):
        import numpy as np

        for image in images:
            self._remaining()
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(tr('INVALID_MODEL_OUTPUT：版面输入必须是 BGR uint8 页面。'))
            from umi_resize import resize
            h, w = image.shape[:2]
            datas = [{"ori_img_size": [w, h], "ori_img": image}]
            rgb = resize(image[:, :, ::-1], (SIZE, SIZE))
            image_tensor = np.ascontiguousarray(rgb.transpose(2,0,1)[None], dtype=np.float32)
            image_tensor *= np.float32(1/255)
            image_shape = np.array([[SIZE, SIZE]], dtype=np.float32)
            scale_factor = np.array([[SIZE/h, SIZE/w]], dtype=np.float32)
            tensors = self._worker.run(ROLE, dict(im_shape=image_shape, image=image_tensor, scale_factor=scale_factor),
                                       timeout=self._remaining())
            prediction = unpack_outputs(tensors)
            used_threshold = self._options['threshold'] if threshold is None else threshold
            used_threshold = _recover_code_extent(prediction, image, used_threshold)
            box_result, = self._post([prediction], datas,
                                      threshold=used_threshold,
                                     layout_nms=layout_nms or self._options['layout_nms'],
                                     layout_unclip_ratio=layout_unclip_ratio or self._options['layout_unclip_ratio'],
                                     layout_merge_bboxes_mode=layout_merge_bboxes_mode or self._options['layout_merge_bboxes_mode'],
                                     layout_shape_mode=layout_shape_mode, filter_overlap_boxes=filter_overlap_boxes,
                                     skip_order_labels=skip_order_labels, layout_split_formula=layout_split_formula)
            # V4 exposes the predicted quadrilateral separately from mask-based polygons.
            for box in box_result:
                points = box.get('polygon_points')
                if box.get('quad') is not None and (points is None or len(points) == 0):
                    box['polygon_points'] = box['quad']
            if layout_shape_mode == 'poly' and any(len(box.get('polygon_points', [])) < 4 for box in box_result):
                raise ValueError(tr('INVALID_MODEL_OUTPUT：版面模型没有恢复选中区域的多边形。'))
            # 使用与原预测器相同的结果类型：内部可绘制原图，公开 JSON 只含版面数据。
            yield self._result({'input_path': None, 'page_index': None, 'input_img': image, 'boxes': box_result, 'warp_params': prediction['warp_params']})

    def close(self):
        self._worker.close()


def unpack_outputs(tensors):
    import numpy as np

    if set(tensors) != set(OUTPUTS):
        raise ValueError(tr('INVALID_MODEL_OUTPUT：版面输出张量集合有变化。'))
    raw, counts, queries, relations, precedence, warp = (tensors[name] for name in OUTPUTS)
    if (counts.dtype != np.int32 or counts.shape != (1,) or not 0 <= counts[0] <= 300
            or raw.dtype != np.float32 or raw.shape != (counts[0], 10)
            or queries.dtype != np.int64 or queries.shape != (1, 300)
            or any(x.dtype != np.float32 or x.shape != (1, 300, 300) for x in (relations, precedence))
            or warp.dtype != np.float32 or warp.shape != (1, 5)
            or not all(np.isfinite(x).all() for x in (raw, relations, precedence, warp))):
        raise ValueError(tr('INVALID_MODEL_OUTPUT：V4 版面输出的维度、类型或数值无效。'))
    labels, scores = raw[:, 0], raw[:, 1]
    qi = queries[0, :len(raw)]
    if ((labels < -1).any() or (labels >= len(LABELS)).any() or (labels != np.floor(labels)).any()
            or (scores < 0).any() or (scores > 1).any() or (qi < 0).any() or (qi >= 300).any()):
        raise ValueError(tr('INVALID_MODEL_OUTPUT：V4 类别、置信度或阅读顺序索引无效。'))
    points = raw[:, 2:10].reshape(len(raw), 4, 2)
    boxes = np.column_stack((raw[:, :2], points.min(axis=1), points.max(axis=1)))
    return dict(boxes=boxes, quad=raw[:, 2:10], qi=qi, rel_logits=relations[0],
                roor_logits=precedence[0], warp_params=warp[0].tolist())

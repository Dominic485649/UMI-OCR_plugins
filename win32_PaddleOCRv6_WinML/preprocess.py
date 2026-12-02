import time
import cv2
from umi_resize import resize
import numpy as np
from .native_runtime import WinMLError
from .coordinates import rotate

MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)

def _chw(image):
    data = image.astype(np.float32)
    data *= np.float32(1 / 255)
    data -= MEAN
    data /= STD
    return data.transpose(2, 0, 1)


class Preprocessor:
    def _run(self, model, blob, deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise WinMLError('已用尽任务时间预算。')
        inputs = self._graphs[model]['inputs']
        if len(inputs) != 1:
            raise WinMLError('传统 OCR 的模型输入契约变化。')
        return self._worker.run(model, {inputs[0]['name']: blob}, timeout=left)

    def _one(self, model, blob, deadline):
        values = self._run(model, blob, deadline)
        if len(values) != 1:
            raise WinMLError('传统 OCR 的单输出模型契约变化。')
        return next(iter(values.values()))

    def _orientation(self, image, role, deadline):
        if role == 'doc_orientation':
            height, width = image.shape[:2]
            factor = 256 / min(height, width)
            dims = (max(224, int(width * factor)), max(224, int(height * factor)))
            x,y=(dims[0]-224)//2,(dims[1]-224)//2
            crop = resize(image, (224,224),
                          (x*width/dims[0], y*height/dims[1],
                           224*width/dims[0],224*height/dims[1]))
        else:
            crop = resize(image, (160, 80))
        scores = self._one(role, _chw(crop[:, :, ::-1])[None], deadline)
        labels = self._model_config['angles'][role]
        if scores.shape != (1, len(labels)) or not np.isfinite(scores).all():
            raise WinMLError('方向分类输出维度不匹配。')
        return labels[int(scores[0].argmax())]

    def _preprocess(self, image, deadline):
        angle = self._orientation(image, 'doc_orientation', deadline) if self._options['docOrientation'] else 0
        rotated = rotate(image, angle)
        undo = {'original_size': (image.shape[1], image.shape[0]), 'angle': angle}
        if not self._options['useDocUnwarping']:
            return rotated, undo
        contract = self._model_config['models']['doc_unwarp']
        blob = rotated.astype(np.float32)
        blob *= np.float32(1 / 255)
        results = self._run('doc_unwarp', blob.transpose(2, 0, 1)[None], deadline)
        warped = results[contract['imageOutput']]
        grid = results[contract['gridOutput']]
        if (warped.ndim != 4 or warped.shape[:2] != (1, 3) or min(warped.shape[2:]) < 1
                or grid.shape != (1, *warped.shape[2:], 2)
                or not np.isfinite(warped).all() or not np.isfinite(grid).all()):
            raise WinMLError('矫正图或坐标网格无效。')
        # UVDoc can crop printed headers and footers on flat digital pages.
        if all(np.all(edge == 255) for edge in (rotated[0], rotated[-1], rotated[:,0], rotated[:,-1])):
            h,w = rotated.shape[:2]
            g = grid[0]
            left = round((float(g[:,0,0].max())+1)*w/2)
            right = round((float(g[:,-1,0].min())+1)*w/2)
            top = round((float(g[0,:,1].max())+1)*h/2)
            bottom = round((float(g[-1,:,1].min())+1)*h/2)
            margins = (rotated[:max(0,top)], rotated[max(0,bottom):],
                       rotated[:,:max(0,left)], rotated[:,max(0,right):])
            if any(np.any(edge < 160) for edge in margins):
                return rotated, undo
        undo.update(grid=grid[0], align_corners=contract['alignCorners'])
        warped *= 255
        np.clip(warped, 0, 255, out=warped)
        return warped[0].transpose(1, 2, 0).astype(np.uint8), undo


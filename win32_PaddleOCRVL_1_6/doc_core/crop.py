# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations
import logging


import copy
from typing import List, Tuple

import numpy as np
from numpy.linalg import norm


import cv2
from shapely.geometry import Polygon


class CropByBoxes:
    """Crop Image by Boxes"""

    entities = "CropByBoxes"

    def __init__(self) -> None:
        """Initializes the class."""
        super().__init__()

    def __call__(
        self, img: np.ndarray, boxes: List[dict], layout_shape_mode="auto"
    ) -> List[dict]:
        """
        Process the input image and bounding boxes to produce a list of cropped images
        with their corresponding bounding box coordinates and labels.

        Args:
            img (np.ndarray): The input image as a NumPy array.
            boxes (list[dict]): A list of dictionaries, each containing bounding box
                information including 'cls_id' (class ID), 'coordinate' (bounding box
                coordinates as a list or tuple, left, top, right, bottom),
                and optionally 'label' (label text).
            use_layout_mask (bool, optional): Whether to use layout mask. Defaults to `False`.

        Returns:
            list[dict]: A list of dictionaries, each containing a cropped image ('img'),
                the original bounding box coordinates ('box'), and the label ('label').
        """
        output_list = []
        for box_info in boxes:
            label_id = box_info["cls_id"]
            box = box_info["coordinate"]
            label = box_info.get("label", label_id)
            xmin, ymin, xmax, ymax = [int(i) for i in box]
            img_crop = img[ymin:ymax, xmin:xmax].copy()
            out_info = {"img": img_crop, "box": box, "label": label}
            if layout_shape_mode != "rect" and "polygon_points" in box_info:
                mask = np.zeros(img_crop.shape[:2], dtype=np.int32)
                polygon = np.array(box_info["polygon_points"], dtype=np.int32)
                polygon = polygon.reshape((-1, 1, 2))
                if polygon is not None and len(polygon) > 0:
                    polygon = polygon - np.array([xmin, ymin])
                cv2.fillPoly(mask, [polygon], 1)
                mask = mask.astype(bool)
                img_crop[~mask] = 255
                out_info["img"] = img_crop
                out_info["polygon_points"] = box_info["polygon_points"]

            output_list.append(out_info)
        return output_list

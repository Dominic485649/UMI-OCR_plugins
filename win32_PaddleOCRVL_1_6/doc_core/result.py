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
from .support import BaseResult
from .markdown_converter import MarkdownConverter




import copy
import random

import numpy as np
from PIL import Image, ImageDraw

from .markdown_format_funcs import (
    build_handle_funcs_dict,
    format_centered_by_html,
    format_chart2html_table,
    format_image_plain,
    format_image_scaled_by_html,
    format_table_center,
    format_text_plain,
    simplify_table,
)

SKIP_ORDER_LABELS = [
    "figure_title",
    "vision_footnote",
    "image",
    "chart",
    "table",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "footnote",
    "aside_text",
]
_OCR_ONLY_LABEL = "__doc_postprocess_ocr_only__"

import cv2


class PaddleOCRVLBlock(object):
    """PaddleOCRVL Block Class"""

    def __init__(
        self,
        label,
        bbox,
        content="",
        group_id=None,
        polygon_points=None,
        quad=None,
        global_block_id=None,
        global_group_id=None,
    ) -> None:
        """
        Initialize a PaddleOCRVLBlock object.

        Args:
            label (str): Label assigned to the block.
            bbox (list): Bounding box coordinates of the block.
            content (str, optional): Content of the block. Defaults to an empty string.
        """
        self.label = label
        self.bbox = list(map(int, bbox))
        self.content = content
        self.image = None
        self.polygon_points = polygon_points
        self.quad = quad
        self.group_id = group_id
        self.global_block_id = global_block_id
        self.global_group_id = global_group_id

    def __str__(self) -> str:
        """
        Return a string representation of the block.
        """
        _str = f"\n\n#################\nlabel:\t{self.label}\nbbox:\t{self.bbox}\ncontent:\t{self.content}\n#################"
        return _str

    def __repr__(self) -> str:
        """
        Return a string representation of the block.
        """
        _str = f"\n\n#################\nlabel:\t{self.label}\nbbox:\t{self.bbox}\ncontent:\t{self.content}\n#################"
        return _str


class PaddleOCRVLResult(BaseResult):
    """
    PaddleOCRVLResult class for holding and formatting OCR/VL parsing results.
    """

    def __init__(self, data) -> None:
        """
        Initializes a new instance of the class with the specified data.

        Args:
            data: The input data for the parsing result.
        """
        super().__init__(data)
        markdown_ignore_labels = self["model_settings"].get(
            "markdown_ignore_labels", []
        )
        self.skip_order_labels = [
            label for label in SKIP_ORDER_LABELS.copy() + markdown_ignore_labels
        ]

    def _page_image_width(self) -> int:
        """Return the page image width, unwrapping list if necessary."""
        w = self["width"]
        return w[0] if isinstance(w, list) else w





    def _build_handle_funcs_dict(self, pretty=True):
        """Build label-to-handler mapping for content formatting."""
        use_ocr_for_image_block = self["model_settings"].get(
            "use_ocr_for_image_block", False
        )
        use_seal_recognition = self["model_settings"].get("use_seal_recognition", False)
        original_image_width = self._page_image_width()

        if pretty:
            format_text_func = lambda block: format_centered_by_html(
                format_text_plain(block)
            )
            format_image_func = lambda block: format_centered_by_html(
                format_image_scaled_by_html(
                    block,
                    original_image_width=original_image_width,
                    show_ocr_content=use_ocr_for_image_block,
                ),
                collapse_newlines=not use_ocr_for_image_block,
            )
            format_seal_func = lambda block: format_centered_by_html(
                format_image_scaled_by_html(
                    block,
                    original_image_width=original_image_width,
                    show_ocr_content=use_seal_recognition,
                ),
                collapse_newlines=not use_seal_recognition,
            )
        else:
            format_text_func = lambda block: block.content
            format_image_func = lambda block: format_image_plain(
                block, show_ocr_content=use_ocr_for_image_block
            )
            format_seal_func = lambda block: format_image_plain(
                block, show_ocr_content=use_seal_recognition
            )

        format_chart_func = (
            format_chart2html_table
            if self["model_settings"].get("use_chart_recognition", False)
            else format_image_func
        )

        if not self["model_settings"].get("use_layout_detection", False):
            format_seal_func = format_text_func

        if pretty:
            format_table_func = lambda block: "\n" + format_table_center(block)
        else:
            format_table_func = lambda block: simplify_table("\n" + block.content)

        format_formula_func = lambda block: block.content

        handle_funcs_dict = build_handle_funcs_dict(
            text_func=format_text_func,
            image_func=format_image_func,
            chart_func=format_chart_func,
            table_func=format_table_func,
            formula_func=format_formula_func,
            seal_func=format_seal_func,
        )
        for label in self["model_settings"].get("markdown_ignore_labels", []):
            handle_funcs_dict.pop(label, None)
        return handle_funcs_dict

    def _to_json(self, *args, **kwargs) -> dict[str, str]:
        """
        Converts the object's data to a JSON dictionary.

        Args:
            *args: Positional arguments passed to the JsonMixin._to_json method.
            **kwargs: Keyword arguments passed to the JsonMixin._to_json method.

        Returns:
            dict: A dictionary containing the object's data in JSON format.
        """
        _keep_img = kwargs.pop("keep_img", False)

        data = {}
        data["input_path"] = self["input_path"]
        data["page_index"] = self["page_index"]
        data["page_count"] = self["page_count"]
        data["width"] = self["width"]
        data["height"] = self["height"]
        model_settings = self["model_settings"]
        data["model_settings"] = model_settings
        if self["model_settings"].get("format_block_content", False):
            handle_funcs_dict = self._build_handle_funcs_dict(pretty=True)

        parsing_res_list = self["parsing_res_list"]
        parsing_res_list_json = []
        order_index = 1
        for idx, parsing_res in enumerate(parsing_res_list):
            label = parsing_res.label
            if label not in self.skip_order_labels:
                order = order_index
                order_index += 1
            else:
                order = None
            res_dict = {
                "block_label": parsing_res.label,
                "block_content": parsing_res.content,
                "block_bbox": parsing_res.bbox,
                "block_id": idx,
                "block_order": order,
                "group_id": (
                    parsing_res.group_id if parsing_res.group_id is not None else idx
                ),
            }
            if (
                hasattr(parsing_res, "global_block_id")
                and parsing_res.global_block_id is not None
            ):
                res_dict["global_block_id"] = parsing_res.global_block_id
            if (
                hasattr(parsing_res, "global_group_id")
                and parsing_res.global_group_id is not None
            ):
                res_dict["global_group_id"] = parsing_res.global_group_id
            if parsing_res.polygon_points is not None:
                res_dict["block_polygon_points"] = parsing_res.polygon_points
            if parsing_res.quad is not None:
                res_dict["block_quad"] = parsing_res.quad

            if _keep_img and parsing_res.image is not None:
                res_dict["image"] = parsing_res.image

            if self["model_settings"].get("format_block_content", False):
                if handle_funcs_dict.get(parsing_res.label):
                    res_dict["block_content"] = handle_funcs_dict[parsing_res.label](
                        parsing_res
                    )
                else:
                    res_dict["block_content"] = parsing_res.content

            parsing_res_list_json.append(res_dict)
        data["parsing_res_list"] = parsing_res_list_json
        if self.get("spotting_res"):
            if isinstance(self["spotting_res"], list):
                data["spotting_res"] = [res for res in self["spotting_res"]]
            else:
                data["spotting_res"] = self["spotting_res"]
        if self["model_settings"]["use_doc_preprocessor"]:
            if isinstance(self["doc_preprocessor_res"], BaseResult):
                data["doc_preprocessor_res"] = self["doc_preprocessor_res"].json["res"]
            elif isinstance(self["doc_preprocessor_res"], list):
                doc_preprocessor_res = []
                for res in self["doc_preprocessor_res"]:
                    if isinstance(res, BaseResult):
                        doc_preprocessor_res.append(res.json["res"])
                    else:
                        doc_preprocessor_res.append(res)
                data["doc_preprocessor_res"] = doc_preprocessor_res
            else:
                data["doc_preprocessor_res"] = self["doc_preprocessor_res"]
        if self["model_settings"]["use_layout_detection"]:
            if isinstance(self["layout_det_res"], BaseResult):
                data["layout_det_res"] = self["layout_det_res"].json["res"]
            elif isinstance(self["layout_det_res"], list):
                layout_det_res = []
                for res in self["layout_det_res"]:
                    if isinstance(res, BaseResult):
                        layout_det_res.append(res.json["res"])
                    else:
                        layout_det_res.append(res)
                data["layout_det_res"] = layout_det_res
            else:
                data["layout_det_res"] = self["layout_det_res"]

        return {"res": data}

    def _to_markdown(self, pretty=True, show_formula_number=False) -> dict:
        """
        Save the parsing result to a Markdown file.

        Args:
            pretty (Optional[bool]): whether to pretty markdown by HTML, default by True.
            show_formula_number (bool): whether to show formula numbers.

        Returns:
            dict: Markdown information with text and images.
        """

        handle_funcs_dict = self._build_handle_funcs_dict(pretty=pretty)

        ms = self["model_settings"]
        use_ocr_for_image_block = ms.get("use_ocr_for_image_block", False)
        use_seal_recognition = ms.get("use_seal_recognition", False)
        use_chart_recognition = ms.get("use_chart_recognition", False)
        use_layout_detection = ms.get("use_layout_detection", False)
        dropped_paths = set(getattr(self, "_dropped_markdown_image_paths", ()))
        kept_paths = set()

        blocks = []
        for block in self["parsing_res_list"]:
            if getattr(block, "_drop_image_in_markdown", False):
                if isinstance(block.image, dict) and block.image.get("path"):
                    dropped_paths.add(block.image["path"])
                show_ocr = (
                    (block.label == "image" and use_ocr_for_image_block)
                    or (
                        block.label == "chart"
                        and not use_chart_recognition
                        and use_ocr_for_image_block
                    )
                    or (
                        block.label == "seal"
                        and use_layout_detection
                        and use_seal_recognition
                    )
                )
                if (
                    block.label in handle_funcs_dict
                    and show_ocr
                    and block.content
                    and block.content.strip()
                ):
                    text_block = copy.copy(block)
                    text_block.image = None
                    text_block.label = _OCR_ONLY_LABEL
                    handle_funcs_dict[_OCR_ONLY_LABEL] = format_text_plain
                    blocks.append(text_block)
                continue
            if isinstance(getattr(block, "image", None), dict) and block.image.get(
                "path"
            ):
                kept_paths.add(block.image["path"])
            blocks.append(block)

        result = MarkdownConverter.convert(
            blocks,
            handle_funcs_dict=handle_funcs_dict,
            show_formula_number=show_formula_number,
            imgs_in_doc=self["imgs_in_doc"],
        )
        if (
            markdown_postprocess := getattr(self, "_markdown_postprocess", None)
        ) is not None:
            result["markdown_texts"] = markdown_postprocess(result["markdown_texts"])
        for path in dropped_paths - kept_paths:
            if path not in result["markdown_texts"]:
                result["markdown_images"].pop(path, None)
        result["page_index"] = self["page_index"]
        result["input_path"] = self["input_path"]
        return result

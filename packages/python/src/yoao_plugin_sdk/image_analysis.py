"""Author-facing helpers for yoao-image-analysis/v1 read-only 2D heatmap responses."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
import json
import struct
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator
from yoao.contracts.plugin.ui import (
    HeatmapCoordinateTransformV1,
    HeatmapEncoding,
    PLUGIN_UI_HEATMAP_COLORMAPS,
    PLUGIN_UI_HEATMAP_MAX_HEIGHT,
    PLUGIN_UI_HEATMAP_MAX_PAYLOAD_BYTES,
    PLUGIN_UI_HEATMAP_MAX_PIXELS,
    PLUGIN_UI_HEATMAP_MAX_WIDTH,
    PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTION_GROUPS,
    PLUGIN_UI_IMAGE_ANALYSIS_MAX_VALUE_ABS,
    PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL,
    PluginImageAnalysisResultV1,
    PluginUiImageAnalysisProtocol,
    validate_analysis_model_id,
    validate_plugin_image_analysis_result,
    validate_plugin_ui_identifier,
)


class _AnalysisImage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    url: str = Field(min_length=1)
    width: int = Field(ge=1, le=65_536)
    height: int = Field(ge=1, le=65_536)
    version: str = Field(min_length=1, max_length=128)


class _AnalysisRequest(BaseModel):
    """Snapshot the host binding before giving the mutable envelope to author code."""

    model_config = ConfigDict(extra="forbid", strict=True)

    protocol: PluginUiImageAnalysisProtocol
    panel_id: str
    method: str
    context: Literal["annotate:image", "review:image"]
    task_id: str
    image: _AnalysisImage
    model_id: str
    target: dict[str, str] = Field(max_length=PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTION_GROUPS)
    params: dict[str, Any]

    @field_validator("task_id")
    @classmethod
    def _task(cls, value: str) -> str:
        if str(UUID(value)) != value:
            raise ValueError("task_id must be a canonical UUID")
        return value

    @field_validator("model_id")
    @classmethod
    def _model(cls, value: str) -> str:
        return validate_analysis_model_id(value)

    @field_validator("panel_id")
    @classmethod
    def _panel(cls, value: str) -> str:
        return validate_plugin_ui_identifier(value, label="panel_id")

    def encode_result(self, result: Any) -> bytes:
        if not isinstance(result, dict):
            raise ValueError("expected an image analysis result object")
        validated = validate_plugin_image_analysis_result(
            result,
            expected_task_id=self.task_id,
            expected_image_version=self.image.version,
            expected_width=self.image.width,
            expected_height=self.image.height,
            expected_model_id=self.model_id,
            expected_target=self.target,
        )
        return _encode_result(validated.model_dump(mode="json", exclude_none=True))


def _encode_result(result: dict[str, Any]) -> bytes:
    body = json.dumps(
        result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    if len(body) > PLUGIN_UI_HEATMAP_MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"image analysis response exceeds {PLUGIN_UI_HEATMAP_MAX_PAYLOAD_BYTES} bytes; "
            "use float32_le_b64 or a smaller heatmap"
        )
    return body


def heatmap_transform(
    *,
    source_width: int,
    source_height: int,
    input_width: int,
    input_height: int,
    scale_x: float,
    scale_y: float,
    crop: Mapping[str, float | int] | None = None,
    pad: Mapping[str, float | int] | None = None,
) -> dict[str, Any]:
    """Build a coordinate transform dict mapping model input space back to original image pixels."""
    return HeatmapCoordinateTransformV1(
        source_width=source_width,
        source_height=source_height,
        input_width=input_width,
        input_height=input_height,
        scale_x=scale_x,
        scale_y=scale_y,
        crop=dict(crop) if crop is not None else None,
        pad=dict(pad) if pad is not None else None,
    ).model_dump(mode="json", exclude_none=True)


def heatmap_2d_result(
    *,
    task_id: str,
    image_version: str,
    model_id: str,
    target: Mapping[str, str],
    width: int,
    height: int,
    values: Sequence[float],
    transform: Mapping[str, Any],
    value_range: tuple[float, float] = (0.0, 1.0),
    encoding: HeatmapEncoding = "float_list",
    summary: str | None = None,
) -> dict[str, Any]:
    """Build a bounded response. Use float32_le_b64 for dense floating-point grids."""
    if (
        type(width) is not int
        or not 1 <= width <= PLUGIN_UI_HEATMAP_MAX_WIDTH
        or type(height) is not int
        or not 1 <= height <= PLUGIN_UI_HEATMAP_MAX_HEIGHT
    ):
        raise ValueError("heatmap dimensions out of bounds")
    expected = width * height
    if expected > PLUGIN_UI_HEATMAP_MAX_PIXELS or len(values) != expected:
        raise ValueError("values length must equal the bounded width * height")
    heatmap: dict[str, Any] = {
        "width": width,
        "height": height,
        "encoding": encoding,
        "value_range": value_range,
        "transform": transform,
    }
    if encoding == "float32_le_b64":
        # Check before float32 conversion can coerce booleans or round invalid values.
        # The platform contract below also checks the resulting float32 pixels.
        if (
            not isinstance(value_range, (list, tuple))
            or len(value_range) != 2
            or any(type(bound) not in (float, int) for bound in value_range)
        ):
            raise ValueError("value_range must be a pair of numbers")
        lo, hi = value_range
        limit = PLUGIN_UI_IMAGE_ANALYSIS_MAX_VALUE_ABS
        if not -limit <= lo <= hi <= limit:
            raise ValueError("invalid value_range")
        for idx, value in enumerate(values):
            if type(value) not in (float, int) or not lo <= value <= hi:
                raise ValueError(f"values[{idx}] out of range or non-finite")
        raw = struct.pack(f"<{expected}f", *values)
        heatmap["values_b64"] = base64.b64encode(raw).decode("ascii")
    else:
        heatmap["values"] = values if isinstance(values, list) else list(values)
    result = PluginImageAnalysisResultV1(
        task_id=task_id,
        image_version=image_version,
        model_id=model_id,
        target=dict(target),
        heatmap=heatmap,
        summary=summary,
    ).model_dump(mode="json", exclude_none=True)
    _encode_result(result)
    return result


__all__ = [
    "HeatmapEncoding",
    "PLUGIN_UI_HEATMAP_COLORMAPS",
    "PLUGIN_UI_HEATMAP_MAX_HEIGHT",
    "PLUGIN_UI_HEATMAP_MAX_PAYLOAD_BYTES",
    "PLUGIN_UI_HEATMAP_MAX_PIXELS",
    "PLUGIN_UI_HEATMAP_MAX_WIDTH",
    "PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL",
    "heatmap_2d_result",
    "heatmap_transform",
]

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
)

from yoao_plugin_sdk._validators import _has_control_chars, _validate_printable_text
from yoao_plugin_sdk.manifest import validate_safe_icon_path

MAX_INFERENCE_UI_MODES = 16
MAX_UI_MODE_DEFAULT_PARAMS = 64
UI_MODE_ID_PATTERN = r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$"
UI_MODE_HOTKEY_PATTERN = (
    r"^(?:(?:Mod|Ctrl|Alt|Shift|Meta)\+){0,3}(?:[A-Za-z0-9]|F(?:[1-9]|1[0-2]))$"
)
UI_MODE_PROMPT_FAMILIES: tuple[str, ...] = (
    "point",
    "interactive_box",
    "scribble",
    "exemplar",
)
UI_MODE_OUTPUT_GEOMETRIES: tuple[str, ...] = ("polygon", "mask")
WORKBENCH_TOOL_ICON_IDS: tuple[str, ...] = (
    "box",
    "rotated-box",
    "polygon",
    "polyline",
    "keypoint",
    "mask",
    "smart-point",
    "smart-box",
    "smart-scribble",
    "exemplar",
    "magic-box",
    "text-prompt",
    "track",
    "polygon-track",
    "polyline-track",
    "mask-track",
    "3d-box",
    "3d-box-track",
    "3d-point-mask",
    "3d-measure",
)

WorkbenchToolIconId = Literal[
    "box",
    "rotated-box",
    "polygon",
    "polyline",
    "keypoint",
    "mask",
    "smart-point",
    "smart-box",
    "smart-scribble",
    "exemplar",
    "magic-box",
    "text-prompt",
    "track",
    "polygon-track",
    "polyline-track",
    "mask-track",
    "3d-box",
    "3d-box-track",
    "3d-point-mask",
    "3d-measure",
]
UiModePromptFamily = Literal["point", "interactive_box", "scribble", "exemplar"]
UiModeOutputGeometry = Literal["polygon", "mask"]

_UI_MODE_ID_RE = re.compile(UI_MODE_ID_PATTERN)
_UI_MODE_HOTKEY_RE = re.compile(UI_MODE_HOTKEY_PATTERN)
_STRICT_CONFIG = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _validate_canonical_printable_text(
    value: str, *, max_length: int, label: str
) -> str:
    cleaned = _validate_printable_text(value, max_length=max_length, label=label)
    if cleaned != value:
        raise ValueError(f"{label} must not contain leading or trailing whitespace")
    return value


def _normalize_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: _normalize_mapping(item) if isinstance(item, Mapping) else item
        for key, item in value.items()
    }


class HostToolIconV1(BaseModel):
    model_config = _STRICT_CONFIG

    kind: Literal["host"]
    id: WorkbenchToolIconId


class PluginSvgIconV1(BaseModel):
    model_config = _STRICT_CONFIG

    kind: Literal["plugin_svg"]
    path: StrictStr = Field(min_length=1, max_length=128)

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        cleaned = validate_safe_icon_path(value, label="icon.path")
        if not cleaned.lower().endswith(".svg"):
            raise ValueError("icon.path must end with .svg")
        return cleaned


InferenceUiModeIconV1 = Annotated[
    HostToolIconV1 | PluginSvgIconV1,
    Field(discriminator="kind"),
]


class InferenceUiModeV1(BaseModel):
    model_config = _STRICT_CONFIG

    id: StrictStr = Field(min_length=1, max_length=64, pattern=UI_MODE_ID_PATTERN)
    label: StrictStr = Field(min_length=1, max_length=40)
    description: StrictStr | None = Field(default=None, min_length=1, max_length=160)
    prompt_family: UiModePromptFamily
    model_id: StrictStr = Field(min_length=1, max_length=128)
    default_params: dict[
        StrictStr, StrictBool | StrictInt | StrictFloat | StrictStr
    ] = Field(default_factory=dict)
    default_output_geometry: UiModeOutputGeometry
    icon: InferenceUiModeIconV1
    suggested_hotkey: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        pattern=UI_MODE_HOTKEY_PATTERN,
    )

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if (
            value != value.strip()
            or _has_control_chars(value)
            or not _UI_MODE_ID_RE.fullmatch(value)
        ):
            raise ValueError(f"id must match {UI_MODE_ID_PATTERN}")
        return value

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        return _validate_canonical_printable_text(value, max_length=40, label="label")

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_printable_text(
            value, max_length=160, label="description"
        )

    @field_validator("model_id")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        return _validate_canonical_printable_text(
            value, max_length=128, label="model_id"
        )

    @field_validator("default_params")
    @classmethod
    def _validate_default_params(
        cls, value: dict[str, bool | int | float | str]
    ) -> dict[str, bool | int | float | str]:
        if len(value) > MAX_UI_MODE_DEFAULT_PARAMS:
            raise ValueError(
                f"default_params must contain at most {MAX_UI_MODE_DEFAULT_PARAMS} entries"
            )
        for key, item in value.items():
            if not key or key != key.strip() or _has_control_chars(key):
                raise ValueError(
                    "default_params keys must be non-empty strings without control characters"
                )
            if isinstance(item, float) and not math.isfinite(item):
                raise ValueError(f"default_params[{key!r}] must be a finite number")
        return value

    @field_validator("suggested_hotkey")
    @classmethod
    def _validate_suggested_hotkey(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if (
            value != value.strip()
            or _has_control_chars(value)
            or not _UI_MODE_HOTKEY_RE.fullmatch(value)
        ):
            raise ValueError(f"suggested_hotkey must match {UI_MODE_HOTKEY_PATTERN}")
        return value


def validate_ui_modes_list(
    modes: Sequence[InferenceUiModeV1 | Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(modes, (str, bytes, bytearray, Mapping)) or not isinstance(
        modes, Sequence
    ):
        raise ValueError("ui_modes must be a sequence of mode definitions")
    if len(modes) > MAX_INFERENCE_UI_MODES:
        raise ValueError(
            f"ui_modes must contain at most {MAX_INFERENCE_UI_MODES} entries, got {len(modes)}"
        )

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in modes:
        if isinstance(item, InferenceUiModeV1):
            mode = InferenceUiModeV1.model_validate(item.model_dump())
        elif isinstance(item, Mapping):
            mode = InferenceUiModeV1.model_validate(_normalize_mapping(item))
        else:
            mode = InferenceUiModeV1.model_validate(item)
        if mode.id in seen_ids:
            raise ValueError(f"duplicate ui_mode id: {mode.id!r}")
        seen_ids.add(mode.id)
        validated.append(mode.model_dump(mode="json"))
    return validated


__all__ = [
    "MAX_INFERENCE_UI_MODES",
    "MAX_UI_MODE_DEFAULT_PARAMS",
    "UI_MODE_HOTKEY_PATTERN",
    "UI_MODE_ID_PATTERN",
    "UI_MODE_OUTPUT_GEOMETRIES",
    "UI_MODE_PROMPT_FAMILIES",
    "WORKBENCH_TOOL_ICON_IDS",
    "HostToolIconV1",
    "InferenceUiModeIconV1",
    "InferenceUiModeV1",
    "PluginSvgIconV1",
    "UiModeOutputGeometry",
    "UiModePromptFamily",
    "WorkbenchToolIconId",
    "validate_ui_modes_list",
]

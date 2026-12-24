from __future__ import annotations

from types import MappingProxyType
from typing import Any, get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from yoao_plugin_sdk import inference
from yoao_plugin_sdk.inference import runtime as inference_runtime
from yoao_plugin_sdk.inference.ui_modes import (
    MAX_INFERENCE_UI_MODES,
    MAX_UI_MODE_DEFAULT_PARAMS,
    UI_MODE_HOTKEY_PATTERN,
    UI_MODE_ID_PATTERN,
    UI_MODE_OUTPUT_GEOMETRIES,
    UI_MODE_PROMPT_FAMILIES,
    WORKBENCH_TOOL_ICON_IDS,
    HostToolIconV1,
    InferenceUiModeIconV1,
    InferenceUiModeV1,
    PluginSvgIconV1,
    UiModeOutputGeometry,
    UiModePromptFamily,
    WorkbenchToolIconId,
    validate_ui_modes_list,
)

SAM3_BOX_POLYGON_PRESET: dict[str, Any] = {
    "id": "sam3-box-polygon",
    "label": "框选分割",
    "description": "拖框生成多边形候选",
    "prompt_family": "interactive_box",
    "model_id": "sam3-interactive-seg",
    "default_params": {"simplify_tolerance": 1.5},
    "default_output_geometry": "polygon",
    "icon": {"kind": "host", "id": "smart-box"},
    "suggested_hotkey": None,
}


def _mode_payload(**overrides: Any) -> dict[str, Any]:
    return {**SAM3_BOX_POLYGON_PRESET, **overrides}


def test_reexports_and_literal_constants() -> None:
    expected_exports = (
        "MAX_INFERENCE_UI_MODES",
        "MAX_UI_MODE_DEFAULT_PARAMS",
        "UI_MODE_ID_PATTERN",
        "UI_MODE_HOTKEY_PATTERN",
        "UI_MODE_PROMPT_FAMILIES",
        "UI_MODE_OUTPUT_GEOMETRIES",
        "WORKBENCH_TOOL_ICON_IDS",
        "WorkbenchToolIconId",
        "UiModePromptFamily",
        "UiModeOutputGeometry",
        "HostToolIconV1",
        "PluginSvgIconV1",
        "InferenceUiModeIconV1",
        "InferenceUiModeV1",
        "validate_ui_modes_list",
    )
    for name in expected_exports:
        assert hasattr(inference, name)
        assert hasattr(inference_runtime, name)
        assert name in inference.__all__
        assert name in inference_runtime.__all__

    assert MAX_INFERENCE_UI_MODES == 16
    assert MAX_UI_MODE_DEFAULT_PARAMS == 64
    assert len(WORKBENCH_TOOL_ICON_IDS) == 20
    assert get_args(WorkbenchToolIconId) == WORKBENCH_TOOL_ICON_IDS
    assert get_args(UiModePromptFamily) == UI_MODE_PROMPT_FAMILIES
    assert get_args(UiModeOutputGeometry) == UI_MODE_OUTPUT_GEOMETRIES
    assert UI_MODE_ID_PATTERN == r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$"
    assert (
        UI_MODE_HOTKEY_PATTERN
        == r"^(?:(?:Mod|Ctrl|Alt|Shift|Meta)\+){0,3}(?:[A-Za-z0-9]|F(?:[1-9]|1[0-2]))$"
    )


def test_sam3_box_polygon_round_trip_and_plugin_svg_mode() -> None:
    parsed = InferenceUiModeV1.model_validate(SAM3_BOX_POLYGON_PRESET)
    assert isinstance(parsed.icon, HostToolIconV1)
    assert parsed.model_dump(mode="json") == SAM3_BOX_POLYGON_PRESET
    assert validate_ui_modes_list([SAM3_BOX_POLYGON_PRESET]) == [SAM3_BOX_POLYGON_PRESET]
    assert validate_ui_modes_list([parsed]) == [SAM3_BOX_POLYGON_PRESET]

    svg_payload = _mode_payload(
        id="custom.scribble_mask-v1",
        label="笔迹精修",
        description="基于已有掩码精修轮廓",
        prompt_family="scribble",
        default_params={
            "enabled": True,
            "steps": 4,
            "simplify_tolerance": 0.5,
            "preset": "fine",
        },
        default_output_geometry="mask",
        icon={"kind": "plugin_svg", "path": "assets/icons/scribble-refine.svg"},
        suggested_hotkey="Mod+Shift+S",
    )
    parsed_svg = InferenceUiModeV1.model_validate(svg_payload)
    assert isinstance(parsed_svg.icon, PluginSvgIconV1)
    assert parsed_svg.default_params["enabled"] is True
    assert type(parsed_svg.default_params["enabled"]) is bool
    assert validate_ui_modes_list([MappingProxyType(svg_payload)]) == [svg_payload]

    icon_adapter = TypeAdapter(InferenceUiModeIconV1)
    assert isinstance(
        icon_adapter.validate_python({"kind": "host", "id": "smart-box"}),
        HostToolIconV1,
    )
    assert isinstance(
        icon_adapter.validate_python({"kind": "plugin_svg", "path": "assets/icon.svg"}),
        PluginSvgIconV1,
    )
    with pytest.raises(ValidationError):
        icon_adapter.validate_python({"kind": "external", "url": "https://example.com/a.svg"})


def test_optional_fields_default_cleanly() -> None:
    minimal = {
        "id": "point-mask",
        "label": "点选掩码",
        "prompt_family": "point",
        "model_id": "sam3-interactive-seg",
        "default_output_geometry": "mask",
        "icon": {"kind": "host", "id": "smart-point"},
    }
    parsed = InferenceUiModeV1.model_validate(minimal)
    assert parsed.description is None
    assert parsed.default_params == {}
    assert parsed.suggested_hotkey is None


def test_validate_ui_modes_list_enforces_limit_and_uniqueness() -> None:
    max_modes = [_mode_payload(id=f"mode-{idx}") for idx in range(MAX_INFERENCE_UI_MODES)]
    serialized = validate_ui_modes_list(max_modes)
    assert len(serialized) == MAX_INFERENCE_UI_MODES

    overflow = [_mode_payload(id=f"mode-{idx}") for idx in range(MAX_INFERENCE_UI_MODES + 1)]
    with pytest.raises(ValueError, match="at most 16"):
        validate_ui_modes_list(overflow)

    duplicates = [_mode_payload(id="dup-mode"), _mode_payload(id="dup-mode")]
    with pytest.raises(ValueError, match="duplicate"):
        validate_ui_modes_list(duplicates)

    with pytest.raises(ValueError, match="sequence"):
        validate_ui_modes_list("not-a-list")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="sequence"):
        validate_ui_modes_list(SAM3_BOX_POLYGON_PRESET)  # type: ignore[arg-type]


def test_extra_fields_rejected_on_mode_and_icons() -> None:
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(_mode_payload(unexpected=True))
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(
            _mode_payload(icon={"kind": "host", "id": "smart-box", "extra": 1})
        )
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(
            _mode_payload(
                icon={
                    "kind": "plugin_svg",
                    "path": "icons/mode.svg",
                    "icon_url": "https://example.com/mode.svg",
                }
            )
        )
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(
            _mode_payload(
                icon={
                    "kind": "plugin_svg",
                    "path": "icons/mode.svg",
                    "url": "https://example.com/mode.svg",
                }
            )
        )
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(
            _mode_payload(icon={"kind": "plugin_svg", "url": "https://example.com/mode.svg"})
        )


def test_unknown_host_icon_rejected() -> None:
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(
            _mode_payload(icon={"kind": "host", "id": "nonexistent-tool"})
        )


@pytest.mark.parametrize(
    "bad_path",
    [
        "https://example.com/icon.svg",
        "http://example.com/icon.svg",
        "data:image/svg+xml;base64,AAA",
        "/abs/icon.svg",
        "~/icon.svg",
        "../icon.svg",
        "assets/../icon.svg",
        "./icon.svg",
        "assets\\icon.svg",
        "assets/icon.png",
        "assets/icon.webp",
        "assets/icon.jpg",
        ".svg",
        "assets/.svg",
        "assets/icon.svg?v=1",
        "assets/icon.svg#hash",
        " assets/icon.svg",
        "assets/icon.svg ",
        "assets/icon\x00.svg",
    ],
)
def test_plugin_svg_rejects_unsafe_or_non_svg_paths(bad_path: str) -> None:
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(
            _mode_payload(icon={"kind": "plugin_svg", "path": bad_path})
        )


@pytest.mark.parametrize("bad_family", ["text", "mask", "correction_frame", "batch"])
def test_non_interactive_prompt_family_rejected(bad_family: str) -> None:
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(_mode_payload(prompt_family=bad_family))


@pytest.mark.parametrize("bad_geometry", ["bbox", "rotated-box", "polyline", "keypoint"])
def test_invalid_output_geometry_rejected(bad_geometry: str) -> None:
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(
            _mode_payload(default_output_geometry=bad_geometry)
        )


@pytest.mark.parametrize("valid_hotkey", ["B", "1", "F1", "F12", "Mod+Shift+B", "Ctrl+Alt+Shift+F9"])
def test_valid_hotkeys_accepted(valid_hotkey: str) -> None:
    mode = InferenceUiModeV1.model_validate(_mode_payload(suggested_hotkey=valid_hotkey))
    assert mode.suggested_hotkey == valid_hotkey


@pytest.mark.parametrize(
    "bad_hotkey",
    [
        "",
        " ",
        "Mod+A ",
        "Mod+A\n",
        "Mod+Ctrl+Alt+Shift+A",
        "F0",
        "F13",
        "Ctrl+Space",
        "Alt+",
    ],
)
def test_invalid_hotkeys_rejected(bad_hotkey: str) -> None:
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(_mode_payload(suggested_hotkey=bad_hotkey))


def test_text_and_default_params_boundaries() -> None:
    max_params = {f"p{idx}": idx for idx in range(MAX_UI_MODE_DEFAULT_PARAMS)}
    parsed = InferenceUiModeV1.model_validate(_mode_payload(default_params=max_params))
    assert len(parsed.default_params) == MAX_UI_MODE_DEFAULT_PARAMS

    too_many = {f"p{idx}": idx for idx in range(MAX_UI_MODE_DEFAULT_PARAMS + 1)}
    with pytest.raises(ValidationError):
        InferenceUiModeV1.model_validate(_mode_payload(default_params=too_many))

    for bad_params in (
        {"": 1},
        {"   ": 1},
        {" bad": 1},
        {"a\nb": 1},
        {"x": float("nan")},
        {"x": float("inf")},
        {"x": float("-inf")},
        {"x": None},
        {"x": [1, 2]},
        {"x": {"nested": 1}},
    ):
        with pytest.raises(ValidationError):
            InferenceUiModeV1.model_validate(_mode_payload(default_params=bad_params))

    for field_name, bad_value in (
        ("id", "Sam3-Box"),
        ("id", "-sam3"),
        ("id", "sam3-"),
        ("id", "sam3\n"),
        ("id", "a" * 65),
        ("label", ""),
        ("label", "   "),
        ("label", " 框选分割"),
        ("label", "框选\n分割"),
        ("label", "a" * 41),
        ("description", ""),
        ("description", " 拖框"),
        ("description", "拖框\t生成"),
        ("description", "a" * 161),
        ("model_id", ""),
        ("model_id", " sam3-interactive-seg"),
        ("model_id", "sam3\x00"),
        ("model_id", "a" * 129),
    ):
        with pytest.raises(ValidationError):
            InferenceUiModeV1.model_validate(_mode_payload(**{field_name: bad_value}))

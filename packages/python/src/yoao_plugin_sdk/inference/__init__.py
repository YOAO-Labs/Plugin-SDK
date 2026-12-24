from __future__ import annotations

from typing import Any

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
from yoao_plugin_sdk.manifest import (
    INFERENCE_CAPABILITIES,
    INFERENCE_EXECUTION_MODES,
    INFERENCE_PROTOCOL_VERSION,
    INFERENCE_TASK_VALUES,
    INFERENCE_WIRE_PROTOCOL_VERSION,
    InferenceComputeV1,
    InferenceExtensionV1,
    InferenceManagedModelCompatibilityV1,
    InferenceModelCapabilityV1,
    InferencePoolTopologyV1,
)

SUPPORTED_CAPABILITIES = INFERENCE_CAPABILITIES

_AUTHORING_EXPORTS = frozenset(
    {
        "CpuStandaloneMode",
        "DeploymentMode",
        "Detection",
        "DetectionConfig",
        "DetectionModel",
        "DetectionProvider",
        "GpuLocalDevMode",
        "GpuManagedMode",
        "create_detection_app",
        "load_manifest",
    }
)


def __getattr__(name: str) -> Any:
    if name in _AUTHORING_EXPORTS:
        try:
            from . import authoring
        except ImportError as exc:
            raise ImportError(
                f"yoao_plugin_sdk.inference.{name} requires the inference extra: "
                "pip install 'yoao-plugin-sdk[inference]'"
            ) from exc
        return getattr(authoring, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "INFERENCE_CAPABILITIES",
    "INFERENCE_EXECUTION_MODES",
    "INFERENCE_PROTOCOL_VERSION",
    "INFERENCE_TASK_VALUES",
    "INFERENCE_WIRE_PROTOCOL_VERSION",
    "MAX_INFERENCE_UI_MODES",
    "MAX_UI_MODE_DEFAULT_PARAMS",
    "SUPPORTED_CAPABILITIES",
    "UI_MODE_HOTKEY_PATTERN",
    "UI_MODE_ID_PATTERN",
    "UI_MODE_OUTPUT_GEOMETRIES",
    "UI_MODE_PROMPT_FAMILIES",
    "WORKBENCH_TOOL_ICON_IDS",
    "HostToolIconV1",
    "InferenceComputeV1",
    "InferenceExtensionV1",
    "InferenceManagedModelCompatibilityV1",
    "InferenceModelCapabilityV1",
    "InferencePoolTopologyV1",
    "InferenceUiModeIconV1",
    "InferenceUiModeV1",
    "PluginSvgIconV1",
    "UiModeOutputGeometry",
    "UiModePromptFamily",
    "WorkbenchToolIconId",
    "CpuStandaloneMode",
    "DeploymentMode",
    "Detection",
    "DetectionConfig",
    "DetectionModel",
    "DetectionProvider",
    "GpuLocalDevMode",
    "GpuManagedMode",
    "create_detection_app",
    "load_manifest",
    "validate_ui_modes_list",
]

"""Cross-repository schema & round-trip parity tests between Plugin-SDK and yoao-sdk."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from yoao.contracts.inference import plugin as platform_plugin
from yoao_plugin_sdk import manifest as sdk_manifest
from yoao_plugin_sdk.inference import runtime
from yoao_plugin_sdk.inference.authoring.manifest import load_manifest
from yoao.contracts.task import Task

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64


def _deref_schema(schema: Any, defs: dict[str, Any] | None = None) -> Any:
    if defs is None:
        defs = schema.get("$defs", {}) if isinstance(schema, dict) else {}
    if isinstance(schema, dict):
        if "$ref" in schema:
            name = schema["$ref"].split("/")[-1]
            return _deref_schema(defs[name], defs)
        return {
            key: _deref_schema(value, defs)
            for key, value in schema.items()
            if key not in {"title", "description", "$defs"}
        }
    if isinstance(schema, list):
        return [_deref_schema(item, defs) for item in schema]
    return schema


def test_inference_manifest_constants_and_json_schemas_match_platform_contract() -> None:
    assert sdk_manifest.EXTENSION_MANIFEST_SCHEMA == platform_plugin.EXTENSION_MANIFEST_SCHEMA
    assert sdk_manifest.INFERENCE_PROTOCOL_VERSION == platform_plugin.INFERENCE_PROTOCOL_VERSION
    assert (
        sdk_manifest.INFERENCE_WIRE_PROTOCOL_VERSION
        == platform_plugin.INFERENCE_WIRE_PROTOCOL_VERSION
    )
    assert set(platform_plugin.INFERENCE_EXECUTION_MODES).issubset(
        set(sdk_manifest.INFERENCE_EXECUTION_MODES)
    )
    assert set(sdk_manifest.INFERENCE_EXECUTION_MODES) - set(
        platform_plugin.INFERENCE_EXECUTION_MODES
    ) <= {"uv_venv"}
    assert sdk_manifest.INFERENCE_CAPABILITIES == platform_plugin.INFERENCE_CAPABILITIES
    assert sdk_manifest.INFERENCE_TASK_VALUES == platform_plugin.INFERENCE_TASK_VALUES
    assert sdk_manifest.INFERENCE_TASK_VALUES == get_args(Task)
    assert "train" not in sdk_manifest.INFERENCE_CAPABILITIES

    pairs = (
        (sdk_manifest.ExtensionResourceV1, platform_plugin.ExtensionResourceV1),
        (sdk_manifest.InferenceComputeV1, platform_plugin.InferenceComputeV1),
        (sdk_manifest.InferenceModelCapabilityV1, platform_plugin.PluginModelCapability),
        (sdk_manifest.InferencePoolTopologyV1, platform_plugin.PluginPoolTopology),
        (
            sdk_manifest.InferenceManagedModelCompatibilityV1,
            platform_plugin.ManagedModelCompatibility,
        ),
        (sdk_manifest.InferenceExtensionV1, platform_plugin.InferenceExtensionV1),
    )
    _UV_FORWARD_OPTIONAL_FIELDS = {
        "python_version",
        "lockfile",
        "lockfile_sha256",
        "target_artifacts",
        "weights",
    }
    _PLATFORM_UV_OPTIONAL_FIELDS = {"weight_plan"}
    for sdk_model, platform_model in pairs:
        sdk_schema = _deref_schema(sdk_model.model_json_schema())
        platform_schema = _deref_schema(platform_model.model_json_schema())
        if sdk_model is sdk_manifest.InferenceExtensionV1:
            extra_props = set(sdk_schema["properties"]) - set(platform_schema["properties"])
            assert extra_props <= _UV_FORWARD_OPTIONAL_FIELDS
            assert not (extra_props & set(sdk_schema.get("required", ())))
            platform_extra = set(platform_schema["properties"]) - set(sdk_schema["properties"])
            assert platform_extra <= _PLATFORM_UV_OPTIONAL_FIELDS
            assert not (platform_extra & set(platform_schema.get("required", ())))
            strip_uv = "uv_venv" not in platform_plugin.INFERENCE_EXECUTION_MODES
            shared_keys = set(sdk_schema["properties"]) & set(platform_schema["properties"])
            sdk_schema = {
                **sdk_schema,
                "properties": {
                    key: (
                        {
                            **prop,
                            "enum": [v for v in prop["enum"] if v != "uv_venv"],
                        }
                        if strip_uv
                        and key == "execution_mode"
                        and isinstance(prop, dict)
                        and "enum" in prop
                        else prop
                    )
                    for key, prop in sdk_schema["properties"].items()
                    if key in shared_keys
                },
            }
            platform_schema = {
                **platform_schema,
                "properties": {
                    key: prop
                    for key, prop in platform_schema["properties"].items()
                    if key in shared_keys
                },
            }
        assert sdk_schema == platform_schema, (
            f"JSON Schema drift between {sdk_model.__name__} and {platform_model.__name__}"
        )

    sdk_envelope = sdk_manifest.ExtensionManifestV1.model_json_schema()
    platform_envelope = platform_plugin.InferenceExtensionManifestV1.model_json_schema()
    assert set(sdk_envelope["required"]) == {
        "manifest_schema",
        "extension_point",
        "plugin_id",
        "version",
        "publisher",
        "license",
        "protocol_version",
        "capabilities",
    }
    assert set(platform_envelope["required"]) == {
        "manifest_schema",
        "extension_point",
        "plugin_id",
        "version",
        "publisher",
        "license",
        "protocol_version",
        "capabilities",
        "extension",
    }


@pytest.fixture
def layered_direct():
    return {
        "manifest_schema": sdk_manifest.EXTENSION_MANIFEST_SCHEMA,
        "extension_point": "inference",
        "plugin_id": "demo.ocr",
        "version": "1.0.0",
        "display_name": "Demo OCR",
        "publisher": "Team",
        "license": "MIT",
        "protocol_version": sdk_manifest.INFERENCE_PROTOCOL_VERSION,
        "capabilities": ["inference", "ocr", "managed_models"],
        "extension": {
            "execution_mode": "direct",
            "models": [
                {
                    "id": "ocr",
                    "task": "ocr",
                    "is_interactive": False,
                    "supported_prompts": ["none"],
                    "supported_inputs": ["full_image"],
                    "supported_geometric_outputs": ["polygon"],
                }
            ],
            "pools": {"ocr": {"cap": 1}},
            "compute": {"device": "cpu", "gpu_memory_mb": 0},
            "managed_model_compatibility": [
                {"framework": "custom", "format": None, "runtime_device": "cpu"}
            ],
        },
    }


def test_manifest_identity_uses_only_the_running_distribution(tmp_path, monkeypatch, layered_direct):
    site = tmp_path / "site-packages"
    info = site / "demo_ocr-2.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Name: demo-ocr\nVersion: 2.0\n")
    (info / "WHEEL").write_text("Wheel-Version: 1.0\n")
    packaged = tmp_path / "share" / "demo-ocr" / "manifest.json"
    packaged.parent.mkdir(parents=True)
    packaged.write_text(json.dumps(layered_direct))
    record = info / "RECORD"
    record.write_text("../share/demo-ocr/manifest.json,,\n")
    monkeypatch.syspath_prepend(str(site))

    assert runtime.plugin_manifest_identity("demo-ocr", source_root=site) == {
        "plugin_id": "demo.ocr", "version": "1.0.0",
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "pyproject.toml").write_text('[project]\nname = "demo-ocr"\n')
    (source / "manifest.json").write_text(json.dumps({**layered_direct, "version": "1.1.0"}))
    assert runtime.plugin_manifest_identity("demo-ocr", source_root=source) == {
        "plugin_id": "demo.ocr", "version": "1.1.0",
    }

    packaged.write_text(json.dumps({**layered_direct, "version": ""}))
    with pytest.raises(ValueError):
        runtime.plugin_manifest_identity("demo-ocr", source_root=site)
    (site / "pyproject.toml").write_text('[project]\nname = "unrelated"\n')
    (site / "manifest.json").write_text(json.dumps(layered_direct))
    packaged.unlink()
    with pytest.raises(FileNotFoundError):
        runtime.plugin_manifest_identity("demo-ocr", source_root=site)
    packaged.write_text(json.dumps(layered_direct))
    record.write_text("demo_ocr.py,,\n")
    with pytest.raises(FileNotFoundError):
        runtime.plugin_manifest_identity("demo-ocr", source_root=site)


def test_load_manifest_accepts_v1_layered_and_rejects_legacy_flat_and_filename(
    tmp_path: Path, layered_direct
) -> None:
    artifact = f"registry.example/yolo@sha256:{DIGEST_B}"
    v1_file = tmp_path / "manifest.json"
    v1_file.write_text(json.dumps(layered_direct), encoding="utf-8")
    loaded_v1 = load_manifest(v1_file)
    assert loaded_v1.execution_mode == "direct"
    assert loaded_v1.artifact is None

    legacy_named = tmp_path / "yoao-plugin.json"
    legacy_named.write_text(json.dumps(layered_direct), encoding="utf-8")
    with pytest.raises(ValueError, match="yoao-plugin.json"):
        load_manifest(legacy_named)
    with pytest.raises(ValueError, match="yoao-plugin.json"):
        sdk_manifest.load_manifest_file(legacy_named)

    projected_file = tmp_path / "projected.json"
    projected_file.write_text(loaded_v1.model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="layered"):
        load_manifest(projected_file)

    legacy_flat = {
        "plugin_id": "legacy.det",
        "version": "1.0",
        "publisher": "Example",
        "license": "MIT",
        "artifact": artifact,
        "sdk_compatibility": ">=1",
        "entrypoint": ["python", "-m", "plugin"],
        "capabilities": ["inference", "detection"],
        "models": [
            {
                "id": "detect",
                "task": "detect",
                "is_interactive": False,
                "supported_prompts": ["none"],
                "supported_inputs": ["full_image"],
                "supported_geometric_outputs": ["bbox"],
            }
        ],
        "pools": {"models": {"cap": 1}},
        "resource": {"device": "cpu", "memory_mb": 512, "gpu_memory_mb": 0},
        "asset_manifest_sha256": DIGEST_A,
        "allowed_asset_sources": ["https://example.com/assets"],
        "managed_model_compatibility": [],
    }
    legacy_file = tmp_path / "legacy.json"
    legacy_file.write_text(json.dumps(legacy_flat), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_schema|flat"):
        load_manifest(legacy_file)
    with pytest.raises(ValidationError, match="flat"):
        sdk_manifest.ExtensionManifestV1.model_validate(legacy_flat)

    missing_schema = {k: v for k, v in layered_direct.items() if k != "manifest_schema"}
    with pytest.raises(ValidationError, match="manifest_schema"):
        sdk_manifest.ExtensionManifestV1.model_validate(missing_schema)

    missing_format = json.loads(json.dumps(layered_direct))
    del missing_format["extension"]["managed_model_compatibility"][0]["format"]
    with pytest.raises(ValidationError):
        sdk_manifest.ExtensionManifestV1.model_validate(missing_format)
    with pytest.raises(ValidationError):
        platform_plugin.InferenceExtensionManifestV1.model_validate(missing_format)


def test_inference_ui_modes_constants_and_schema_match_platform_contract() -> None:
    from yoao.contracts.inference import ui_modes as platform_ui
    from yoao_plugin_sdk.inference import ui_modes as sdk_ui

    assert sdk_ui.MAX_INFERENCE_UI_MODES == platform_ui.MAX_INFERENCE_UI_MODES
    assert sdk_ui.MAX_UI_MODE_DEFAULT_PARAMS == platform_ui.MAX_UI_MODE_DEFAULT_PARAMS
    assert sdk_ui.UI_MODE_ID_PATTERN == platform_ui.UI_MODE_ID_PATTERN
    assert sdk_ui.UI_MODE_HOTKEY_PATTERN == platform_ui.UI_MODE_HOTKEY_PATTERN
    assert sdk_ui.UI_MODE_PROMPT_FAMILIES == platform_ui.UI_MODE_PROMPT_FAMILIES
    assert sdk_ui.UI_MODE_OUTPUT_GEOMETRIES == platform_ui.UI_MODE_OUTPUT_GEOMETRIES
    assert sdk_ui.WORKBENCH_TOOL_ICON_IDS == platform_ui.WORKBENCH_TOOL_ICON_IDS

    def _strip_mapping(schema: Any) -> Any:
        if isinstance(schema, dict):
            return {
                k: _strip_mapping(v)
                for k, v in schema.items()
                if k != "mapping"
            }
        if isinstance(schema, list):
            return [_strip_mapping(item) for item in schema]
        return schema

    sdk_schema = _strip_mapping(_deref_schema(sdk_ui.InferenceUiModeV1.model_json_schema()))
    platform_schema = _strip_mapping(
        _deref_schema(platform_ui.InferenceUiModeDeclarationV1.model_json_schema())
    )
    assert sdk_schema == platform_schema

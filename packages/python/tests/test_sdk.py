from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from yoao_plugin_sdk import (
    EXTENSION_MANIFEST_SCHEMA,
    EXTENSION_POINTS,
    CatalogArtifactsManifestV1,
    CatalogTargetArtifactV1,
    CatalogWeightAssetV1,
    ExtensionManifestV1,
    load_catalog_artifacts_file,
    load_manifest_file,
    read_secret,
    validate_catalog_artifacts_dict,
    verify_bearer_token,
)
from yoao_plugin_sdk.cli import main as cli_main
from yoao_plugin_sdk.format_adapter import (
    BUILTIN_FORMAT_GROUPS,
    BUILTIN_FORMAT_IDS,
    FORMAT_ADAPTER_PROTOCOL,
    FORMAT_ADAPTER_PROTOCOL_V1,
    FORMAT_ADAPTER_PROTOCOL_V2,
    MAX_EXPORT_FILES,
    MAX_EXPORT_MEDIA_LAYOUT,
    MAX_PARSED_ITEMS,
    SUPPORTED_FORMAT_ADAPTER_PROTOCOLS,
    ExportFile,
    ExportMediaRef,
    ExportRenderRequest,
    ExportRenderRequestV2,
    ExportRenderResponse,
    ExportRenderResponseV2,
    FormatAdapterExportSpecV2,
    FormatAdapterImportSpecV2,
    ImportParseResponse,
    ImportParseResponseV2,
    ParsedAnnotation,
    ParsedItem,
    SetupResponseV1,
    SetupResponseV2,
)
from yoao_plugin_sdk.inference import INFERENCE_PROTOCOL_VERSION, SUPPORTED_CAPABILITIES
from yoao_plugin_sdk.notification import DeliverRequest, DeliverResult, DeliveryEnvelope
from yoao_plugin_sdk.trainer import (
    PREVIEW_MAX_POOL_BYTES,
    PREVIEW_MAX_SOURCE_BYTES,
    TRAINER_PROTOCOL_VERSION,
    PreviewOutputV1,
    PreviewReportV1,
    PreviewSourceV1,
    PreviewSpecV1,
    ServingCompatibilityV1,
    TrainArtifactV1,
    TrainEventV1,
    TrainReceiptV1,
    TrainSpecV1,
    TrainerArchitectureV1,
    TrainerCapabilitiesV1,
    ValidateConfigResultV1,
    ValidationIssueV1,
    atomic_write_json,
    canonical_json_bytes,
    canonical_json_digest,
    trainer_entrypoint_digest,
    write_event_jsonl,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
DIGEST_D = "d" * 64
DIGEST_E = "e" * 64


def _collect_schema_keys(node: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            found.update(_collect_schema_keys(value))
    elif isinstance(node, list):
        for item in node:
            found.update(_collect_schema_keys(item))
    return found


@pytest.mark.parametrize("extension_point", EXTENSION_POINTS)
def test_cli_init_and_validate_all_extension_points(
    tmp_path: Path, extension_point: str
) -> None:
    target = tmp_path / f"demo-{extension_point.replace('_', '-')}"
    assert cli_main(["init", "--type", extension_point, str(target)]) == 0
    manifest_file = target / "manifest.json"
    assert manifest_file.exists()
    assert cli_main(["validate", str(manifest_file)]) == 0
    manifest = load_manifest_file(manifest_file)
    assert manifest.manifest_schema == EXTENSION_MANIFEST_SCHEMA
    assert manifest.extension_point == extension_point


def test_cli_version_and_inference_example_scaffold(tmp_path: Path) -> None:
    assert cli_main(["version"]) == 0
    target = tmp_path / "demo-inference-example"
    assert cli_main(["init", "--type", "inference", "--example", str(target)]) == 0
    assert (target / "manifest.json").is_file()
    assert (target / "pyproject.toml").is_file()
    assert (target / "my_color_region_plugin.py").is_file()
    assert "yoao-plugin-sdk[inference]" in (target / "pyproject.toml").read_text(encoding="utf-8")
    manifest = load_manifest_file(target / "manifest.json")
    assert manifest.entrypoint == [
        "my-color-region-plugin",
        "serve",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    assert cli_main(["init", "--type", "inference", "--example", str(target)]) == 1


def test_cli_trainer_example_scaffold_and_trainer_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    target = tmp_path / "my-cpu-trainer"
    assert cli_main(["init", "--type", "trainer", "--example", str(target)]) == 0
    assert (target / "manifest.json").is_file()
    assert (target / "pyproject.toml").is_file()
    assert (target / "demo_trainer.py").is_file()
    assert (target / "tests" / "test_demo_trainer.py").is_file()
    assert cli_main(["validate", str(target / "manifest.json")]) == 0
    assert cli_main(["init", "--type", "trainer", "--example", str(target)]) == 1

    capsys.readouterr()
    report_path = tmp_path / "trainer-check-report.json"
    rc = cli_main(
        [
            "trainer",
            "check",
            "--manifest",
            str(target / "manifest.json"),
            "--entrypoint",
            sys.executable,
            "--arg",
            str(target / "demo_trainer.py"),
            "--preview",
            "--report",
            str(report_path),
        ]
    )
    assert rc == 0
    stdout_report = json.loads(capsys.readouterr().out)
    file_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert stdout_report == file_report
    assert file_report["passed"] is True
    for check_name in (
        "manifest",
        "describe",
        "validate_config",
        "train",
        "input_membership",
        "cancel",
        "preview",
    ):
        assert file_report["checks"][check_name]["passed"] is True

    # Malformed --entrypoint quotes and non-finite/non-positive --timeout return exit code 2.
    capsys.readouterr()
    assert cli_main(["trainer", "check", "--entrypoint", '"unclosed']) == 2
    assert "Invalid --entrypoint" in capsys.readouterr().err

    capsys.readouterr()
    assert cli_main(["trainer", "check", "--entrypoint", "echo", "--timeout", "nan"]) == 2
    assert "Invalid --timeout" in capsys.readouterr().err

    for bad_timeout in ("nan", "inf", "-inf", "0", "-5"):
        capsys.readouterr()
        assert (
            cli_main(["trainer", "check", "--entrypoint", "echo", f"--timeout={bad_timeout}"]) == 2
        )
        assert "Invalid --timeout" in capsys.readouterr().err


def test_manifest_rejects_shell_entrypoint_and_self_reported_source_tier() -> None:
    with pytest.raises(ValidationError, match="shell"):
        ExtensionManifestV1.model_validate(
            {
                "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
                "extension_point": "format_adapter",
                "plugin_id": "bad.shell",
                "version": "0.1.0",
                "publisher": "Test",
                "license": "MIT",
                "protocol_version": "yoao-format-adapter/v1",
                "entrypoint": ["bash", "-c", "id"],
                "capabilities": ["import"],
                "resource": {"memory_mb": 128},
                "extension": {
                    "format_id": "bad-shell",
                    "adapter_version": "0.1.0",
                    "manifest_version": "1",
                    "media_types": ["image"],
                    "option_schema": {},
                    "allowed_egress_hosts": [],
                },
            }
        )
    with pytest.raises(ValidationError):
        ExtensionManifestV1.model_validate(
            {
                "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
                "extension_point": "theme",
                "plugin_id": "spoof.tier",
                "version": "0.1.0",
                "publisher": "Test",
                "license": "MIT",
                "protocol_version": "yoao-theme/v1",
                "capabilities": ["dark"],
                "extension": {"source_tier": "official"},
            }
        )


def test_auth_and_protocol_models(tmp_path: Path) -> None:
    assert INFERENCE_PROTOCOL_VERSION == "yoao-inference/v2"
    assert "inference" in SUPPORTED_CAPABILITIES
    assert "detection" in SUPPORTED_CAPABILITIES
    assert "managed_evaluation" in SUPPORTED_CAPABILITIES
    assert "train" not in SUPPORTED_CAPABILITIES

    secret_file = tmp_path / "token.txt"
    secret_file.write_text("  super-secret  \n", encoding="utf-8")
    assert read_secret({"T_FILE": str(secret_file)}, "T", "T_FILE") == "super-secret"
    assert verify_bearer_token("Bearer super-secret", "super-secret") is True
    assert verify_bearer_token("Bearer wrong", "super-secret") is False

    req = DeliverRequest(
        channel_id="feishu_dm",
        envelope=DeliveryEnvelope(
            event="task.rejected",
            delivery_id="11111111-1111-4111-8111-111111111111",
            occurred_at="2026-11-25T00:00:00Z",
            data={"task_display_id": "T-1"},
        ),
        recipient_address={"open_id": "ou_123"},
    )
    assert req.channel_id == "feishu_dm"
    assert DeliverResult(status="delivered", provider_message_id="om_1").status == "delivered"

    parsed = ImportParseResponse(
        items=[
            ParsedItem(
                media_path="a.jpg",
                width=100,
                height=100,
                annotations=[
                    ParsedAnnotation(
                        class_name="car",
                        tool_unit_id="bbox",
                        geometry={"type": "bbox", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2},
                    )
                ],
            )
        ]
    )
    assert len(json.loads(parsed.model_dump_json())["items"]) == 1

    export_req = ExportRenderRequest(
        format_id="labelme-json",
        media_type="image",
        classes=["car"],
        tasks=[{"file_path": "tasks/1/a.jpg", "width": 100, "height": 100, "annotations": []}],
    )
    assert export_req.protocol_version == "yoao-format-adapter/v1"
    export_res = ExportRenderResponse(files=[ExportFile.from_bytes("a.json", b"{}")])
    assert export_res.files[0].decoded_bytes() == b"{}"
    with pytest.raises(ValidationError):
        ExportFile.from_bytes("../escape.json", b"{}")
    with pytest.raises(ValidationError):
        ExportRenderResponse(
            files=[ExportFile.from_bytes("a.json", b"{}"), ExportFile.from_bytes("a.json", b"{}")]
        )


def test_inference_extension_manifest_container_and_direct_modes(tmp_path: Path) -> None:
    base_extension = {
        "models": [
            {
                "id": "seg",
                "task": "segment",
                "is_interactive": False,
                "supported_prompts": ["none"],
                "supported_inputs": ["full_image", "crop"],
                "supported_geometric_outputs": ["polygon", "mask_rle"],
            }
        ],
        "pools": {"seg": {"cap": 2}},
        "compute": {"device": "cuda", "gpu_memory_mb": 2048},
        "asset_manifest_sha256": DIGEST_A,
        "allowed_asset_sources": ["https://example.com/weights"],
        "managed_model_compatibility": [
            {"framework": "ultralytics", "format": None, "runtime_device": "cuda"}
        ],
    }
    container_doc = {
        "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
        "extension_point": "inference",
        "plugin_id": "yoao.inference.yolo",
        "version": "1.0.0",
        "display_name": "YOLO Inference",
        "description": "Multi-task detection and segmentation plugin.",
        "homepage": "https://example.com/yolo",
        "publisher": "YOAO Official",
        "license": "AGPL-3.0",
        "protocol_version": INFERENCE_PROTOCOL_VERSION,
        "entrypoint": ["yoao-yolo", "serve", "--port", "8000"],
        "capabilities": [
            "inference",
            "detection",
            "segmentation",
            "managed_models",
            "managed_evaluation",
        ],
        "resource": {"memory_mb": 2048},
        "extension": base_extension,
    }
    parsed_container = ExtensionManifestV1.model_validate(container_doc)
    bound = parsed_container.bind_artifact(f"ghcr.io/yoao/yolo@sha256:{DIGEST_B}")
    assert bound.artifact == f"ghcr.io/yoao/yolo@sha256:{DIGEST_B}"

    direct_doc = {
        "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
        "extension_point": "inference",
        "plugin_id": "custom.inference.ocr",
        "version": "0.2.0",
        "publisher": "Team",
        "license": "MIT",
        "protocol_version": INFERENCE_PROTOCOL_VERSION,
        "capabilities": ["inference", "ocr", "doc_layout"],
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
            "compute": {"device": "cuda", "gpu_memory_mb": 0},
        },
    }
    parsed_direct = ExtensionManifestV1.model_validate(direct_doc)
    assert parsed_direct.entrypoint is None
    assert parsed_direct.resource is None
    with pytest.raises(ValueError, match="direct inference manifest"):
        parsed_direct.bind_artifact(f"ghcr.io/yoao/ocr@sha256:{DIGEST_B}")

    invalid_cases = [
        {**container_doc, "capabilities": ["inference", "train"]},
        {**container_doc, "capabilities": ["detection"]},
        {**container_doc, "capabilities": ["inference", "managed_evaluation"]},
        {
            **container_doc,
            "capabilities": ["inference", "detection"],
            "extension": {**base_extension, "managed_model_compatibility": [{"framework": "x", "format": None, "runtime_device": "cuda"}]},
        },
        {
            **container_doc,
            "extension": {**base_extension, "asset_manifest_sha256": None},
        },
        {
            **container_doc,
            "extension": {**base_extension, "compute": {"device": "cuda", "gpu_memory_mb": 0}},
        },
        {**direct_doc, "artifact": f"ghcr.io/yoao/ocr@sha256:{DIGEST_B}"},
        {**direct_doc, "extension": {**direct_doc["extension"], "source_tier": "official"}},
    ]
    for bad in invalid_cases:
        with pytest.raises(ValidationError):
            ExtensionManifestV1.model_validate(bad)

    for extra_bad in (
        {k: v for k, v in container_doc.items() if k != "manifest_schema"},
        {**container_doc, "homepage": "https://example.com:99999/x"},
        {**container_doc, "homepage": "https://example.com:/x"},
        {**container_doc, "homepage": "https://2130706433/x"},
        {**container_doc, "entrypoint": ["yoao-yolo", "   "]},
        {**container_doc, "version": "   "},
        {**container_doc, "license": "MIT\x00"},
    ):
        with pytest.raises(ValidationError):
            ExtensionManifestV1.model_validate(extra_bad)

    dup_file = tmp_path / "dup-manifest.json"
    dup_file.write_text(
        '{"manifest_schema":"yoao-extension-manifest/v1","manifest_schema":"x"}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_manifest_file(dup_file)


def test_trainer_protocol_models_and_atomic_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compat = ServingCompatibilityV1(
        framework="example-trainer",
        format=None,
        training_runtime={"python": "3.12", "framework": "1.0.0"},
        compatible_serving_runtimes=[{"device": "cpu", "framework": "1.0.0"}],
    )
    caps = TrainerCapabilitiesV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        framework_id="example-trainer",
        framework_version="1.0.0",
        runtime_versions={"python": "3.12"},
        supported_tasks=["detect"],
        supported_dataset_contracts=["bbox-v1"],
        architectures=[
            TrainerArchitectureV1(
                id="demo-n",
                family="demo",
                tasks=["detect"],
                base_asset_filename="demo-n.pt",
                base_asset_sha256=DIGEST_A,
            )
        ],
        policy_digests={"budget": DIGEST_B},
        serving_compatibility=[compat],
    )
    assert caps.protocol_version == TRAINER_PROTOCOL_VERSION
    assert len(canonical_json_digest(caps)) == 64

    valid_cfg = ValidateConfigResultV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        valid=True,
        schema_id="example-1.0.0-detect-1",
        schema_digest=DIGEST_A,
        resolved_config={"epochs": 10},
        effective_values={"epochs": 10},
        origins={"epochs": "user"},
    )
    assert valid_cfg.valid is True
    invalid_cfg = ValidateConfigResultV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        valid=False,
        issues=[ValidationIssueV1(code="range_error", field="epochs", message="must be >= 1")],
    )
    assert len(invalid_cfg.issues) == 1

    spec = TrainSpecV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        run_id="run-1",
        attempt_id="attempt-1",
        framework_id="example-trainer",
        task="detect",
        architecture_id="demo-n",
        dataset_contract="bbox-v1",
        dataset_dir="/work/input/dataset",
        dataset_snapshot_digest=DIGEST_A,
        config_digest=DIGEST_B,
        classes_digest=DIGEST_C,
        schema_id="example-1.0.0-detect-1",
        schema_digest=DIGEST_D,
        parameters={"epochs": 10},
    )
    spec_path = tmp_path / "nested" / "spec.json"
    atomic_write_json(spec_path, spec)
    assert stat.S_IMODE(spec_path.stat().st_mode) == 0o644
    raw_spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert raw_spec["attempt_id"] == "attempt-1"
    assert TrainSpecV1.model_validate(raw_spec) == spec

    events_path = tmp_path / "events.jsonl"
    write_event_jsonl(
        events_path,
        TrainEventV1(
            seq=1,
            kind="epoch",
            epoch=1,
            total_epochs=10,
            progress=1,
            metrics={"map50": 0.72},
        ),
    )
    write_event_jsonl(
        events_path,
        TrainEventV1(seq=2, kind="progress", progress=-0.0, metrics={"loss": -0.0}),
    )
    lines = events_path.read_text(encoding="utf-8").splitlines()
    assert "-0.0" not in lines[1]
    rows = [json.loads(line) for line in lines]
    assert rows[0]["progress"] == 1.0
    assert rows[1]["progress"] == 0.0
    assert rows[1]["metrics"]["loss"] == 0.0

    receipt = TrainReceiptV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        status="succeeded",
        artifacts=[
            TrainArtifactV1(
                role="weights",
                filename="best.pt",
                sha256=DIGEST_A,
                size_bytes=1024,
            )
        ],
        serving_compatibility=compat,
    )
    receipt_path = tmp_path / "result.json"
    atomic_write_json(receipt_path, receipt, mode=0o600)
    assert stat.S_IMODE(receipt_path.stat().st_mode) == 0o600
    raw_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert raw_receipt["serving_compatibility"]["format"] is None
    reloaded = TrainReceiptV1.model_validate(raw_receipt)
    assert reloaded == receipt
    assert canonical_json_digest(reloaded) == canonical_json_digest(raw_receipt)
    assert b"-0.0" not in canonical_json_bytes({"z": -0.0})

    failed_receipt = TrainReceiptV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        status="failed",
        failure_code="oom",
        failure_message="CUDA out of memory",
    )
    assert failed_receipt.failure_code == "oom"

    preview_spec = PreviewSpecV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        preview_id="preview-1",
        framework_id="example-trainer",
        task="detect",
        architecture_id="demo-n",
        input_digest=DIGEST_E,
        config_digest=DIGEST_A,
        dataset_snapshot_digest=DIGEST_B,
        policy_digest=DIGEST_C,
        seed=42,
        epoch=1,
        count=2,
        sources=[
            PreviewSourceV1(
                task_id="task-1",
                filename="images/a.jpg",
                sha256=DIGEST_D,
                width=640,
                height=480,
                size_bytes=12345,
                box_count=3,
                label_path="labels/a.txt",
                label_sha256=DIGEST_A,
            )
        ],
        parameters={"mosaic": 0.5},
        native_values={"device": "cpu", "workers": 0},
        pool_summary={"candidate_count": 1},
    )
    preview_report = PreviewReportV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        status="succeeded",
        input_digest=preview_spec.input_digest,
        policy_digest=DIGEST_C,
        cuda_initialized=False,
        outputs=[
            PreviewOutputV1(
                filename="preview-0.png",
                sha256=DIGEST_A,
                size_bytes=4096,
                width=640,
                height=640,
                box_count=3,
                metadata={"clipped": 0, "filtered": 0},
            )
        ],
        runtime={"cpu_only": True},
        details={"mosaic_closed": False},
    )
    assert preview_report.cuda_initialized is False

    failed_preview = PreviewReportV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        status="failed",
        input_digest=preview_spec.input_digest,
        policy_digest=DIGEST_C,
        failure_code="preview_timeout",
        failure_message="exceeded 45s",
    )
    assert failed_preview.status == "failed"

    def _boom(_src: str, _dst: Path) -> None:
        raise RuntimeError("simulated replace error")

    monkeypatch.setattr(os, "replace", _boom)
    fail_target = tmp_path / "cleanup" / "atomic.json"
    with pytest.raises(RuntimeError, match="simulated replace error"):
        atomic_write_json(fail_target, {"ok": True})
    assert not fail_target.exists()
    assert not list(fail_target.parent.glob(".tmp-*"))


def test_trainer_models_emit_valid_json_schema_with_required_protocol_version() -> None:
    for model_cls in (
        TrainerCapabilitiesV1,
        ValidateConfigResultV1,
        TrainSpecV1,
        TrainReceiptV1,
        PreviewSpecV1,
        PreviewReportV1,
    ):
        schema = model_cls.model_json_schema()
        assert "protocol_version" in schema.get("required", [])
        keys = _collect_schema_keys(schema)
        assert "ge" not in keys
        assert "le" not in keys

    event_schema = TrainEventV1.model_json_schema()
    event_keys = _collect_schema_keys(event_schema)
    assert "ge" not in event_keys
    assert "le" not in event_keys
    progress_any_of = event_schema["properties"]["progress"]["anyOf"]
    number_branch = next(item for item in progress_any_of if item.get("type") == "number")
    assert number_branch["minimum"] == 0.0
    assert number_branch["maximum"] == 1.0


def test_trainer_protocol_negative_invariants(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ServingCompatibilityV1(framework="demo", format="")
    with pytest.raises(ValidationError):
        ServingCompatibilityV1(framework="demo", format="   ")
    with pytest.raises(ValidationError):
        ServingCompatibilityV1.model_validate({"framework": "demo"})
    with pytest.raises(ValidationError):
        ServingCompatibilityV1.model_validate({"framework": "demo", "format": None, "extra": 1})

    with pytest.raises(ValidationError):
        TrainReceiptV1.model_validate({"status": "cancelled"})
    with pytest.raises(ValidationError):
        TrainerArchitectureV1(
            id="demo-n",
            family="demo",
            tasks=["detect"],
            base_asset_sha256=DIGEST_A,
        )
    with pytest.raises(ValidationError):
        TrainerCapabilitiesV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            framework_id="demo",
            framework_version="1.0.0",
            supported_tasks=["detect"],
            supported_dataset_contracts=["bbox-v1"],
            architectures=[
                TrainerArchitectureV1(id="demo-n", family="demo", tasks=["segment"])
            ],
        )
    with pytest.raises(ValidationError):
        TrainerCapabilitiesV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            framework_id="demo",
            framework_version="1.0.0",
            runtime_versions={" bad": "1.0"},
            supported_tasks=["detect"],
            supported_dataset_contracts=["bbox-v1"],
            architectures=[
                TrainerArchitectureV1(id="demo-n", family="demo", tasks=["detect"])
            ],
        )
    with pytest.raises(ValidationError):
        TrainerCapabilitiesV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            framework_id="demo",
            framework_version="1.0.0",
            supported_tasks=["detect"],
            supported_dataset_contracts=["bbox-v1"],
            architectures=[
                TrainerArchitectureV1(id="demo-n", family="demo", tasks=["detect"])
            ],
            policy_digests={"budget": "not-a-sha"},
        )

    with pytest.raises(ValidationError):
        ValidateConfigResultV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            valid=True,
            schema_id="s-1",
        )
    with pytest.raises(ValidationError):
        ValidateConfigResultV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            valid=True,
            schema_id="s-1",
            schema_digest=DIGEST_A,
            issues=[ValidationIssueV1(code="err", message="bad")],
        )
    with pytest.raises(ValidationError):
        ValidateConfigResultV1(protocol_version=TRAINER_PROTOCOL_VERSION, valid=False)

    with pytest.raises(ValidationError):
        TrainSpecV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            run_id="run-1",
            attempt_id="attempt-1",
            framework_id="demo",
            task="detect",
            architecture_id="demo-n",
            dataset_contract="bbox-v1",
            dataset_dir="/work/input/dataset",
            dataset_snapshot_digest=DIGEST_A,
            config_digest=DIGEST_B,
            classes_digest=DIGEST_C,
            resume_checkpoint_path="/work/input/resume.pt",
            init_weights_path="/work/input/init.pt",
        )
    with pytest.raises(ValidationError):
        TrainSpecV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            run_id="run-1",
            attempt_id="attempt-1",
            framework_id="demo",
            task="detect",
            architecture_id="demo-n",
            dataset_contract="bbox-v1",
            dataset_dir="/work/input/dataset",
            dataset_snapshot_digest=DIGEST_A,
            config_digest=DIGEST_B,
            classes_digest=DIGEST_C,
            schema_id="only-id",
        )

    with pytest.raises(ValidationError):
        TrainEventV1(seq=1, kind="epoch", epoch=5, total_epochs=3)
    with pytest.raises(ValidationError):
        TrainEventV1(seq=1, kind="progress", progress=float("nan"))
    with pytest.raises(ValidationError):
        TrainEventV1.model_validate({"seq": 1, "kind": "progress", "progress": True})
    with pytest.raises(ValueError):
        write_event_jsonl(
            tmp_path / "never-created" / "events.jsonl",
            TrainEventV1(seq=1, kind="epoch", epoch=1, metrics={"loss": float("nan")}),
        )
    assert not (tmp_path / "never-created").exists()

    with pytest.raises(ValidationError):
        TrainArtifactV1(
            role="weights",
            filename="../escape.pt",
            sha256=DIGEST_A,
            size_bytes=10,
        )
    with pytest.raises(ValidationError):
        TrainReceiptV1(protocol_version=TRAINER_PROTOCOL_VERSION, status="failed")
    with pytest.raises(ValidationError):
        TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            failure_code="unexpected",
        )

    with pytest.raises(ValidationError):
        PreviewSourceV1(
            task_id="t-1",
            filename="../secret.jpg",
            sha256=DIGEST_A,
            width=100,
            height=100,
            size_bytes=100,
            box_count=0,
        )
    with pytest.raises(ValidationError):
        PreviewSourceV1(
            task_id="t-1",
            filename="images/huge.jpg",
            sha256=DIGEST_A,
            width=5000,
            height=4000,
            size_bytes=100,
            box_count=0,
        )
    with pytest.raises(ValidationError):
        PreviewSourceV1(
            task_id="t-1",
            filename="images/a.jpg",
            sha256=DIGEST_A,
            width=100,
            height=100,
            size_bytes=100,
            box_count=0,
            label_path="labels/a.txt",
        )
    with pytest.raises(ValidationError):
        PreviewSpecV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            preview_id="p-oversize",
            framework_id="demo",
            task="detect",
            architecture_id="demo-n",
            input_digest=DIGEST_E,
            config_digest=DIGEST_A,
            dataset_snapshot_digest=DIGEST_B,
            policy_digest=DIGEST_C,
            seed=1,
            epoch=1,
            count=1,
            sources=[
                PreviewSourceV1(
                    task_id=f"t-{idx}",
                    filename=f"images/{idx}.jpg",
                    sha256=DIGEST_D,
                    width=100,
                    height=100,
                    size_bytes=PREVIEW_MAX_SOURCE_BYTES,
                    box_count=0,
                )
                for idx in range((PREVIEW_MAX_POOL_BYTES // PREVIEW_MAX_SOURCE_BYTES) + 1)
            ],
        )
    with pytest.raises(ValidationError):
        PreviewReportV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            input_digest=DIGEST_A,
            policy_digest=DIGEST_B,
            cuda_initialized=True,
            outputs=[
                PreviewOutputV1(
                    filename="p0.png",
                    sha256=DIGEST_C,
                    size_bytes=100,
                    width=64,
                    height=64,
                    box_count=1,
                )
            ],
        )
    with pytest.raises(ValidationError):
        PreviewReportV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            input_digest=DIGEST_A,
            policy_digest=DIGEST_B,
            outputs=[],
        )
    with pytest.raises(ValidationError):
        PreviewReportV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="failed",
            input_digest=DIGEST_A,
            policy_digest=DIGEST_B,
        )

    bad_dir = tmp_path / "never-mkdir"
    bad_path = bad_dir / "nan.json"
    with pytest.raises(ValueError):
        atomic_write_json(bad_path, {"loss": float("nan")})
    assert not bad_dir.exists()


def test_trainer_package_preserves_exports_and_has_zero_ml_imports() -> None:
    import subprocess
    import sys

    import yoao_plugin_sdk.trainer as trainer_pkg

    legacy_exports = {
        "PREVIEW_MAX_EDGE",
        "PREVIEW_MAX_OUTPUTS",
        "PREVIEW_MAX_OUTPUT_BOXES",
        "PREVIEW_MAX_OUTPUT_BYTES",
        "PREVIEW_MAX_POOL_BOXES",
        "PREVIEW_MAX_POOL_BYTES",
        "PREVIEW_MAX_POOL_PIXELS",
        "PREVIEW_MAX_SOURCES",
        "PREVIEW_MAX_SOURCE_BOXES",
        "PREVIEW_MAX_SOURCE_BYTES",
        "PREVIEW_MAX_SOURCE_PIXELS",
        "PREVIEW_SEED_MAX",
        "SHA256_PATTERN",
        "TRAINER_PROTOCOL_VERSION",
        "PreviewOutputV1",
        "PreviewReportV1",
        "PreviewSourceV1",
        "PreviewSpecV1",
        "ServingCompatibilityV1",
        "TrainArtifactV1",
        "TrainEventV1",
        "TrainReceiptV1",
        "TrainSpecV1",
        "TrainerArchitectureV1",
        "TrainerCapabilitiesV1",
        "ValidateConfigResultV1",
        "ValidationIssueV1",
        "atomic_write_json",
        "canonical_json_bytes",
        "canonical_json_digest",
        "write_event_jsonl",
    }
    assert legacy_exports.issubset(set(trainer_pkg.__all__))

    probe = (
        "import json, sys, yoao_plugin_sdk.trainer; "
        "forbidden = {'torch', 'torchvision', 'ultralytics', 'libreyolo', 'cv2', 'numpy', 'yaml', 'httpx', 'fastapi'}; "
        "loaded = sorted(m for m in forbidden if m in sys.modules); "
        "print(json.dumps(loaded))"
    )
    out = subprocess.check_output([sys.executable, "-c", probe], text=True)
    assert json.loads(out) == []


def test_deliver_result_and_train_event_validators_enforce_status_and_kind_invariants() -> None:
    # DeliverResult valid variants
    delivered = DeliverResult(status="delivered", provider_message_id="msg-1")
    assert set(delivered.model_dump().keys()) == {
        "status",
        "provider_message_id",
        "reason",
        "retry_after_seconds",
    }
    assert DeliverResult(status="delivered").provider_message_id is None
    assert DeliverResult(status="retryable", reason="rate limited", retry_after_seconds=30).retry_after_seconds == 30
    assert DeliverResult(status="permanent", reason="invalid recipient").retry_after_seconds is None

    # DeliverResult illegal combinations
    for bad_deliver in (
        {"status": "delivered", "reason": "should not exist"},
        {"status": "delivered", "retry_after_seconds": 10},
        {"status": "delivered", "provider_message_id": "   "},
        {"status": "retryable"},
        {"status": "retryable", "reason": "   "},
        {"status": "retryable", "reason": "err", "provider_message_id": "msg-1"},
        {"status": "permanent"},
        {"status": "permanent", "reason": "err", "provider_message_id": "msg-1"},
        {"status": "permanent", "reason": "err", "retry_after_seconds": 30},
    ):
        with pytest.raises(ValidationError):
            DeliverResult.model_validate(bad_deliver)

    # TrainEventV1 kind-coupled invariants (and zero extra serialized fields)
    valid_events = [
        TrainEventV1(seq=1, kind="phase", phase="preparing"),
        TrainEventV1(seq=2, kind="epoch", epoch=1, total_epochs=5),
        TrainEventV1(seq=3, kind="progress", progress=0.5),
        TrainEventV1(seq=4, kind="checkpoint", epoch=1, detail={"filename": "checkpoint-0001.pt"}),
        TrainEventV1(seq=5, kind="warning", detail={"message": "slow io"}),
    ]
    expected_event_keys = {
        "seq",
        "kind",
        "phase",
        "epoch",
        "total_epochs",
        "progress",
        "metrics",
        "detail",
    }
    for ev in valid_events:
        assert set(ev.model_dump().keys()) == expected_event_keys

    for bad_event in (
        {"seq": 1, "kind": "phase"},
        {"seq": 1, "kind": "epoch"},
        {"seq": 1, "kind": "progress"},
        {"seq": 1, "kind": "checkpoint"},
        {"seq": 1, "kind": "warning"},
        {"seq": 1, "kind": "warning", "detail": {}},
    ):
        with pytest.raises(ValidationError):
            TrainEventV1.model_validate(bad_event)


def test_format_adapter_v1_and_v2_models_and_manifest_protocols(tmp_path: Path) -> None:
    assert FORMAT_ADAPTER_PROTOCOL == FORMAT_ADAPTER_PROTOCOL_V1 == "yoao-format-adapter/v1"
    assert FORMAT_ADAPTER_PROTOCOL_V2 == "yoao-format-adapter/v2"
    assert SUPPORTED_FORMAT_ADAPTER_PROTOCOLS == frozenset(
        {"yoao-format-adapter/v1", "yoao-format-adapter/v2"}
    )
    assert MAX_PARSED_ITEMS == MAX_EXPORT_MEDIA_LAYOUT == MAX_EXPORT_FILES == 10_000
    reserved_groups = ("yolo", "coco", "png-mask", "mot", "native-json")
    assert set(reserved_groups) <= BUILTIN_FORMAT_GROUPS
    assert "coco" in BUILTIN_FORMAT_IDS

    long_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    assert 64 < len(long_mime) <= 128

    # Manifest accepts valid v1 and v2 format_adapter extensions, rejects v3 and invalid extensions.
    base_manifest = {
        "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
        "extension_point": "format_adapter",
        "plugin_id": "yoao.format.labelme-json",
        "version": "2.0.0",
        "display_name": "LabelMe JSON",
        "publisher": "YOAO Official",
        "license": "MIT",
        "entrypoint": ["node", "src/server.mjs"],
        "capabilities": ["import", "export"],
        "resource": {"memory_mb": 128},
    }
    valid_v1_ext = {
        "format_id": "labelme-json",
        "adapter_version": "1.0.0",
        "manifest_version": "1",
        "media_types": ["image"],
        "option_schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "ignore_unsupported_shapes": {"type": "boolean", "default": True},
            },
        },
        "allowed_egress_hosts": ["api.example.com"],
    }
    valid_v2_ext = {
        "format_id": "labelme-json",
        "adapter_version": "2.0.0",
        "manifest_version": "1",
        "group": "labelme",
        "group_label": "LabelMe",
        "group_description": "LabelMe JSON desktop annotation format.",
        "media_types": ["image"],
        "import": {
            "accept": [".json", long_mime],
            "options": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "ignore_unsupported_shapes": {"type": "boolean", "default": True},
                },
            },
        },
        "export": {
            "options": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "include_images": {"type": "boolean", "default": False},
                },
            },
            "includes_media": False,
        },
        "allowed_egress_hosts": [],
    }
    assert (
        ExtensionManifestV1.model_validate(
            {
                **base_manifest,
                "version": "1.0.0",
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_V1,
                "extension": valid_v1_ext,
            }
        ).protocol_version
        == FORMAT_ADAPTER_PROTOCOL_V1
    )
    assert (
        ExtensionManifestV1.model_validate(
            {
                **base_manifest,
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
                "extension": valid_v2_ext,
            }
        ).protocol_version
        == FORMAT_ADAPTER_PROTOCOL_V2
    )
    for bad_manifest in (
        {**base_manifest, "protocol_version": "yoao-format-adapter/v3", "extension": valid_v2_ext},
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
            "extension": {**valid_v2_ext, "option_schema": {}},
        },
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V1,
            "extension": {**valid_v1_ext, "import": {"accept": [".json"], "options": {}}},
        },
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
            "capabilities": ["export"],
            "extension": valid_v2_ext,
        },
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
            "capabilities": ["import"],
            "extension": valid_v2_ext,
        },
        *(
            {
                **base_manifest,
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
                "extension": {**valid_v2_ext, "group": group},
            }
            for group in reserved_groups
        ),
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
            "extension": {**valid_v2_ext, "format_id": "coco"},
        },
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
            "extension": {**valid_v2_ext, "group": None, "group_description": None},
        },
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
            "extension": {**valid_v2_ext, "allowed_egress_hosts": ["127.0.0.1"]},
        },
        {
            **base_manifest,
            "protocol_version": FORMAT_ADAPTER_PROTOCOL_V1,
            "extension": {**valid_v1_ext, "allowed_egress_hosts": ["https://example.com"]},
        },
    ):
        with pytest.raises(ValidationError):
            ExtensionManifestV1.model_validate(bad_manifest)

    # CLI scaffold emits a valid v2 format_adapter manifest.
    scaffold_dir = tmp_path / "custom-labelme"
    assert cli_main(["init", "--type", "format_adapter", str(scaffold_dir)]) == 0
    scaffolded = load_manifest_file(scaffold_dir / "manifest.json")
    assert scaffolded.protocol_version == FORMAT_ADAPTER_PROTOCOL_V2
    assert scaffolded.extension["import"] == {"accept": [".json"], "options": {}}
    assert scaffolded.extension["export"] == {"options": {}, "includes_media": False}
    assert scaffolded.extension["allowed_egress_hosts"] == []

    # SetupResponseV1 valid and negative checks.
    setup_v1 = SetupResponseV1(
        format_id="labelme-json",
        adapter_version="1.0.0",
        display_name="LabelMe JSON",
        description="v1 adapter",
        homepage="https://example.com/labelme",
        media_types=["image"],
        capabilities=["import", "export"],
        option_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "ignore_unsupported_shapes": {"type": "boolean", "default": True},
            },
        },
    )
    assert setup_v1.protocol_version == FORMAT_ADAPTER_PROTOCOL_V1
    assert setup_v1.manifest_version == "1"
    with pytest.raises(ValidationError):
        SetupResponseV1.model_validate(
            {
                **setup_v1.model_dump(),
                "option_schema": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"overwrite": {"type": "boolean"}},
                },
            }
        )
    with pytest.raises(ValidationError):
        SetupResponseV1.model_validate({**setup_v1.model_dump(), "homepage": "http://example.com"})

    # SetupResponseV2 alias parsing/dumping, group, accept, and directional option schemas.
    setup_v2_payload = {
        "protocol_version": FORMAT_ADAPTER_PROTOCOL_V2,
        "format_id": "labelme-json",
        "adapter_version": "2.0.0",
        "manifest_version": "1",
        "display_name": "LabelMe JSON",
        "description": "Zero-dependency Node.js LabelMe JSON adapter.",
        "homepage": "https://github.com/yoao-ai/yoao-plugins",
        "group": "labelme",
        "group_label": "LabelMe",
        "group_description": "LabelMe JSON desktop annotation format.",
        "media_types": ["image"],
        "capabilities": ["import", "export"],
        "import": {
            "accept": [".json", "application/json", "image/*", long_mime],
            "options": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "ignore_unsupported_shapes": {
                        "type": "boolean",
                        "title": "Ignore unsupported shapes",
                        "default": True,
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["strict", "lenient"],
                        "default": "lenient",
                    },
                },
                "required": ["mode"],
            },
        },
        "export": {
            "options": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "include_images": {
                        "type": "boolean",
                        "title": "Include original images",
                        "default": False,
                    },
                },
            },
            "includes_media": False,
        },
    }
    setup_v2 = SetupResponseV2.model_validate(setup_v2_payload)
    assert setup_v2.import_spec is not None
    assert setup_v2.import_spec.accept == [".json", "application/json", "image/*", long_mime]
    assert setup_v2.export_spec is not None
    assert setup_v2.export_spec.includes_media is False
    dumped_alias = setup_v2.model_dump(by_alias=True)
    assert "import" in dumped_alias and "export" in dumped_alias
    assert dumped_alias["group"] == "labelme"

    setup_v2_by_name = SetupResponseV2(
        format_id="labelme-json",
        adapter_version="2.0.0",
        display_name="LabelMe JSON",
        media_types=["image"],
        capabilities=["import", "export"],
        import_spec=FormatAdapterImportSpecV2(accept=[".json"]),
        export_spec=FormatAdapterExportSpecV2(includes_media=True),
    )
    assert setup_v2_by_name.model_dump(by_alias=True)["export"]["includes_media"] is True

    # SetupResponseV2 negative cases.
    invalid_setup_v2_cases: list[dict[str, Any]] = [
        # Reserved property 'overwrite'
        {
            **setup_v2_payload,
            "import": {
                "accept": [".json"],
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"overwrite": {"type": "boolean"}},
                },
            },
        },
        {
            **setup_v2_payload,
            "export": {
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"overwrite": {"type": "boolean"}},
                },
            },
        },
        # group_label / group_description without group
        {**setup_v2_payload, "group": None, "group_description": None},
        {**setup_v2_payload, "group": None, "group_label": None},
        # Invalid or reserved built-in group / format_id
        {**setup_v2_payload, "group": "LabelMe"},
        {**setup_v2_payload, "group": "1bad"},
        *({**setup_v2_payload, "group": group} for group in reserved_groups),
        {**setup_v2_payload, "format_id": "coco"},
        # import / export spec without corresponding capability
        {**setup_v2_payload, "capabilities": ["export"]},
        {**setup_v2_payload, "capabilities": ["import"]},
        # Bad accept entries (bad pattern, control char, duplicates, >128 chars)
        {**setup_v2_payload, "import": {"accept": ["json"]}},
        {**setup_v2_payload, "import": {"accept": ["*.json"]}},
        {**setup_v2_payload, "import": {"accept": [".json\n"]}},
        {**setup_v2_payload, "import": {"accept": [".json", ".json"]}},
        {**setup_v2_payload, "import": {"accept": ["application/" + "a" * 117]}},
        # Closed schema violations
        {**setup_v2_payload, "option_schema": {}},
        {
            **setup_v2_payload,
            "import": {
                "options": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {},
                }
            },
        },
        {
            **setup_v2_payload,
            "import": {
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"bad_type": {"type": "array"}},
                }
            },
        },
        {
            **setup_v2_payload,
            "import": {
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {f"p{i}": {"type": "boolean"} for i in range(9)},
                }
            },
        },
        {
            **setup_v2_payload,
            "import": {
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"a": {"type": "string"}},
                    "required": ["missing"],
                }
            },
        },
        {
            **setup_v2_payload,
            "import": {
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"a": {"type": "string", "enum": []}},
                }
            },
        },
        {
            **setup_v2_payload,
            "import": {
                "options": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "a": {"type": "string", "description": "x" * 9000},
                    },
                }
            },
        },
    ]
    for bad_setup in invalid_setup_v2_cases:
        with pytest.raises(ValidationError):
            SetupResponseV2.model_validate(bad_setup)

    # ImportParseResponse supports v1 and v2; ImportParseResponseV2 pins v2.
    assert ImportParseResponse().protocol_version == FORMAT_ADAPTER_PROTOCOL_V1
    assert (
        ImportParseResponse(protocol_version=FORMAT_ADAPTER_PROTOCOL_V2).protocol_version
        == FORMAT_ADAPTER_PROTOCOL_V2
    )
    parse_v2 = ImportParseResponseV2(items=[])
    assert isinstance(parse_v2, ImportParseResponse)
    assert parse_v2.protocol_version == FORMAT_ADAPTER_PROTOCOL_V2
    with pytest.raises(ValidationError):
        ImportParseResponseV2.model_validate(
            {"protocol_version": FORMAT_ADAPTER_PROTOCOL_V1, "items": []}
        )

    # ParsedAnnotation / ParsedItem / ImportParseResponse bounds parity
    with pytest.raises(ValidationError):
        ParsedAnnotation(
            class_name="car",
            tool_unit_id="bbox",
            geometry={"type": "bbox"},
            source_id="s" * 129,
        )
    with pytest.raises(ValidationError):
        ParsedItem(media_path="a.jpg", losses=[f"loss_{i}" for i in range(17)])
    with pytest.raises(ValidationError):
        ParsedItem(media_path="a.jpg", warnings=[{"code": f"w_{i}"} for i in range(33)])
    with pytest.raises(ValidationError):
        ImportParseResponse(items=[ParsedItem(media_path=f"{i}.jpg") for i in range(MAX_PARSED_ITEMS + 1)])

    # ExportRenderRequestV2 defaults to v2 and rejects v1.
    req_v2 = ExportRenderRequestV2(
        format_id="labelme-json",
        media_type="image",
        options={"include_images": True},
        classes=["car"],
        tasks=[],
    )
    assert req_v2.protocol_version == FORMAT_ADAPTER_PROTOCOL_V2
    with pytest.raises(ValidationError):
        ExportRenderRequestV2.model_validate(
            {
                "protocol_version": FORMAT_ADAPTER_PROTOCOL_V1,
                "format_id": "labelme-json",
                "media_type": "image",
            }
        )

    # ExportMediaRef & ExportRenderResponseV2 valid and negative invariants.
    uid1 = "11111111-1111-4111-8111-111111111111"
    uid2 = "22222222-2222-4222-8222-222222222222"
    res_v2 = ExportRenderResponseV2(
        files=[
            ExportFile.from_bytes("001.json", b"{}"),
            ExportFile.from_bytes("images/001.jpg.json", b"{}"),
        ],
        media_layout=[
            ExportMediaRef(task_id=uid1, path="images/001.jpg"),
            ExportMediaRef(task_id=uid2, path="images/002.png"),
        ],
    )
    assert res_v2.protocol_version == FORMAT_ADAPTER_PROTOCOL_V2
    assert len(res_v2.media_layout) == 2

    # Bad UUID and unsafe path in ExportMediaRef
    for bad_uid in (
        "11111111-1111-4111-8111-11111111111A",
        "11111111111141118111111111111111",
        "not-a-uuid",
    ):
        with pytest.raises(ValidationError):
            ExportMediaRef(task_id=bad_uid, path="images/001.jpg")
    for bad_path in ("../escape.jpg", "/abs.jpg", "images\\a.jpg", "images//a.jpg", "images/"):
        with pytest.raises(ValidationError):
            ExportMediaRef(task_id=uid1, path=bad_path)

    # Duplicate task_id in media_layout
    with pytest.raises(ValidationError):
        ExportRenderResponseV2(
            files=[],
            media_layout=[
                ExportMediaRef(task_id=uid1, path="images/a.jpg"),
                ExportMediaRef(task_id=uid1, path="images/b.jpg"),
            ],
        )

    # Case-insensitive path collision between files and media_layout
    with pytest.raises(ValidationError):
        ExportRenderResponseV2(
            files=[ExportFile.from_bytes("Images/A.JPG", b"{}")],
            media_layout=[ExportMediaRef(task_id=uid1, path="images/a.jpg")],
        )

    # Directory-prefix collision in both orders (case-insensitive)
    with pytest.raises(ValidationError):
        ExportRenderResponseV2(
            files=[ExportFile.from_bytes("images", b"{}")],
            media_layout=[ExportMediaRef(task_id=uid1, path="images/a.jpg")],
        )
    with pytest.raises(ValidationError):
        ExportRenderResponseV2(
            files=[ExportFile.from_bytes("a/b/c.json", b"{}")],
            media_layout=[ExportMediaRef(task_id=uid1, path="A/B")],
        )

    # Combined count exceeding MAX_EXPORT_FILES
    with pytest.raises(ValidationError):
        ExportRenderResponseV2(
            files=[ExportFile.from_bytes(f"f/{i}.json", b"{}") for i in range(6000)],
            media_layout=[
                ExportMediaRef(
                    task_id=f"{i:08x}-1111-4111-8111-111111111111",
                    path=f"m/{i}.jpg",
                )
                for i in range(4001)
            ],
        )


def test_uv_venv_manifest_target_matrix_and_trainer_entrypoint_digest(tmp_path: Path) -> None:
    uv_doc = {
        "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
        "extension_point": "inference",
        "plugin_id": "yoao.rapidocr",
        "version": "0.1.0",
        "publisher": "YOAO Official",
        "license": "Apache-2.0",
        "protocol_version": INFERENCE_PROTOCOL_VERSION,
        "entrypoint": ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0"],
        "capabilities": ["inference", "ocr", "detection"],
        "icon": "icon.png",
        "extension": {
            "execution_mode": "uv_venv",
            "python_version": ">=3.10",
            "lockfile": "uv.lock",
            "lockfile_sha256": DIGEST_A,
            "models": [
                {
                    "id": "ocr-e2e",
                    "task": "ocr",
                    "is_interactive": False,
                    "supported_prompts": ["none"],
                    "supported_inputs": ["full_image"],
                    "supported_geometric_outputs": ["polygon"],
                }
            ],
            "pools": {"ocr": {"cap": 3}},
            "compute": {"device": "cpu", "gpu_memory_mb": 0},
            "weights": [
                {
                    "id": "v5/det/ch_PP-OCRv5_mobile_det.onnx",
                    "path": "models/v5/det/ch_PP-OCRv5_mobile_det.onnx",
                    "size_bytes": 4819576,
                    "sha256": DIGEST_B,
                    "license": "Apache-2.0",
                    "redistributable": True,
                    "auth_scope": "public",
                }
            ],
            "target_artifacts": [
                {
                    "os": "linux",
                    "arch": "amd64",
                    "device": "cpu",
                    "execution_mode": "uv_venv",
                    "python_version": ">=3.10",
                    "lockfile": "uv.lock",
                    "lockfile_sha256": DIGEST_A,
                    "entrypoint": ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0"],
                }
            ],
        },
    }
    parsed = ExtensionManifestV1.model_validate(uv_doc)
    assert parsed.icon == "icon.png"
    with pytest.raises(ValueError, match="uv_venv inference manifest cannot bind an OCI artifact"):
        parsed.bind_artifact(f"ghcr.io/yoao/rapidocr@sha256:{DIGEST_C}")

    # Missing lockfile_sha256 on uv_venv fails
    bad_uv = {**uv_doc, "extension": {**uv_doc["extension"], "lockfile_sha256": None}}
    with pytest.raises(ValidationError, match="lockfile_sha256"):
        ExtensionManifestV1.model_validate(bad_uv)

    # Theme with official capabilities and icon passes
    theme = ExtensionManifestV1.model_validate(
        {
            "manifest_schema": EXTENSION_MANIFEST_SCHEMA,
            "extension_point": "theme",
            "plugin_id": "yoao.theme.github",
            "version": "1.0.0",
            "publisher": "YOAO Official",
            "license": "MIT",
            "protocol_version": "yoao-theme/v1",
            "capabilities": ["theme.light", "theme.dark", "wcag-aa"],
            "icon": "icon.svg",
            "extension": {"tokens_file": "tokens.json"},
        }
    )
    assert theme.icon == "icon.svg"

    # CatalogArtifactsManifestV1 valid & negative checks
    catalog_doc = {
        "schema_version": 1,
        "plugin_id": "rapidocr",
        "version": "0.1.0",
        "python_version": ">=3.10",
        "lockfile": "uv.lock",
        "lockfile_sha256": DIGEST_A,
        "entrypoint": ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0"],
        "models": ["ocr-det", "ocr-rec", "ocr-e2e"],
        "weights": [
            {
                "id": "det.onnx",
                "path": "models/det.onnx",
                "size_bytes": 1024,
                "sha256": DIGEST_B,
                "license": "Apache-2.0",
                "redistributable": True,
                "auth_scope": "public",
            }
        ],
        "target_artifacts": [
            {
                "os": "linux",
                "arch": "amd64",
                "device": "cpu",
                "execution_mode": "container",
                "artifact": "ghcr.io/yoao-labs/plugin-rapidocr:cpu",
            },
            {
                "os": "linux",
                "arch": "amd64",
                "device": "cpu",
                "execution_mode": "uv_venv",
            },
        ],
    }
    catalog_file = tmp_path / "catalog-artifacts.json"
    catalog_file.write_text(json.dumps(catalog_doc), encoding="utf-8")
    loaded = load_catalog_artifacts_file(catalog_file)
    assert isinstance(loaded, CatalogArtifactsManifestV1)
    assert isinstance(loaded.target_artifacts[0], CatalogTargetArtifactV1)
    assert isinstance(loaded.weights[0], CatalogWeightAssetV1)

    with pytest.raises(ValidationError, match="redistributable=False"):
        validate_catalog_artifacts_dict(
            {
                **catalog_doc,
                "weights": [
                    {
                        "id": "restricted.pt",
                        "path": "models/restricted.pt",
                        "sha256": DIGEST_C,
                        "license": "unverified",
                        "redistributable": True,
                    }
                ],
            }
        )
    with pytest.raises(ValidationError, match="duplicate target_artifacts"):
        validate_catalog_artifacts_dict(
            {
                **catalog_doc,
                "target_artifacts": [
                    catalog_doc["target_artifacts"][0],
                    catalog_doc["target_artifacts"][0],
                ],
            }
        )
    with pytest.raises(ValidationError, match="canonical relative POSIX path"):
        CatalogWeightAssetV1(id="bad", path="../escape.onnx")

    # trainer_entrypoint_digest matches canonical_json_digest({"entrypoint": [...]})
    ep = ["yoao-trainer-ultralytics"]
    assert trainer_entrypoint_digest(ep) == canonical_json_digest({"entrypoint": ep})
    with pytest.raises(ValueError, match="non-empty sequence"):
        trainer_entrypoint_digest([])
    with pytest.raises(ValueError, match="non-empty sequence"):
        trainer_entrypoint_digest("yoao-trainer-ultralytics")

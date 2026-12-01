from __future__ import annotations

import json
import os
from pathlib import Path
import signal
from typing import Any

import pytest

from yoao_plugin_sdk.trainer import (
    TRAINER_PROTOCOL_VERSION,
    PreviewOutputV1,
    PreviewReportV1,
    PreviewSourceV1,
    PreviewSpecV1,
    TrainerArchitectureV1,
    TrainerCapabilitiesV1,
    TrainerPlugin,
    TrainReceiptV1,
    TrainSpecV1,
    ValidateConfigResultV1,
    ValidationIssueV1,
    build_artifact_entry,
    canonical_json_bytes,
    digest_file,
    run_trainer_cli,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64
DIGEST_D = "d" * 64
DIGEST_E = "e" * 64


class _StubPlugin:
    def __init__(self, *, mode: str = "ok") -> None:
        self.mode = mode

    def describe(self) -> TrainerCapabilitiesV1:
        return TrainerCapabilitiesV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            framework_id="stub",
            framework_version="0.1.0",
            runtime_versions={"python": "3.12"},
            supported_tasks=["detect"],
            supported_dataset_contracts=["ultralytics-bbox-1"],
            architectures=[
                TrainerArchitectureV1(id="stub-n", family="stub", tasks=["detect"])
            ],
        )

    def validate_config(self, payload: Any) -> ValidateConfigResultV1:
        if not isinstance(payload, dict) or payload.get("task") != "detect":
            return ValidateConfigResultV1(
                protocol_version=TRAINER_PROTOCOL_VERSION,
                valid=False,
                issues=[ValidationIssueV1(code="unsupported_task", field="task", message="only detect")],
            )
        return ValidateConfigResultV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            valid=True,
            schema_id="stub-v1",
            schema_digest=DIGEST_A,
            resolved_config={"task": "detect"},
            effective_values={"epochs": 1},
            origins={"epochs": "default"},
        )

    def train(
        self,
        spec: TrainSpecV1,
        output_dir: Path,
        *,
        spec_path: Path | None = None,
    ) -> TrainReceiptV1:
        if self.mode == "cancel":
            os.kill(os.getpid(), signal.SIGTERM)
        if self.mode == "fail":
            raise RuntimeError("training exploded")
        weights = output_dir / "best.pt"
        weights.write_bytes(b"stub-weights")
        return TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            artifacts=[build_artifact_entry("weights", weights)],
        )

    def preview(
        self,
        spec: PreviewSpecV1,
        output_dir: Path,
        *,
        spec_path: Path | None = None,
    ) -> PreviewReportV1:
        if self.mode == "fail":
            raise RuntimeError("preview exploded")
        out_img = output_dir / "preview-0.png"
        out_img.write_bytes(b"png-bytes")
        return PreviewReportV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            input_digest=spec.input_digest,
            policy_digest=spec.policy_digest,
            cuda_initialized=False,
            outputs=[
                PreviewOutputV1(
                    filename=out_img.name,
                    sha256=digest_file(out_img),
                    size_bytes=out_img.stat().st_size,
                    width=64,
                    height=64,
                    box_count=1,
                )
            ],
        )


def _train_spec(dataset_dir: Path) -> dict[str, Any]:
    return TrainSpecV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        run_id="run-1",
        attempt_id="attempt-1",
        framework_id="stub",
        task="detect",
        architecture_id="stub-n",
        dataset_contract="ultralytics-bbox-1",
        dataset_dir=str(dataset_dir),
        dataset_snapshot_digest=DIGEST_A,
        config_digest=DIGEST_B,
        classes_digest=DIGEST_C,
    ).model_dump(mode="json")


def _preview_spec() -> dict[str, Any]:
    return PreviewSpecV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        preview_id="prev-1",
        framework_id="stub",
        task="detect",
        architecture_id="stub-n",
        input_digest=DIGEST_E,
        config_digest=DIGEST_A,
        dataset_snapshot_digest=DIGEST_B,
        policy_digest=DIGEST_C,
        seed=42,
        epoch=1,
        count=1,
        sources=[
            PreviewSourceV1(
                task_id="task-1",
                filename="images/train/a.jpg",
                sha256=DIGEST_D,
                width=64,
                height=64,
                size_bytes=100,
                box_count=1,
            )
        ],
    ).model_dump(mode="json")


def test_trainer_cli_describe_and_validate_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin = _StubPlugin()
    assert isinstance(plugin, TrainerPlugin)

    rc = run_trainer_cli(
        plugin, prog="stub-trainer", description="Stub", argv=["describe"]
    )
    assert rc == 0
    raw = capsys.readouterr().out
    caps = TrainerCapabilitiesV1.model_validate_json(raw)
    assert raw == canonical_json_bytes(caps).decode("utf-8") + "\n"

    valid_spec = tmp_path / "valid.json"
    valid_spec.write_text(json.dumps({"task": "detect"}), encoding="utf-8")
    assert (
        run_trainer_cli(
            plugin,
            prog="stub-trainer",
            description="Stub",
            argv=["validate-config", "--spec", str(valid_spec)],
        )
        == 0
    )
    res = ValidateConfigResultV1.model_validate_json(capsys.readouterr().out)
    assert res.valid is True and res.schema_id == "stub-v1"

    bad_spec = tmp_path / "bad.json"
    bad_spec.write_text("{not-json", encoding="utf-8")
    assert (
        run_trainer_cli(
            plugin,
            prog="stub-trainer",
            description="Stub",
            argv=["validate-config", "--spec", str(bad_spec)],
        )
        == 2
    )
    assert (
        run_trainer_cli(
            plugin,
            prog="stub-trainer",
            description="Stub",
            argv=["validate-config", "--spec", str(tmp_path / "missing.json")],
        )
        == 2
    )


def test_trainer_cli_train_and_preview_exit_codes(tmp_path: Path) -> None:
    spec_path = tmp_path / "train-spec.json"
    spec_path.write_text(json.dumps(_train_spec(tmp_path / "ds")), encoding="utf-8")

    out_ok = tmp_path / "out-ok"
    assert (
        run_trainer_cli(
            _StubPlugin(mode="ok"),
            prog="stub-trainer",
            description="Stub",
            argv=["train", "--spec", str(spec_path), "--output", str(out_ok)],
        )
        == 0
    )
    assert TrainReceiptV1.model_validate_json(
        (out_ok / "result.json").read_text(encoding="utf-8")
    ).status == "succeeded"

    out_fail = tmp_path / "out-fail"
    assert (
        run_trainer_cli(
            _StubPlugin(mode="fail"),
            prog="stub-trainer",
            description="Stub",
            argv=["train", "--spec", str(spec_path), "--output", str(out_fail)],
        )
        == 1
    )
    assert TrainReceiptV1.model_validate_json(
        (out_fail / "result.json").read_text(encoding="utf-8")
    ).status == "failed"

    out_cancel = tmp_path / "out-cancel"
    assert (
        run_trainer_cli(
            _StubPlugin(mode="cancel"),
            prog="stub-trainer",
            description="Stub",
            argv=["train", "--spec", str(spec_path), "--output", str(out_cancel)],
        )
        == 130
    )
    assert TrainReceiptV1.model_validate_json(
        (out_cancel / "result.json").read_text(encoding="utf-8")
    ).status == "cancelled"

    prev_spec = tmp_path / "preview-spec.json"
    prev_spec.write_text(json.dumps(_preview_spec()), encoding="utf-8")

    # Rejects preview when supports_preview=False.
    assert (
        run_trainer_cli(
            _StubPlugin(mode="ok"),
            prog="stub-trainer",
            description="Stub",
            supports_preview=False,
            argv=["preview", "--spec", str(prev_spec), "--output", str(tmp_path / "no-prev")],
        )
        == 2
    )

    out_prev = tmp_path / "prev-ok"
    assert (
        run_trainer_cli(
            _StubPlugin(mode="ok"),
            prog="stub-trainer",
            description="Stub",
            supports_preview=True,
            argv=["preview", "--spec", str(prev_spec), "--output", str(out_prev)],
        )
        == 0
    )
    report = PreviewReportV1.model_validate_json(
        (out_prev / "report.json").read_text(encoding="utf-8")
    )
    assert report.status == "succeeded" and report.cuda_initialized is False

    out_prev_fail = tmp_path / "prev-fail"
    assert (
        run_trainer_cli(
            _StubPlugin(mode="fail"),
            prog="stub-trainer",
            description="Stub",
            supports_preview=True,
            argv=["preview", "--spec", str(prev_spec), "--output", str(out_prev_fail)],
        )
        == 1
    )
    failed_report = PreviewReportV1.model_validate_json(
        (out_prev_fail / "report.json").read_text(encoding="utf-8")
    )
    assert failed_report.status == "failed" and failed_report.failure_code == "preview_failed"

    # Dirty failure_code on preview exception is sanitized so PreviewReportV1 validates cleanly.
    from yoao_plugin_sdk.trainer import TrainerError

    class _DirtyPreviewPlugin(_StubPlugin):
        def preview(self, spec: PreviewSpecV1, output_dir: Path, *, spec_path: Path | None = None) -> PreviewReportV1:
            raise TrainerError("bad preview", failure_code="\x00dirty\ncode " + ("z" * 100))

    out_prev_dirty = tmp_path / "prev-dirty"
    assert (
        run_trainer_cli(
            _DirtyPreviewPlugin(),
            prog="stub-trainer",
            description="Stub",
            supports_preview=True,
            argv=["preview", "--spec", str(prev_spec), "--output", str(out_prev_dirty)],
        )
        == 1
    )
    dirty_report = PreviewReportV1.model_validate_json(
        (out_prev_dirty / "report.json").read_text(encoding="utf-8")
    )
    assert dirty_report.status == "failed"
    assert dirty_report.failure_code is not None
    assert len(dirty_report.failure_code) <= 64
    assert not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in dirty_report.failure_code)


def test_trainer_cli_preview_overwrites_stale_report_rejects_bool_bad_spec_and_handles_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import yoao_plugin_sdk.trainer.cli as cli_mod

    prev_spec_data = _preview_spec()
    prev_spec = tmp_path / "preview-spec.json"
    prev_spec.write_text(json.dumps(prev_spec_data), encoding="utf-8")

    # 1. Re-running preview atomically overwrites a stale report.json.
    out_stale = tmp_path / "prev-stale"
    out_stale.mkdir(parents=True, exist_ok=True)
    stale_report = PreviewReportV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        status="failed",
        input_digest=DIGEST_A,
        policy_digest=DIGEST_B,
        failure_code="stale_error",
        failure_message="from earlier run",
    )
    (out_stale / "report.json").write_text(stale_report.model_dump_json(), encoding="utf-8")

    rc_overwrite = run_trainer_cli(
        _StubPlugin(mode="ok"),
        prog="stub-trainer",
        description="Stub",
        supports_preview=True,
        argv=["preview", "--spec", str(prev_spec), "--output", str(out_stale)],
    )
    assert rc_overwrite == 0
    fresh_report = PreviewReportV1.model_validate_json(
        (out_stale / "report.json").read_text(encoding="utf-8")
    )
    assert fresh_report.status == "succeeded"
    assert fresh_report.input_digest == prev_spec_data["input_digest"]

    # 2. Returning True, False, or None is NOT mistaken for exit code 1/0; writes failed report.
    class _ReturnValuePreviewPlugin(_StubPlugin):
        def __init__(self, value: Any) -> None:
            super().__init__()
            self._value = value

        def preview(self, spec: PreviewSpecV1, output_dir: Path, *, spec_path: Path | None = None) -> Any:
            return self._value

    for bad_val in (True, False, None, "ok"):
        out_bad_ret = tmp_path / f"prev-ret-{bad_val!r}"
        capsys.readouterr()
        rc_bad = run_trainer_cli(
            _ReturnValuePreviewPlugin(bad_val),
            prog="stub-trainer",
            description="Stub",
            supports_preview=True,
            argv=["preview", "--spec", str(prev_spec), "--output", str(out_bad_ret)],
        )
        assert rc_bad == 1
        assert "invalid_preview_result" in capsys.readouterr().err
        rep_bad = PreviewReportV1.model_validate_json(
            (out_bad_ret / "report.json").read_text(encoding="utf-8")
        )
        assert rep_bad.status == "failed"
        assert rep_bad.failure_code == "invalid_preview_result"

    # Explicit int exit code (not bool) remains supported.
    assert (
        run_trainer_cli(
            _ReturnValuePreviewPlugin(0),
            prog="stub-trainer",
            description="Stub",
            supports_preview=True,
            argv=["preview", "--spec", str(prev_spec), "--output", str(tmp_path / "prev-int-0")],
        )
        == 0
    )

    # 3. Invalid PreviewSpecV1 does NOT write a fake all-zero ("0"*64) PreviewReportV1.
    bad_prev_spec = tmp_path / "bad-preview-spec.json"
    bad_prev_spec.write_text('{"protocol_version":"yoao-trainer/v1"}', encoding="utf-8")
    out_bad_spec = tmp_path / "prev-bad-spec"
    capsys.readouterr()
    rc_bad_spec = run_trainer_cli(
        _StubPlugin(mode="ok"),
        prog="stub-trainer",
        description="Stub",
        supports_preview=True,
        argv=["preview", "--spec", str(bad_prev_spec), "--output", str(out_bad_spec)],
    )
    assert rc_bad_spec == 1
    assert "invalid_spec" in capsys.readouterr().err
    assert not (out_bad_spec / "report.json").exists()

    # 4. SIGTERM during preview (with a second SIGTERM during finally) writes preview_cancelled report and exits 130.
    before_sigterm = signal.getsignal(signal.SIGTERM)
    cleanup_steps: list[str] = []

    class _CancelPreviewPlugin(_StubPlugin):
        def preview(self, spec: PreviewSpecV1, output_dir: Path, *, spec_path: Path | None = None) -> PreviewReportV1:
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                raise AssertionError("unreachable")
            finally:
                cleanup_steps.append("entered")
                os.kill(os.getpid(), signal.SIGTERM)
                cleanup_steps.append("completed")

    out_cancel = tmp_path / "prev-cancel"
    rc_cancel = run_trainer_cli(
        _CancelPreviewPlugin(),
        prog="stub-trainer",
        description="Stub",
        supports_preview=True,
        argv=["preview", "--spec", str(prev_spec), "--output", str(out_cancel)],
    )
    assert rc_cancel == 130
    assert cleanup_steps == ["entered", "completed"]
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    cancel_report = PreviewReportV1.model_validate_json(
        (out_cancel / "report.json").read_text(encoding="utf-8")
    )
    assert cancel_report.status == "failed"
    assert cancel_report.failure_code == "preview_cancelled"
    assert cancel_report.input_digest == prev_spec_data["input_digest"]
    assert cancel_report.policy_digest == prev_spec_data["policy_digest"]

    # 5. Late SIGTERM arriving during report.json write does not clobber a succeeded preview.
    real_write = cli_mod.atomic_write_json

    def _late_sigterm_write(path: Any, payload: Any, **kwargs: Any) -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        real_write(path, payload, **kwargs)

    monkeypatch.setattr(cli_mod, "atomic_write_json", _late_sigterm_write)
    out_late = tmp_path / "prev-late-sigterm"
    rc_late = run_trainer_cli(
        _StubPlugin(mode="ok"),
        prog="stub-trainer",
        description="Stub",
        supports_preview=True,
        argv=["preview", "--spec", str(prev_spec), "--output", str(out_late)],
    )
    assert rc_late == 0
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    assert (
        PreviewReportV1.model_validate_json(
            (out_late / "report.json").read_text(encoding="utf-8")
        ).status
        == "succeeded"
    )

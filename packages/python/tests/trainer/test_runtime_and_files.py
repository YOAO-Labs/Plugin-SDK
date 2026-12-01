from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import signal
import stat
import sys
import threading
import types
from typing import Any

import pytest
from pydantic import ValidationError

from yoao_plugin_sdk.trainer import (
    SUPERVISOR_OWNED_ARTIFACTS,
    TRAINER_PROTOCOL_VERSION,
    AttemptPhase,
    AttemptPhaseGuard,
    CheckpointSlotState,
    CheckpointSlotStore,
    DatasetContractError,
    EmitterState,
    EventEmitter,
    InputMismatchError,
    NativeConfigurationMismatch,
    NativeRuntimeMismatch,
    ResumeProgressGuard,
    RunPhase,
    TrainArtifactV1,
    TrainerError,
    TrainEventV1,
    TrainReceiptV1,
    TrainSpecV1,
    atomic_write_bytes,
    atomic_write_json,
    build_artifact_entry,
    classify_failure,
    digest_file,
    immutable_copy,
    load_dataset_identity,
    run_with_signal_receipt,
    sanitize_failure_message,
)
import yoao_plugin_sdk.trainer.runtime as runtime_mod

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
DIGEST_C = "c" * 64


def _sample_spec(dataset_dir: Path) -> dict[str, Any]:
    return TrainSpecV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        run_id="run-1",
        attempt_id="attempt-1",
        framework_id="demo",
        task="detect",
        architecture_id="demo-n",
        dataset_contract="ultralytics-bbox-1",
        dataset_dir=str(dataset_dir),
        dataset_snapshot_digest=DIGEST_A,
        config_digest=DIGEST_B,
        classes_digest=DIGEST_C,
        parameters={"epochs": 2},
    ).model_dump(mode="json")


def test_atomic_write_bytes_and_cleanup_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "nested" / "weights.bin"
    atomic_write_bytes(target, b"hello-weights", mode=0o600)
    assert target.read_bytes() == b"hello-weights"
    assert stat.S_IMODE(target.stat().st_mode) == 0o600

    def _boom(_src: str, _dst: Path) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", _boom)
    fail_target = tmp_path / "fail" / "weights.bin"
    with pytest.raises(OSError, match="disk full"):
        atomic_write_bytes(fail_target, b"abc")
    assert not fail_target.exists()
    assert not list(fail_target.parent.glob(".tmp-*"))


def test_immutable_copy_idempotency_conflict_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_a = tmp_path / "a.bin"
    src_a.write_bytes(b"payload-a")
    src_b = tmp_path / "b.bin"
    src_b.write_bytes(b"payload-b")
    dst = tmp_path / "out" / "best.pt"

    first = immutable_copy(src_a, dst)
    assert first["name"] == "best.pt"
    assert first["sha256"] == digest_file(src_a)
    assert first["size_bytes"] == len(b"payload-a")

    second = immutable_copy(src_a, dst)
    assert second == first

    with pytest.raises(ValueError, match="different content"):
        immutable_copy(src_b, dst)
    assert dst.read_bytes() == b"payload-a"

    def _boom(_src: str, _dst: Path) -> None:
        raise RuntimeError("publish failed")

    publish_op = "link" if (os.name == "posix" and hasattr(os, "link")) else "replace"
    monkeypatch.setattr(os, publish_op, _boom)
    dst_new = tmp_path / "out" / "other.pt"
    with pytest.raises(RuntimeError, match="publish failed"):
        immutable_copy(src_a, dst_new)
    assert not dst_new.exists()
    assert not list(dst_new.parent.glob(".tmp-*"))


def test_checkpoint_slot_store_rotation_validation_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_ext in ("", "pt", "..pt", ".pt/a", f".{'a' * 33}", ".pt;rm"):
        with pytest.raises(ValueError):
            CheckpointSlotStore(tmp_path, extension=bad_ext)
    for bad_meta in ("", "manifest.json", "result.json", "../checkpoint.json"):
        with pytest.raises(ValueError):
            CheckpointSlotStore(tmp_path, metadata_filename=bad_meta)

    store = CheckpointSlotStore(tmp_path)
    for bad_epoch in (0, -1, 10000, True, False, 1.0):
        with pytest.raises(ValueError):
            store.slot_filename(bad_epoch)  # type: ignore[arg-type]

    ep1 = store.commit_via_writer(1, lambda stream: stream.write(b"ckpt-epoch-1"))
    slot1 = tmp_path / "checkpoint-0001.pt"
    meta_path = tmp_path / "checkpoint.json"
    assert ep1["name"] == "checkpoint-0001.pt"
    assert ep1["role"] == "checkpoint"
    assert ep1["epoch"] == 1
    assert ep1["sha256"] == digest_file(slot1)
    assert ep1["size_bytes"] == len(b"ckpt-epoch-1")
    assert json.loads(meta_path.read_text(encoding="utf-8")) == ep1
    assert not (tmp_path / "checkpoint-staging.pt").exists()

    # Failing writer must retain epoch 1 and clean up staging.
    def _failing_writer(stream: Any) -> None:
        stream.write(b"partial")
        raise RuntimeError("writer crash")

    with pytest.raises(RuntimeError, match="writer crash"):
        store.commit_via_writer(2, _failing_writer)
    assert slot1.is_file()
    assert not (tmp_path / "checkpoint-0002.pt").exists()
    assert not (tmp_path / "checkpoint-staging.pt").exists()
    assert json.loads(meta_path.read_text(encoding="utf-8"))["name"] == "checkpoint-0001.pt"

    # Failing checkpoint.json update must keep epoch 1 intact and not unlink it.
    real_atomic_write_json = runtime_mod.atomic_write_json

    def _fail_meta(path: Any, payload: Any, **kwargs: Any) -> None:
        raise OSError("meta write failed")

    monkeypatch.setattr(runtime_mod, "atomic_write_json", _fail_meta)
    with pytest.raises(OSError, match="meta write failed"):
        store.commit_via_writer(2, lambda stream: stream.write(b"ckpt-epoch-2"))
    assert slot1.is_file()
    assert json.loads(meta_path.read_text(encoding="utf-8"))["name"] == "checkpoint-0001.pt"
    assert store.current is not None and store.current["name"] == "checkpoint-0001.pt"
    assert not (tmp_path / "checkpoint-staging.pt").exists()
    (tmp_path / "checkpoint-0002.pt").unlink()

    # Successful rotation updates checkpoint.json first, then unlinks slot 1.
    monkeypatch.setattr(runtime_mod, "atomic_write_json", real_atomic_write_json)
    ep2 = store.commit_via_writer(2, lambda stream: stream.write(b"ckpt-epoch-2"))
    slot2 = tmp_path / "checkpoint-0002.pt"
    assert slot2.is_file()
    assert not slot1.exists()
    assert json.loads(meta_path.read_text(encoding="utf-8")) == ep2

    # Same-epoch idempotent commit_file does not unlink its own slot.
    resume_copy = tmp_path / "resume-src.pt"
    resume_copy.write_bytes(b"ckpt-epoch-2")
    ep2_again = store.commit_file(resume_copy, 2)
    assert ep2_again == ep2
    assert slot2.is_file()


def test_event_emitter_monotonic_seq_and_helpers(tmp_path: Path) -> None:
    emitter = EventEmitter(tmp_path)
    assert emitter.path == tmp_path / "events.jsonl"

    e1 = emitter.phase("preparing")
    e2 = emitter.epoch(epoch=1, total_epochs=4, metrics={"loss": -0.0, "map50": 0.5})
    e3 = emitter.progress(progress=0.5, epoch=2, total_epochs=4, detail={"step": 10})
    e4 = emitter.checkpoint(
        epoch=1, total_epochs=4, filename="checkpoint-0001.pt", sha256=DIGEST_A
    )
    e5 = emitter.warning("slow disk", phase="training")

    with pytest.raises(ValueError):
        emitter.epoch(epoch=5, total_epochs=4, metrics={})
    e6 = emitter.phase("evaluating")

    assert [e.seq for e in (e1, e2, e3, e4, e5, e6)] == [1, 2, 3, 4, 5, 6]
    assert e2.progress == 0.25
    assert e4.detail == {"filename": "checkpoint-0001.pt", "sha256": DIGEST_A}
    assert e5.detail == {"message": "slow disk"}

    lines = emitter.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6
    parsed = [TrainEventV1.model_validate_json(line) for line in lines]
    assert [row.seq for row in parsed] == [1, 2, 3, 4, 5, 6]

    explicit = EventEmitter(tmp_path / "custom.jsonl")
    assert explicit.path == tmp_path / "custom.jsonl"
    explicit.phase("init")
    assert (tmp_path / "custom.jsonl").is_file()


def test_build_artifact_entry_rejects_supervisor_owned(tmp_path: Path) -> None:
    for owned in sorted(SUPERVISOR_OWNED_ARTIFACTS):
        path = tmp_path / owned
        path.write_text("{}", encoding="utf-8")
        with pytest.raises(NativeConfigurationMismatch) as exc_info:
            build_artifact_entry("config", path)
        assert exc_info.value.failure_code == "config_mismatch"

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights-bytes")
    entry = build_artifact_entry("weights", weights)
    assert isinstance(entry, TrainArtifactV1)
    assert entry.filename == "best.pt"
    assert entry.sha256 == digest_file(weights)
    assert entry.size_bytes == len(b"weights-bytes")


def test_error_hierarchy_classification_and_sanitization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds_err = DatasetContractError("invalid_label", "bad bbox")
    assert isinstance(ds_err, InputMismatchError)
    assert isinstance(ds_err, TrainerError)
    assert isinstance(ds_err, ValueError)
    assert ds_err.code == "invalid_label"
    assert classify_failure(ds_err) == "input_mismatch"

    rt_err = NativeRuntimeMismatch("wrong version")
    assert isinstance(rt_err, NativeConfigurationMismatch)
    assert classify_failure(rt_err) == "runtime_mismatch"
    assert classify_failure(TrainerError("custom", failure_code="my_code")) == "my_code"
    assert classify_failure(RuntimeError("boom")) == "native_exception"

    fake_cuda = types.SimpleNamespace()

    class FakeOutOfMemoryError(RuntimeError):
        pass

    fake_cuda.OutOfMemoryError = FakeOutOfMemoryError
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert classify_failure(FakeOutOfMemoryError("OOM")) == "cuda_oom"

    noisy = RuntimeError("\x00bad\n\tmessage\x7f  " + ("x" * 2500))
    sanitized = sanitize_failure_message(noisy)
    assert len(sanitized) <= 2048
    assert not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in sanitized)
    assert sanitized.startswith("bad message x")
    assert sanitize_failure_message(RuntimeError("  \n\t\x00 "), fallback="fallback msg") == "fallback msg"
    assert sanitize_failure_message(RuntimeError("")) == "RuntimeError"


def test_load_dataset_identity_sidecar(tmp_path: Path) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text("{}", encoding="utf-8")
    assert load_dataset_identity(None) == {}
    assert load_dataset_identity(spec_path) == {}

    sidecar = tmp_path / "dataset-identity.json"
    sidecar.write_text(json.dumps({"dataset_id": "d-1"}), encoding="utf-8")
    assert load_dataset_identity(spec_path) == {"dataset_id": "d-1"}

    sidecar.write_text('["not-an-object"]', encoding="utf-8")
    with pytest.raises(InputMismatchError):
        load_dataset_identity(spec_path)

    sidecar.write_text("{broken json", encoding="utf-8")
    with pytest.raises(InputMismatchError):
        load_dataset_identity(spec_path)


def test_run_with_signal_receipt_success_cancel_and_cuda_oom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_sample_spec(tmp_path / "dataset")), encoding="utf-8")

    # Happy path writes result.json when run_fn returns TrainReceiptV1.
    out_ok = tmp_path / "out-ok"
    before_sigterm = signal.getsignal(signal.SIGTERM)

    def _run_ok(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        assert sp == spec_path
        weights = output_dir / "best.pt"
        weights.write_bytes(b"ok")
        return TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            artifacts=[build_artifact_entry("weights", weights)],
        )

    assert run_with_signal_receipt(spec_path, out_ok, _run_ok) == 0
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    receipt_ok = TrainReceiptV1.model_validate_json(
        (out_ok / "result.json").read_text(encoding="utf-8")
    )
    assert receipt_ok.status == "succeeded"

    # SIGTERM cancels cleanly with exit code 130 and status="cancelled".
    out_cancel = tmp_path / "out-cancel"

    def _run_sigterm(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("unreachable")

    assert run_with_signal_receipt(spec_path, out_cancel, _run_sigterm) == 130
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    receipt_cancel = TrainReceiptV1.model_validate_json(
        (out_cancel / "result.json").read_text(encoding="utf-8")
    )
    assert receipt_cancel.status == "cancelled"

    # Simulated torch.cuda.OutOfMemoryError via sys.modules yields failure_code="cuda_oom".
    class FakeOOM(RuntimeError):
        pass

    monkeypatch.setitem(
        sys.modules,
        "torch",
        types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=FakeOOM)),
    )
    out_oom = tmp_path / "out-oom"

    def _run_oom(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        raise FakeOOM("CUDA out of memory\nallocated 24GiB")

    assert run_with_signal_receipt(spec_path, out_oom, _run_oom) == 1
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    receipt_oom = TrainReceiptV1.model_validate_json(
        (out_oom / "result.json").read_text(encoding="utf-8")
    )
    assert receipt_oom.status == "failed"
    assert receipt_oom.failure_code == "cuda_oom"
    assert receipt_oom.failure_message == "CUDA out of memory allocated 24GiB"


def test_immutable_copy_rejects_symlinks_non_files_and_missing_source(tmp_path: Path) -> None:
    src = tmp_path / "src.bin"
    src.write_bytes(b"payload")

    # Live symlink destination rejected even when target content matches.
    target_real = tmp_path / "real.bin"
    target_real.write_bytes(b"payload")
    live_link = tmp_path / "out" / "live.pt"
    live_link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target_real, live_link)
    with pytest.raises(ValueError, match="symlink"):
        immutable_copy(src, live_link)

    # Dangling symlink destination rejected before exists().
    dangling_link = tmp_path / "out" / "dangling.pt"
    os.symlink(tmp_path / "does-not-exist.bin", dangling_link)
    with pytest.raises(ValueError, match="symlink"):
        immutable_copy(src, dangling_link)

    # Non-regular file (directory) destination rejected.
    dir_dst = tmp_path / "out" / "dir.pt"
    dir_dst.mkdir()
    with pytest.raises(ValueError, match="regular file"):
        immutable_copy(src, dir_dst)

    # Missing source fails before creating a temp file in destination directory.
    clean_dir = tmp_path / "clean-out"
    with pytest.raises(FileNotFoundError):
        immutable_copy(tmp_path / "missing.bin", clean_dir / "best.pt")
    assert not list(clean_dir.glob(".tmp-*"))


def test_atomic_writers_handle_ebadf_after_fdopen_and_unlink_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fdopen = os.fdopen

    def _fdopen_close_then_interrupt(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        # Simulate ownership transfer closing fd right before an async KeyboardInterrupt.
        stream = real_fdopen(fd, mode, *args, **kwargs)
        stream.close()
        raise KeyboardInterrupt("async cancel right after fdopen")

    monkeypatch.setattr(os, "fdopen", _fdopen_close_then_interrupt)

    bytes_dir = tmp_path / "bytes-case"
    with pytest.raises(KeyboardInterrupt, match="async cancel"):
        atomic_write_bytes(bytes_dir / "a.bin", b"abc")
    assert not list(bytes_dir.glob(".tmp-*"))

    json_dir = tmp_path / "json-case"
    with pytest.raises(KeyboardInterrupt, match="async cancel"):
        atomic_write_json(json_dir / "a.json", {"ok": True})
    assert not list(json_dir.glob(".tmp-*"))

    src = tmp_path / "copy-src.bin"
    src.write_bytes(b"copy-data")
    copy_dir = tmp_path / "copy-case"
    with pytest.raises(KeyboardInterrupt, match="async cancel"):
        immutable_copy(src, copy_dir / "a.bin")
    assert not list(copy_dir.glob(".tmp-*"))


def test_event_emitter_epoch_zero_total_raises_validation_error(tmp_path: Path) -> None:
    emitter = EventEmitter(tmp_path)
    with pytest.raises(ValidationError):
        emitter.epoch(epoch=0, total_epochs=0, metrics={})
    with pytest.raises(ValidationError):
        emitter.epoch(epoch=1, total_epochs=-2, metrics={})
    assert emitter.seq == 0
    assert not emitter.path.exists()


def test_classify_failure_sanitizes_untrusted_failure_code(tmp_path: Path) -> None:
    dirty = TrainerError("boom", failure_code="  \x00bad\ncode\t\x7f" + ("x" * 100))
    code = classify_failure(dirty)
    assert len(code) <= 64
    assert code == code.strip()
    assert not any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in code)

    # Trailing space at index 64 must be stripped cleanly.
    boundary = TrainerError("boom", failure_code=("a" * 63) + " bcd")
    assert classify_failure(boundary) == "a" * 63

    # Control-only or whitespace-only falls back to native_exception.
    assert classify_failure(TrainerError("boom", failure_code=" \x00\n\t\x7f ")) == "native_exception"

    # End-to-end: run_with_signal_receipt persists valid TrainReceiptV1 without ValidationError.
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_sample_spec(tmp_path / "dataset")), encoding="utf-8")
    out_dir = tmp_path / "out-dirty-code"

    def _run_dirty(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        raise dirty

    assert run_with_signal_receipt(spec_path, out_dir, _run_dirty) == 1
    receipt = TrainReceiptV1.model_validate_json((out_dir / "result.json").read_text(encoding="utf-8"))
    assert receipt.status == "failed"
    assert receipt.failure_code == code


def test_run_with_signal_receipt_reentrant_sigterm_stale_receipt_and_partial_signal_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_sample_spec(tmp_path / "dataset")), encoding="utf-8")
    before_sigterm = signal.getsignal(signal.SIGTERM)
    before_sigint = signal.getsignal(signal.SIGINT)

    # 1. Stale result.json is overwritten when run_fn returns a fresh TrainReceiptV1.
    out_stale = tmp_path / "out-stale"
    out_stale.mkdir(parents=True, exist_ok=True)
    stale_receipt = TrainReceiptV1(
        protocol_version=TRAINER_PROTOCOL_VERSION,
        status="failed",
        failure_code="stale_error",
        failure_message="from earlier run",
    )
    atomic_write_json(out_stale / "result.json", stale_receipt)

    def _run_fresh(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        return TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            artifacts=[],
        )

    assert run_with_signal_receipt(spec_path, out_stale, _run_fresh) == 0
    fresh_written = TrainReceiptV1.model_validate_json(
        (out_stale / "result.json").read_text(encoding="utf-8")
    )
    assert fresh_written.status == "succeeded"

    # 2. Re-entrant SIGTERM during terminal receipt write does not abort persistence.
    real_atomic_write_json = runtime_mod.atomic_write_json
    sent_reentrant = {"count": 0}

    def _reentrant_write(path: Any, payload: Any, **kwargs: Any) -> None:
        sent_reentrant["count"] += 1
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
        real_atomic_write_json(path, payload, **kwargs)

    monkeypatch.setattr(runtime_mod, "atomic_write_json", _reentrant_write)

    out_cancel = tmp_path / "out-reentrant-cancel"

    def _run_cancel(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("unreachable")

    assert run_with_signal_receipt(spec_path, out_cancel, _run_cancel) == 130
    assert sent_reentrant["count"] == 1
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    assert signal.getsignal(signal.SIGINT) is before_sigint
    assert (
        TrainReceiptV1.model_validate_json(
            (out_cancel / "result.json").read_text(encoding="utf-8")
        ).status
        == "cancelled"
    )

    out_fail = tmp_path / "out-reentrant-fail"

    def _run_fail(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        raise RuntimeError("boom during train")

    assert run_with_signal_receipt(spec_path, out_fail, _run_fail) == 1
    assert sent_reentrant["count"] == 2
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    assert signal.getsignal(signal.SIGINT) is before_sigint
    assert (
        TrainReceiptV1.model_validate_json(
            (out_fail / "result.json").read_text(encoding="utf-8")
        ).status
        == "failed"
    )

    monkeypatch.setattr(runtime_mod, "atomic_write_json", real_atomic_write_json)

    # 3. Failed signal.signal install does not record previous handler for cleanup.
    real_signal = signal.signal
    calls: list[int] = []

    def _reject_sigint(signum: int, handler: Any) -> Any:
        calls.append(signum)
        if signum == signal.SIGINT:
            raise ValueError("not main thread")
        return real_signal(signum, handler)

    monkeypatch.setattr(signal, "signal", _reject_sigint)
    out_partial = tmp_path / "out-partial-sig"
    assert run_with_signal_receipt(spec_path, out_partial, _run_fresh) == 0
    # SIGINT was attempted once during install and never touched again;
    # SIGTERM was installed, ignored before receipt persistence, and restored in finally.
    assert calls.count(signal.SIGINT) == 1
    assert calls.count(signal.SIGTERM) == 3
    assert signal.getsignal(signal.SIGTERM) is before_sigterm


def test_run_with_signal_receipt_shields_sigterm_during_success_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_sample_spec(tmp_path / "dataset")), encoding="utf-8")
    out_dir = tmp_path / "out-shield-success"
    before_sigterm = signal.getsignal(signal.SIGTERM)
    before_sigint = signal.getsignal(signal.SIGINT)

    real_atomic_write_json = runtime_mod.atomic_write_json
    injected = {"count": 0}

    def _inject_during_write(path: Any, payload: Any, **kwargs: Any) -> None:
        injected["count"] += 1
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
        real_atomic_write_json(path, payload, **kwargs)

    monkeypatch.setattr(runtime_mod, "atomic_write_json", _inject_during_write)

    def _run_ok(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        weights = output_dir / "best.pt"
        weights.write_bytes(b"final-weights")
        return TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            artifacts=[build_artifact_entry("weights", weights)],
        )

    assert run_with_signal_receipt(spec_path, out_dir, _run_ok) == 0
    assert injected["count"] == 1
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    assert signal.getsignal(signal.SIGINT) is before_sigint
    receipt = TrainReceiptV1.model_validate_json(
        (out_dir / "result.json").read_text(encoding="utf-8")
    )
    assert receipt.status == "succeeded"
    assert len(receipt.artifacts) == 1 and receipt.artifacts[0].filename == "best.pt"


def test_run_with_signal_receipt_double_sigterm_preserves_plugin_finally_cleanup(
    tmp_path: Path,
) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_sample_spec(tmp_path / "dataset")), encoding="utf-8")
    out_dir = tmp_path / "out-double-sigterm"
    before_sigterm = signal.getsignal(signal.SIGTERM)
    before_sigint = signal.getsignal(signal.SIGINT)
    cleanup_steps: list[str] = []

    def _run_with_cleanup(spec: TrainSpecV1, output_dir: Path, sp: Path) -> TrainReceiptV1:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            raise AssertionError("unreachable")
        finally:
            cleanup_steps.append("entered")
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGINT)
            cleanup_steps.append("completed")

    assert run_with_signal_receipt(spec_path, out_dir, _run_with_cleanup) == 130
    assert cleanup_steps == ["entered", "completed"]
    assert signal.getsignal(signal.SIGTERM) is before_sigterm
    assert signal.getsignal(signal.SIGINT) is before_sigint
    receipt = TrainReceiptV1.model_validate_json(
        (out_dir / "result.json").read_text(encoding="utf-8")
    )
    assert receipt.status == "cancelled"


def test_run_with_signal_receipt_rejects_non_receipt_and_logs_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_sample_spec(tmp_path / "dataset")), encoding="utf-8")

    for bad_return in (None, 0, True, {"status": "succeeded"}):
        out_dir = tmp_path / f"out-bad-{type(bad_return).__name__}"
        capsys.readouterr()
        rc = run_with_signal_receipt(
            spec_path,
            out_dir,
            lambda _s, _o, _sp, val=bad_return: val,  # type: ignore[arg-type,return-value]
        )
        assert rc == 1
        err = capsys.readouterr().err
        assert "invalid_receipt" in err
        receipt = TrainReceiptV1.model_validate_json(
            (out_dir / "result.json").read_text(encoding="utf-8")
        )
        assert receipt.status == "failed"
        assert receipt.failure_code == "invalid_receipt"

    def _boom_write(path: Any, payload: Any, **kwargs: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(runtime_mod, "atomic_write_json", _boom_write)
    capsys.readouterr()
    rc_write_fail = run_with_signal_receipt(
        spec_path,
        tmp_path / "out-write-fail",
        lambda _s, _o, _sp: TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="succeeded",
            artifacts=[],
        ),
    )
    assert rc_write_fail == 1
    assert "disk full" in capsys.readouterr().err


def test_event_emitter_disk_recovery_corruption_concurrency_and_seal(tmp_path: Path) -> None:
    emitter1 = EventEmitter(tmp_path)
    assert emitter1.state is EmitterState.OPEN
    assert emitter1.sealed is False
    emitter1.phase("preparing")
    emitter1.epoch(epoch=1, total_epochs=3, metrics={"loss": 0.5})
    emitter1.checkpoint(epoch=1, total_epochs=3, filename="checkpoint-0001.pt", sha256=DIGEST_A)
    assert emitter1.seq == 3

    # Re-instantiating on the same directory continues strictly monotonically from seq=3.
    emitter2 = EventEmitter(tmp_path)
    assert emitter2.seq == 3
    e4 = emitter2.epoch(epoch=2, total_epochs=3, metrics={"loss": 0.3})
    assert e4.seq == 4
    lines = emitter2.path.read_text(encoding="utf-8").splitlines()
    assert [TrainEventV1.model_validate_json(line).seq for line in lines] == [1, 2, 3, 4]

    # Sealing blocks all subsequent events.
    emitter2.seal()
    assert emitter2.state is EmitterState.SEALED
    assert emitter2.sealed is True
    with pytest.raises(RuntimeError, match="sealed"):
        emitter2.phase("evaluating")
    assert emitter2.seq == 4
    assert len(emitter2.path.read_text(encoding="utf-8").splitlines()) == 4

    # Corrupted / truncated trailing line or missing trailing newline fails fast on init.
    corrupt_path = tmp_path / "corrupt.jsonl"
    corrupt_path.write_text(lines[0] + '\n{"seq":2,"kind":"epoc\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        EventEmitter(corrupt_path)

    unterminated_path = tmp_path / "unterminated.jsonl"
    unterminated_path.write_text(lines[0], encoding="utf-8")
    with pytest.raises(ValueError, match="trailing newline"):
        EventEmitter(unterminated_path)

    trailing_blank = tmp_path / "blank-tail.jsonl"
    trailing_blank.write_text(lines[0] + "\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted"):
        EventEmitter(trailing_blank)

    # Concurrent multi-thread emission stays strictly monotonic with zero corrupted lines.
    concurrent_dir = tmp_path / "concurrent-events"
    concurrent_emitter = EventEmitter(concurrent_dir)
    worker_count = 4
    per_worker = 10
    barrier = threading.Barrier(worker_count)
    errors: list[BaseException] = []

    def _emit_worker(worker_idx: int) -> None:
        try:
            barrier.wait()
            for step in range(per_worker):
                concurrent_emitter.progress(
                    progress=float(step + 1) / float(per_worker),
                    detail={"worker": worker_idx, "step": step},
                )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_emit_worker, args=(i,)) for i in range(worker_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert concurrent_emitter.seq == worker_count * per_worker
    all_events = [
        TrainEventV1.model_validate_json(line)
        for line in concurrent_emitter.path.read_text(encoding="utf-8").splitlines()
    ]
    assert [ev.seq for ev in all_events] == list(range(1, worker_count * per_worker + 1))


def test_checkpoint_slot_store_crash_recovery_orphan_cleanup_and_monotonic_epoch(
    tmp_path: Path,
) -> None:
    # 1. Crash on epoch 1 before checkpoint.json is written leaves orphan checkpoint-0001.pt and .tmp-ckpt-*.
    first_dir = tmp_path / "crash-ep1"
    first_dir.mkdir()
    (first_dir / "checkpoint-0001.pt").write_bytes(b"uncommitted-ep1")
    (first_dir / "checkpoint-staging.pt").write_bytes(b"legacy-staging")
    (first_dir / ".tmp-ckpt-abandoned").write_bytes(b"sigkill-temp")
    recovered_empty = CheckpointSlotStore(first_dir)
    assert recovered_empty.state is None
    assert not (first_dir / "checkpoint-0001.pt").exists()
    assert not (first_dir / "checkpoint-staging.pt").exists()
    assert not (first_dir / ".tmp-ckpt-abandoned").exists()
    ep1_new = recovered_empty.commit_via_writer(1, lambda s: s.write(b"fresh-ep1"))
    assert ep1_new["epoch"] == 1
    assert (first_dir / "checkpoint-0001.pt").read_bytes() == b"fresh-ep1"

    # 2. Crash between Step 1 & 2 on epoch 2 leaves uncommitted checkpoint-0002.pt while checkpoint.json points to epoch 1.
    run_dir = tmp_path / "crash-ep2"
    store1 = CheckpointSlotStore(run_dir)
    rec1 = store1.commit_via_writer(1, lambda s: s.write(b"committed-ep1"))
    assert isinstance(store1.state, CheckpointSlotState)
    assert store1.state.epoch == 1
    (run_dir / "checkpoint-0002.pt").write_bytes(b"stale-uncommitted-ep2")

    store2 = CheckpointSlotStore(run_dir)
    assert store2.state == CheckpointSlotState(
        name=rec1["name"],
        sha256=rec1["sha256"],
        size_bytes=rec1["size_bytes"],
        epoch=1,
    )
    assert not (run_dir / "checkpoint-0002.pt").exists()
    assert (run_dir / "checkpoint-0001.pt").is_file()

    # Re-running epoch 2 with seekable writer succeeds with accurate SHA-256 and no staging file.
    def _seekable_writer(stream: Any) -> None:
        stream.write(b"XXXX-ep2")
        stream.seek(0)
        stream.write(b"GOOD")

    rec2 = store2.commit_via_writer(2, _seekable_writer)
    assert rec2["epoch"] == 2
    assert (run_dir / "checkpoint-0002.pt").read_bytes() == b"GOOD-ep2"
    assert rec2["sha256"] == digest_file(run_dir / "checkpoint-0002.pt")
    assert not (run_dir / "checkpoint-0001.pt").exists()
    assert not (run_dir / "checkpoint-staging.pt").exists()
    assert not list(run_dir.glob(".tmp-ckpt-*"))

    # 3. Monotonic epoch guard rejects regression 2 -> 1 without invoking write_fn.
    called = False

    def _should_not_run(stream: Any) -> None:
        nonlocal called
        called = True
        stream.write(b"nope")

    with pytest.raises(ValueError, match="regress"):
        store2.commit_via_writer(1, _should_not_run)
    assert called is False
    src_old = tmp_path / "old.pt"
    src_old.write_bytes(b"old")
    with pytest.raises(ValueError, match="regress"):
        store2.commit_file(src_old, 1)

    # Same-epoch identical bytes is idempotent; different bytes is rejected.
    assert store2.commit_via_writer(2, lambda s: s.write(b"GOOD-ep2")) == rec2
    with pytest.raises(ValueError, match="different content"):
        store2.commit_via_writer(2, lambda s: s.write(b"DIFFERENT-ep2"))
    assert (run_dir / "checkpoint-0002.pt").read_bytes() == b"GOOD-ep2"
    assert not list(run_dir.glob(".tmp-ckpt-*"))


def test_immutable_copy_concurrent_threads_and_hardlink_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Concurrent threads writing DIFFERENT content: exactly one wins, others rejected, no overwrite.
    dst_conflict = tmp_path / "concurrent-conflict" / "artifact.pt"
    sources = []
    for idx in range(6):
        src = tmp_path / f"src-{idx}.bin"
        src.write_bytes(f"payload-{idx}".encode("utf-8"))
        sources.append(src)

    barrier = threading.Barrier(len(sources))
    successes: list[dict[str, Any]] = []
    conflicts: list[ValueError] = []
    lock = threading.Lock()

    def _race_copy(src: Path) -> None:
        barrier.wait()
        try:
            info = immutable_copy(src, dst_conflict)
            with lock:
                successes.append(info)
        except ValueError as exc:
            with lock:
                conflicts.append(exc)

    threads = [threading.Thread(target=_race_copy, args=(src,)) for src in sources]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(successes) == 1
    assert len(conflicts) == len(sources) - 1
    assert all("different content" in str(exc) for exc in conflicts)
    assert digest_file(dst_conflict) == successes[0]["sha256"]
    assert not list(dst_conflict.parent.glob(".tmp-*"))

    # 2. Concurrent threads writing IDENTICAL content: all succeed idempotently.
    dst_same = tmp_path / "concurrent-same" / "artifact.pt"
    same_barrier = threading.Barrier(6)
    same_results: list[dict[str, Any]] = []
    same_errors: list[BaseException] = []

    def _same_copy() -> None:
        same_barrier.wait()
        try:
            info = immutable_copy(sources[0], dst_same)
            with lock:
                same_results.append(info)
        except BaseException as exc:
            with lock:
                same_errors.append(exc)

    same_threads = [threading.Thread(target=_same_copy) for _ in range(6)]
    for t in same_threads:
        t.start()
    for t in same_threads:
        t.join()
    assert not same_errors
    assert len(same_results) == 6
    assert all(item == same_results[0] for item in same_results)
    assert not list(dst_same.parent.glob(".tmp-*"))

    # 3. Hardlink-unsupported filesystem fallback (EOPNOTSUPP) still publishes and rejects conflict.
    def _no_hardlink(_src: str, _dst: Path) -> None:
        raise OSError(errno.EOPNOTSUPP, "Operation not supported")

    if hasattr(os, "link"):
        monkeypatch.setattr(os, "link", _no_hardlink)
    dst_fb = tmp_path / "fallback" / "artifact.pt"
    fb_info = immutable_copy(sources[0], dst_fb)
    assert fb_info["sha256"] == digest_file(sources[0])
    with pytest.raises(ValueError, match="different content"):
        immutable_copy(sources[1], dst_fb)
    assert dst_fb.read_bytes() == b"payload-0"


def test_attempt_phase_guard_and_resume_progress_guard(tmp_path: Path) -> None:
    assert RunPhase.INIT.value == "init"
    assert RunPhase.TERMINAL.value == "terminal"

    phase_guard = AttemptPhaseGuard()
    assert phase_guard.phase is AttemptPhase.PREPARING
    assert not phase_guard.is_terminal

    with pytest.raises(ValueError, match="Illegal attempt phase transition"):
        phase_guard.transition(AttemptPhase.FINAL_EVALUATING)

    phase_guard.transition(AttemptPhase.TRAINING)
    with phase_guard.epoch_evaluation():
        assert phase_guard.is_epoch_evaluating is True
        assert phase_guard.is_final_evaluating is False
        phase_guard.require(AttemptPhase.EPOCH_EVALUATING)
    assert phase_guard.phase is AttemptPhase.TRAINING

    with phase_guard.final_evaluation():
        assert phase_guard.is_final_evaluating is True
        assert phase_guard.is_epoch_evaluating is False
        with pytest.raises(ValueError, match="Illegal attempt phase transition"):
            phase_guard.transition(AttemptPhase.TRAINING)
        with pytest.raises(ValueError, match="Illegal attempt phase transition"):
            phase_guard.transition(AttemptPhase.EPOCH_EVALUATING)

    phase_guard.transition(AttemptPhase.EXPORTING)
    phase_guard.transition(AttemptPhase.COMPLETED)
    assert phase_guard.is_terminal is True
    with pytest.raises(ValueError, match="Illegal attempt phase transition"):
        phase_guard.transition(AttemptPhase.FAILED)

    # ResumeProgressGuard distinguishes resumed_checkpoint vs latest_new_checkpoint and blocks 0-epoch success.
    old_ckpt = tmp_path / "resumed-checkpoint-0005.pt"
    old_ckpt.write_bytes(b"old")
    progress = ResumeProgressGuard(resumed_checkpoint=old_ckpt, resumed_epoch=5)
    assert progress.resumed_checkpoint == old_ckpt
    assert progress.resumed_epoch == 5
    assert progress.latest_new_checkpoint is None
    assert progress.has_new_progress is False

    with pytest.raises(NativeRuntimeMismatch, match="0 new epochs"):
        progress.require_new_progress()

    with pytest.raises(ValueError, match="resumed_epoch"):
        progress.record_epoch(5)
    with pytest.raises(ValueError, match="alias resumed_checkpoint"):
        progress.record_new_checkpoint(old_ckpt)
    with pytest.raises(ValueError, match="resumed_epoch"):
        progress.record_new_checkpoint({"name": "checkpoint-0005.pt", "epoch": 5})

    progress.record_epoch(6)
    assert progress.has_new_progress is True
    assert progress.completed_new_epochs == 1
    assert progress.latest_new_epoch == 6
    progress.require_new_progress()
    with pytest.raises(NativeRuntimeMismatch, match="without committing a new checkpoint"):
        progress.require_new_progress(require_checkpoint=True)
    with pytest.raises(ValueError, match="advance past"):
        progress.record_epoch(6)

    progress.record_new_checkpoint({"name": "checkpoint-0006.pt", "epoch": 6})
    progress.require_new_progress(require_checkpoint=True)
    snap = progress.latest_new_checkpoint
    assert isinstance(snap, dict) and snap["name"] == "checkpoint-0006.pt"
    snap["name"] = "tampered"
    assert progress.latest_new_checkpoint == {"name": "checkpoint-0006.pt", "epoch": 6}

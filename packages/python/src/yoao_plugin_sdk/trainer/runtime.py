"""Trainer runtime helpers: event streaming, checkpoint slots, artifacts, and signals."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
from typing import Any, BinaryIO, Callable, Literal

from yoao_plugin_sdk.trainer.errors import (
    InputMismatchError,
    NativeConfigurationMismatch,
    NativeRuntimeMismatch,
    classify_failure,
    sanitize_failure_message,
)
from yoao_plugin_sdk.trainer.files import (
    ImmutableArtifactInfo,
    _atomic_temp_file,
    _publish_immutable_temp,
    atomic_write_json,
    digest_file,
    immutable_copy,
)
from yoao_plugin_sdk.trainer.protocol import (
    SHA256_PATTERN,
    TRAINER_PROTOCOL_VERSION,
    TrainArtifactV1,
    TrainEventV1,
    TrainReceiptV1,
    TrainSpecV1,
    write_event_jsonl,
)

SUPERVISOR_OWNED_ARTIFACTS = frozenset(
    {"manifest.json", "train.log", "observability.json", "config.json", "result.json"}
)

_CHECKPOINT_EXT_RE = re.compile(r"^\.[a-zA-Z0-9_-]{1,32}$")
_SHA256_RE = re.compile(SHA256_PATTERN)


class _CancelledTraining(BaseException):
    """Internal signal cancellation carrier not caught by except Exception."""


class RunPhase(str, Enum):
    """Explicit signal lifecycle phase for CLI training and preview entrypoints."""

    INIT = "init"
    RUNNING = "running"
    FINALIZING = "finalizing"
    TERMINAL = "terminal"


class EmitterState(str, Enum):
    """Lifecycle state for EventEmitter."""

    OPEN = "open"
    SEALED = "sealed"


class AttemptPhase(str, Enum):
    """Reusable training attempt phase distinguishing epoch vs final evaluation."""

    PREPARING = "preparing"
    TRAINING = "training"
    EPOCH_EVALUATING = "epoch_evaluating"
    FINAL_EVALUATING = "final_evaluating"
    EXPORTING = "exporting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_TERMINAL_ATTEMPT_PHASES = frozenset(
    {AttemptPhase.COMPLETED, AttemptPhase.FAILED, AttemptPhase.CANCELLED}
)


class AttemptPhaseGuard:
    """Explicit phase guard for training plugins separating epoch and final evaluation."""

    TRANSITIONS: dict[AttemptPhase, frozenset[AttemptPhase]] = {
        AttemptPhase.PREPARING: frozenset(
            {AttemptPhase.TRAINING, AttemptPhase.FAILED, AttemptPhase.CANCELLED}
        ),
        AttemptPhase.TRAINING: frozenset(
            {
                AttemptPhase.EPOCH_EVALUATING,
                AttemptPhase.FINAL_EVALUATING,
                AttemptPhase.EXPORTING,
                AttemptPhase.COMPLETED,
                AttemptPhase.FAILED,
                AttemptPhase.CANCELLED,
            }
        ),
        AttemptPhase.EPOCH_EVALUATING: frozenset(
            {
                AttemptPhase.TRAINING,
                AttemptPhase.FINAL_EVALUATING,
                AttemptPhase.EXPORTING,
                AttemptPhase.COMPLETED,
                AttemptPhase.FAILED,
                AttemptPhase.CANCELLED,
            }
        ),
        AttemptPhase.FINAL_EVALUATING: frozenset(
            {
                AttemptPhase.EXPORTING,
                AttemptPhase.COMPLETED,
                AttemptPhase.FAILED,
                AttemptPhase.CANCELLED,
            }
        ),
        AttemptPhase.EXPORTING: frozenset(
            {AttemptPhase.COMPLETED, AttemptPhase.FAILED, AttemptPhase.CANCELLED}
        ),
        AttemptPhase.COMPLETED: frozenset(),
        AttemptPhase.FAILED: frozenset(),
        AttemptPhase.CANCELLED: frozenset(),
    }

    def __init__(self, initial: AttemptPhase = AttemptPhase.PREPARING) -> None:
        if not isinstance(initial, AttemptPhase):
            raise ValueError(f"Invalid initial attempt phase: {initial!r}")
        self._phase = initial

    @property
    def phase(self) -> AttemptPhase:
        return self._phase

    @property
    def is_terminal(self) -> bool:
        return self._phase in _TERMINAL_ATTEMPT_PHASES

    @property
    def is_epoch_evaluating(self) -> bool:
        return self._phase is AttemptPhase.EPOCH_EVALUATING

    @property
    def is_final_evaluating(self) -> bool:
        return self._phase is AttemptPhase.FINAL_EVALUATING

    def transition(self, target: AttemptPhase) -> AttemptPhase:
        if not isinstance(target, AttemptPhase):
            raise ValueError(f"Invalid target attempt phase: {target!r}")
        allowed = self.TRANSITIONS[self._phase]
        if target not in allowed:
            raise ValueError(
                f"Illegal attempt phase transition: {self._phase.value} -> {target.value}"
            )
        self._phase = target
        return self._phase

    def require(self, *allowed: AttemptPhase) -> AttemptPhase:
        if self._phase not in allowed:
            names = ", ".join(phase.value for phase in allowed)
            raise ValueError(
                f"Attempt phase must be one of ({names}), got {self._phase.value}"
            )
        return self._phase

    @contextmanager
    def epoch_evaluation(self) -> Iterator[None]:
        self.transition(AttemptPhase.EPOCH_EVALUATING)
        yield
        if self._phase is AttemptPhase.EPOCH_EVALUATING:
            self.transition(AttemptPhase.TRAINING)

    @contextmanager
    def final_evaluation(self) -> Iterator[None]:
        self.transition(AttemptPhase.FINAL_EVALUATING)
        yield


class ResumeProgressGuard:
    """Separates pre-resume historical checkpoints from new attempt progress."""

    def __init__(
        self,
        *,
        resumed_checkpoint: str | Path | None = None,
        resumed_epoch: int = 0,
    ) -> None:
        if type(resumed_epoch) is not int or resumed_epoch < 0:
            raise ValueError("resumed_epoch must be a non-negative integer")
        self._resumed_checkpoint: Path | None = (
            Path(resumed_checkpoint) if resumed_checkpoint is not None else None
        )
        self._resumed_epoch = resumed_epoch
        self._latest_new_checkpoint: dict[str, Any] | Path | None = None
        self._completed_new_epochs = 0
        self._latest_new_epoch: int | None = None

    @property
    def resumed_checkpoint(self) -> Path | None:
        return self._resumed_checkpoint

    @property
    def resumed_epoch(self) -> int:
        return self._resumed_epoch

    @property
    def latest_new_checkpoint(self) -> dict[str, Any] | Path | None:
        if isinstance(self._latest_new_checkpoint, dict):
            return dict(self._latest_new_checkpoint)
        return self._latest_new_checkpoint

    @property
    def completed_new_epochs(self) -> int:
        return self._completed_new_epochs

    @property
    def latest_new_epoch(self) -> int | None:
        return self._latest_new_epoch

    @property
    def has_new_progress(self) -> bool:
        return self._completed_new_epochs > 0

    def record_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 1:
            raise ValueError("Completed epoch must be a positive integer")
        if epoch <= self._resumed_epoch:
            raise ValueError(
                f"Completed epoch {epoch} must exceed resumed_epoch {self._resumed_epoch}"
            )
        if self._latest_new_epoch is not None and epoch <= self._latest_new_epoch:
            raise ValueError(
                f"Completed epoch {epoch} must advance past previous epoch {self._latest_new_epoch}"
            )
        self._completed_new_epochs += 1
        self._latest_new_epoch = epoch

    def record_new_checkpoint(
        self,
        checkpoint: dict[str, Any] | str | Path,
        *,
        epoch: int | None = None,
    ) -> None:
        if epoch is not None:
            if type(epoch) is not int or epoch < 1:
                raise ValueError("Checkpoint epoch must be a positive integer")
            if epoch <= self._resumed_epoch:
                raise ValueError(
                    f"Checkpoint epoch {epoch} must exceed resumed_epoch {self._resumed_epoch}"
                )
        if isinstance(checkpoint, (str, Path)):
            ckpt_path = Path(checkpoint)
            if (
                self._resumed_checkpoint is not None
                and ckpt_path.resolve() == self._resumed_checkpoint.resolve()
            ):
                raise ValueError("New checkpoint must not alias resumed_checkpoint")
            self._latest_new_checkpoint = ckpt_path
        elif isinstance(checkpoint, dict):
            record_epoch = checkpoint.get("epoch")
            if record_epoch is not None:
                if type(record_epoch) is not int or record_epoch <= self._resumed_epoch:
                    raise ValueError(
                        f"Checkpoint record epoch {record_epoch!r} must exceed resumed_epoch {self._resumed_epoch}"
                    )
            self._latest_new_checkpoint = dict(checkpoint)
        else:
            raise TypeError("checkpoint must be a Path, str, or checkpoint record dict")

    def require_new_progress(self, *, require_checkpoint: bool = False) -> None:
        if self._completed_new_epochs <= 0:
            raise NativeRuntimeMismatch(
                "Training completed 0 new epochs in this attempt"
            )
        if require_checkpoint and self._latest_new_checkpoint is None:
            raise NativeRuntimeMismatch(
                "Training completed without committing a new checkpoint in this attempt"
            )


def _read_last_jsonl_line(path: Path) -> str | None:
    """Read the last line from a JSONL file; returns None if empty, raises on corruption."""
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        if size == 0:
            return None
        end = size
        stream.seek(end - 1)
        if stream.read(1) != b"\n":
            raise ValueError(
                f"Corrupted events log {path}: last line is missing trailing newline"
            )
        end -= 1
        if end == 0:
            raise ValueError(f"Corrupted events log {path}: empty trailing line")
        pos = end
        chunks: list[bytes] = []
        while pos > 0:
            read_size = min(4096, pos)
            pos -= read_size
            stream.seek(pos)
            chunk = stream.read(read_size)
            nl_index = chunk.rfind(b"\n")
            if nl_index != -1:
                chunks.append(chunk[nl_index + 1 :])
                break
            chunks.append(chunk)
        raw_line = b"".join(reversed(chunks))
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        if not raw_line or not raw_line.strip():
            raise ValueError(f"Corrupted events log {path}: empty trailing line")
        try:
            return raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Corrupted events log {path}: invalid UTF-8: {exc}") from exc


class EventEmitter:
    """Emits strictly monotonic TrainEventV1 JSONL lines with disk recovery and sealing."""

    def __init__(self, output_dir_or_path: str | Path) -> None:
        target = Path(output_dir_or_path)
        if target.suffix == ".jsonl" or (target.exists() and target.is_file()):
            self.path = target
        else:
            self.path = target / "events.jsonl"
        self._lock = threading.Lock()
        self._state = EmitterState.OPEN
        self._seq = self._recover_seq_from_disk()

    def _recover_seq_from_disk(self) -> int:
        if self.path.is_symlink():
            raise ValueError(f"Event log path must not be a symlink: {self.path}")
        if not self.path.exists():
            return 0
        if not self.path.is_file():
            raise ValueError(f"Event log path must be a regular file: {self.path}")
        last_line = _read_last_jsonl_line(self.path)
        if last_line is None:
            return 0
        try:
            last_event = TrainEventV1.model_validate_json(last_line)
        except Exception as exc:
            raise ValueError(
                f"Corrupted last line in events log {self.path}: {exc}"
            ) from exc
        return last_event.seq

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def state(self) -> EmitterState:
        with self._lock:
            return self._state

    @property
    def sealed(self) -> bool:
        with self._lock:
            return self._state is EmitterState.SEALED

    def seal(self) -> None:
        with self._lock:
            self._state = EmitterState.SEALED

    def emit(
        self,
        kind: Literal["phase", "epoch", "progress", "checkpoint", "warning"],
        *,
        phase: str | None = None,
        epoch: int | None = None,
        total_epochs: int | None = None,
        progress: float | None = None,
        metrics: dict[str, Any] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> TrainEventV1:
        with self._lock:
            if self._state is EmitterState.SEALED:
                raise RuntimeError("EventEmitter is sealed and cannot emit new events")
            next_seq = self._seq + 1
            event = TrainEventV1(
                seq=next_seq,
                kind=kind,
                phase=phase,
                epoch=epoch,
                total_epochs=total_epochs,
                progress=progress,
                metrics=metrics or {},
                detail=detail or {},
            )
            write_event_jsonl(self.path, event)
            self._seq = next_seq
            return event

    def phase(
        self,
        phase: str,
        *,
        total_epochs: int | None = None,
        metrics: dict[str, Any] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> TrainEventV1:
        return self.emit(
            "phase",
            phase=phase,
            total_epochs=total_epochs,
            metrics=metrics,
            detail=detail,
        )

    def epoch(
        self,
        *,
        epoch: int,
        total_epochs: int,
        metrics: dict[str, Any] | None = None,
        progress: float | None = None,
        phase: str = "training",
        detail: dict[str, Any] | None = None,
    ) -> TrainEventV1:
        if progress is None:
            computed_progress = (
                min(1.0, max(0.0, float(epoch) / float(total_epochs)))
                if type(total_epochs) is int and total_epochs > 0 and type(epoch) is int
                else None
            )
        else:
            computed_progress = progress
        return self.emit(
            "epoch",
            phase=phase,
            epoch=epoch,
            total_epochs=total_epochs,
            progress=computed_progress,
            metrics=metrics,
            detail=detail,
        )

    def progress(
        self,
        *,
        progress: float,
        phase: str | None = "training",
        epoch: int | None = None,
        total_epochs: int | None = None,
        metrics: dict[str, Any] | None = None,
        detail: dict[str, Any] | None = None,
    ) -> TrainEventV1:
        return self.emit(
            "progress",
            phase=phase,
            epoch=epoch,
            total_epochs=total_epochs,
            progress=progress,
            metrics=metrics,
            detail=detail,
        )

    def checkpoint(
        self,
        *,
        epoch: int,
        filename: str,
        sha256: str,
        total_epochs: int | None = None,
        phase: str = "training",
        detail: dict[str, Any] | None = None,
    ) -> TrainEventV1:
        merged = dict(detail) if detail else {}
        merged["filename"] = filename
        merged["sha256"] = sha256
        return self.emit(
            "checkpoint",
            phase=phase,
            epoch=epoch,
            total_epochs=total_epochs,
            detail=merged,
        )

    def warning(
        self,
        message: str,
        *,
        phase: str | None = None,
        epoch: int | None = None,
        total_epochs: int | None = None,
        detail: dict[str, Any] | None = None,
    ) -> TrainEventV1:
        merged = dict(detail) if detail else {}
        merged["message"] = message
        return self.emit(
            "warning",
            phase=phase,
            epoch=epoch,
            total_epochs=total_epochs,
            detail=merged,
        )


def build_artifact_entry(
    role: Literal["weights", "checkpoint", "metrics", "config", "input_membership", "extra"],
    path: str | Path,
) -> TrainArtifactV1:
    target = Path(path)
    if target.name in SUPERVISOR_OWNED_ARTIFACTS:
        raise NativeConfigurationMismatch(
            f"Refusing to declare supervisor-owned artifact {target.name!r} in TrainReceiptV1"
        )
    return TrainArtifactV1(
        role=role,
        filename=target.name,
        sha256=digest_file(target),
        size_bytes=target.stat().st_size,
    )


@dataclass(frozen=True)
class CheckpointSlotState:
    """Committed checkpoint metadata recovered from or persisted to checkpoint.json."""

    name: str
    sha256: str
    size_bytes: int
    epoch: int
    role: Literal["checkpoint"] = "checkpoint"

    def to_record(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "role": self.role,
            "epoch": self.epoch,
        }


class CheckpointSlotStore:
    """Crash-safe rotating checkpoint store synced with on-disk checkpoint.json."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        extension: str = ".pt",
        metadata_filename: str = "checkpoint.json",
    ) -> None:
        if not isinstance(extension, str) or not _CHECKPOINT_EXT_RE.fullmatch(extension):
            raise ValueError(
                "Checkpoint extension must match ^\\.[a-zA-Z0-9_-]{1,32}$"
            )
        if (
            not isinstance(metadata_filename, str)
            or not metadata_filename.strip()
            or "/" in metadata_filename
            or "\\" in metadata_filename
            or metadata_filename in {".", ".."}
            or metadata_filename in SUPERVISOR_OWNED_ARTIFACTS
        ):
            raise ValueError(f"Invalid checkpoint metadata filename: {metadata_filename!r}")
        self.output_dir = Path(output_dir)
        self.extension = extension
        self.metadata_filename = metadata_filename
        self._slot_name_re = re.compile(rf"^checkpoint-([0-9]{{1,4}}){re.escape(extension)}$")
        self._state: CheckpointSlotState | None = self._recover_state_from_disk()
        self._cleanup_orphans()

    def _recover_state_from_disk(self) -> CheckpointSlotState | None:
        meta_path = self.output_dir / self.metadata_filename
        if meta_path.is_symlink():
            raise ValueError(
                f"Checkpoint metadata {self.metadata_filename!r} must not be a symlink"
            )
        if not meta_path.exists():
            return None
        if not meta_path.is_file():
            raise ValueError(
                f"Checkpoint metadata {self.metadata_filename!r} must be a regular file"
            )
        try:
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid checkpoint metadata {meta_path}: {exc}") from exc
        if not isinstance(doc, dict):
            raise ValueError("Checkpoint metadata must be a JSON object")
        name = doc.get("name")
        match = self._slot_name_re.fullmatch(name) if isinstance(name, str) else None
        if match is None:
            raise ValueError(f"Invalid checkpoint slot name in metadata: {name!r}")
        if doc.get("role") != "checkpoint":
            raise ValueError(f"Invalid checkpoint role in metadata: {doc.get('role')!r}")
        epoch = self._validate_epoch(doc.get("epoch"))
        if int(match.group(1)) != epoch:
            raise ValueError(
                f"Checkpoint metadata filename epoch {int(match.group(1))} does not match epoch {epoch}"
            )
        sha256 = doc.get("sha256")
        if not isinstance(sha256, str) or _SHA256_RE.fullmatch(sha256) is None:
            raise ValueError(f"Invalid checkpoint sha256 in metadata: {sha256!r}")
        size_bytes = doc.get("size_bytes")
        if type(size_bytes) is not int or size_bytes < 0:
            raise ValueError(f"Invalid checkpoint size_bytes in metadata: {size_bytes!r}")
        slot_path = self.output_dir / name
        if slot_path.is_symlink() or not slot_path.is_file():
            raise ValueError(f"Committed checkpoint file {name!r} is missing or is a symlink")
        if slot_path.stat().st_size != size_bytes or digest_file(slot_path) != sha256:
            raise ValueError(f"Committed checkpoint file {name!r} failed integrity verification")
        return CheckpointSlotState(
            name=name,
            sha256=sha256,
            size_bytes=size_bytes,
            epoch=epoch,
        )

    def _cleanup_orphans(self) -> None:
        if not self.output_dir.is_dir():
            return
        committed_name = self._state.name if self._state is not None else None
        for entry in self.output_dir.iterdir():
            if entry.name == committed_name:
                continue
            is_orphan_slot = (
                entry.name.startswith("checkpoint-")
                and entry.name.endswith(self.extension)
            )
            is_orphan_tmp = entry.name.startswith(".tmp-ckpt-")
            if (is_orphan_slot or is_orphan_tmp) and (
                entry.is_symlink() or entry.is_file()
            ):
                entry.unlink(missing_ok=True)

    @property
    def state(self) -> CheckpointSlotState | None:
        return self._state

    @property
    def current(self) -> dict[str, Any] | None:
        return self._state.to_record() if self._state is not None else None

    @staticmethod
    def _validate_epoch(epoch: Any) -> int:
        if type(epoch) is not int or not 1 <= epoch <= 9999:
            raise ValueError("Checkpoint epoch must be an integer in 1..9999")
        return epoch

    def _check_monotonic_epoch(self, validated: int) -> None:
        if self._state is not None and validated < self._state.epoch:
            raise ValueError(
                f"Checkpoint epoch {validated} must not regress below committed epoch {self._state.epoch}"
            )

    def slot_filename(self, epoch: int) -> str:
        validated = self._validate_epoch(epoch)
        return f"checkpoint-{validated:04d}{self.extension}"

    def _finalize_commit(
        self,
        info: ImmutableArtifactInfo,
        validated: int,
    ) -> dict[str, Any]:
        if self._state is not None and validated == self._state.epoch:
            if info["sha256"] != self._state.sha256:
                raise ValueError("Immutable artifact already exists with different content")
            return self._state.to_record()
        previous = self._state
        new_state = CheckpointSlotState(
            name=info["name"],
            sha256=info["sha256"],
            size_bytes=info["size_bytes"],
            epoch=validated,
        )
        record = new_state.to_record()
        atomic_write_json(self.output_dir / self.metadata_filename, record)
        self._state = new_state
        if previous is not None and previous.name != new_state.name:
            (self.output_dir / previous.name).unlink(missing_ok=True)
        return dict(record)

    def commit_file(self, source: str | Path, epoch: int) -> dict[str, Any]:
        validated = self._validate_epoch(epoch)
        self._check_monotonic_epoch(validated)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        info = immutable_copy(
            Path(source),
            self.output_dir / self.slot_filename(validated),
        )
        return self._finalize_commit(info, validated)

    def commit_via_writer(
        self,
        epoch: int,
        write_fn: Callable[[BinaryIO], None],
    ) -> dict[str, Any]:
        validated = self._validate_epoch(epoch)
        self._check_monotonic_epoch(validated)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        target = self.output_dir / self.slot_filename(validated)
        if target.is_symlink():
            raise ValueError("Immutable artifact destination must not be a symlink")
        with _atomic_temp_file(self.output_dir, prefix=".tmp-ckpt-", mode=0o644) as tmp:
            write_fn(tmp.stream)
            tmp_path = tmp.finalize()
            sha256 = digest_file(tmp_path)
            size_bytes = tmp_path.stat().st_size
            info = _publish_immutable_temp(tmp_path, target, sha256, size_bytes)
        return self._finalize_commit(info, validated)


def load_dataset_identity(spec_path: str | Path | None) -> dict[str, Any]:
    if spec_path is None:
        return {}
    sidecar = Path(spec_path).parent / "dataset-identity.json"
    if not sidecar.is_file():
        return {}
    try:
        loaded = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InputMismatchError(f"Invalid dataset-identity.json: {exc}") from exc
    if not isinstance(loaded, dict):
        raise InputMismatchError("dataset-identity.json must be a JSON object")
    return loaded


class _RunLifecycleGuard:
    """Atomic INIT -> RUNNING -> FINALIZING -> TERMINAL signal lifecycle guard."""

    def __init__(self, *, logger_prefix: str = "yoao-trainer") -> None:
        self._phase = RunPhase.INIT
        self._logger_prefix = logger_prefix
        self._previous_handlers: dict[int, Any] = {}
        self._cancel_signal: int | None = None

    @property
    def phase(self) -> RunPhase:
        return self._phase

    @property
    def cancel_signal(self) -> int | None:
        return self._cancel_signal

    def _handle_cancel(self, signum: int, _frame: Any) -> None:
        if self._phase is not RunPhase.RUNNING:
            return
        self._phase = RunPhase.FINALIZING
        self._cancel_signal = signum
        self._ignore_cancel_signals()
        raise _CancelledTraining(f"Received signal {signum}")

    def _ignore_cancel_signals(self) -> None:
        for sig in self._previous_handlers:
            try:
                signal.signal(sig, signal.SIG_IGN)
            except (ValueError, OSError) as exc:
                print(
                    f"{self._logger_prefix} warning: failed to ignore signal {sig}: {exc}",
                    file=sys.stderr,
                )

    def install_and_start(self) -> None:
        if self._phase is not RunPhase.INIT:
            raise RuntimeError(
                f"Cannot start lifecycle guard from phase {self._phase.value}"
            )
        self._phase = RunPhase.RUNNING
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                old = signal.getsignal(sig)
                signal.signal(sig, self._handle_cancel)
                self._previous_handlers[sig] = old
            except (ValueError, OSError) as exc:
                print(
                    f"{self._logger_prefix} warning: failed to register signal handler for {sig}: {exc}",
                    file=sys.stderr,
                )

    def begin_finalizing(self) -> None:
        if self._phase is RunPhase.TERMINAL:
            return
        if self._phase in (RunPhase.INIT, RunPhase.RUNNING):
            self._phase = RunPhase.FINALIZING
        self._ignore_cancel_signals()

    def mark_terminal(self) -> None:
        self._phase = RunPhase.TERMINAL

    def restore(self) -> None:
        self._phase = RunPhase.TERMINAL
        for sig, handler in self._previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError) as exc:
                print(
                    f"{self._logger_prefix} warning: failed to restore signal handler for {sig}: {exc}",
                    file=sys.stderr,
                )
        self._previous_handlers.clear()


def _write_terminal_receipt(
    output_dir: Path,
    receipt: TrainReceiptV1,
    *,
    logger_prefix: str = "yoao-trainer",
) -> bool:
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(output_dir / "result.json", receipt)
        return True
    except Exception as exc:
        print(
            f"{logger_prefix} failed to write terminal receipt result.json: {exc}",
            file=sys.stderr,
        )
        return False


def run_with_signal_receipt(
    spec_path: str | Path,
    output_dir: str | Path,
    run_fn: Callable[[TrainSpecV1, Path, Path], TrainReceiptV1],
    *,
    logger_prefix: str = "yoao-trainer",
) -> int:
    sp = Path(spec_path)
    out_dir = Path(output_dir)
    guard = _RunLifecycleGuard(logger_prefix=logger_prefix)
    try:
        guard.install_and_start()
        out_dir.mkdir(parents=True, exist_ok=True)
        raw = json.loads(sp.read_text(encoding="utf-8"))
        spec = TrainSpecV1.model_validate(raw)
        receipt = run_fn(spec, out_dir, sp)
        guard.begin_finalizing()
        if not isinstance(receipt, TrainReceiptV1):
            message = (
                f"Training entrypoint must return TrainReceiptV1, got {type(receipt).__name__}"
            )
            failed_receipt = TrainReceiptV1(
                protocol_version=TRAINER_PROTOCOL_VERSION,
                status="failed",
                artifacts=[],
                failure_code="invalid_receipt",
                failure_message=message,
            )
            _write_terminal_receipt(out_dir, failed_receipt, logger_prefix=logger_prefix)
            print(f"{logger_prefix} failed (invalid_receipt): {message}", file=sys.stderr)
            guard.mark_terminal()
            return 1
        if not _write_terminal_receipt(out_dir, receipt, logger_prefix=logger_prefix):
            guard.mark_terminal()
            return 1
        guard.mark_terminal()
        if receipt.status == "cancelled":
            return 130
        if receipt.status == "failed":
            return 1
        return 0
    except (_CancelledTraining, KeyboardInterrupt) as exc:
        guard.begin_finalizing()
        receipt = TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="cancelled",
            artifacts=[],
            failure_message=sanitize_failure_message(exc, "Training cancelled"),
        )
        _write_terminal_receipt(out_dir, receipt, logger_prefix=logger_prefix)
        guard.mark_terminal()
        return 130
    except Exception as exc:
        guard.begin_finalizing()
        code = classify_failure(exc)
        message = sanitize_failure_message(exc, type(exc).__name__)
        receipt = TrainReceiptV1(
            protocol_version=TRAINER_PROTOCOL_VERSION,
            status="failed",
            artifacts=[],
            failure_code=code,
            failure_message=message,
        )
        _write_terminal_receipt(out_dir, receipt, logger_prefix=logger_prefix)
        print(f"{logger_prefix} failed ({code}): {message}", file=sys.stderr)
        guard.mark_terminal()
        return 1
    finally:
        guard.restore()


__all__ = [
    "SUPERVISOR_OWNED_ARTIFACTS",
    "AttemptPhase",
    "AttemptPhaseGuard",
    "CheckpointSlotState",
    "CheckpointSlotStore",
    "EmitterState",
    "EventEmitter",
    "ResumeProgressGuard",
    "RunPhase",
    "build_artifact_entry",
    "load_dataset_identity",
    "run_with_signal_receipt",
]

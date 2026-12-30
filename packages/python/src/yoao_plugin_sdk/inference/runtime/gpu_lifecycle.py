"""Managed GPU lifecycle state domain.

The shared protocol package owns only wire models. This module deliberately keeps
pool, borrower, active-operation, replay, and fencing state local to the single
worker process that owns the model pool(s).
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from yoao.contracts.protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao.contracts.protocol_v2.lifecycle import (
    WORKLOAD_ADMISSION_SCOPES,
    AdmissionScope,
    AdmissionTokenClaims,
    AdmissionTokenError,
    BackendResidency,
    BoundLifecycleIdentity,
    DrainTransitionResponse,
    LifecycleGate,
    LifecycleModeRequest,
    LifecycleModeResponse,
    LifecycleResetRequest,
    LifecycleResetResponse,
    LifecycleState,
    ManagedUnloadResponse,
    PoolResidency,
    validate_canonical_positive_int64,
    verify_admission_token,
)


class LifecyclePool(Protocol):
    async def snapshot(self) -> dict[str, Any]: ...
    async def unload_all(self, *, reason: str, force_cleanup: bool) -> int: ...
    async def unload_idle(self, *, idle_before: float) -> int: ...
    async def shutdown(self) -> None: ...


Fingerprint = tuple[Any, ...]


@dataclass(slots=True)
class _ActiveOperation:
    close_requested: bool = False
    pending_futures: set[asyncio.Future[Any]] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class _JTIRecord:
    fingerprint: Fingerprint
    expires_at: int
    workload: bool


@dataclass(frozen=True, slots=True)
class _DrainRecord:
    generation: str
    owner: str
    operation: str


@dataclass(frozen=True, slots=True)
class _ResumeRecord:
    generation: str
    owner: str
    operation: str


@dataclass(frozen=True, slots=True)
class _ModeRecord:
    control_epoch: str
    gate: LifecycleGate
    owner: str
    operation: str


@dataclass(frozen=True, slots=True)
class _CleanupRecord:
    epoch: str
    owner: str
    operation: str
    task: asyncio.Task[Any]


# ---------------------------------------------------------------------------
# Explicit discriminated-union lifecycle state variants
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LegacyIdle:
    unmanaged_tainted: bool = False
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None
    generation_open: bool = False
    last_mode: _ModeRecord | None = None
    last_reset: _CleanupRecord | None = None


@dataclass(frozen=True, slots=True)
class LegacyCleaning:
    unmanaged_tainted: bool = False
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None
    generation_open: bool = False
    last_mode: _ModeRecord | None = None
    last_reset: _CleanupRecord | None = None
    is_idle_unload: bool = False


@dataclass(frozen=True, slots=True)
class EnforceIdle:
    identity: BoundLifecycleIdentity
    control_epoch: str
    generation: str | None = None
    last_mode: _ModeRecord | None = None
    last_unload: _CleanupRecord | None = None


@dataclass(frozen=True, slots=True)
class EnforceOpen:
    identity: BoundLifecycleIdentity
    control_epoch: str
    generation: str
    last_mode: _ModeRecord | None = None
    last_resume: _ResumeRecord | None = None


@dataclass(frozen=True, slots=True)
class EnforceDraining:
    identity: BoundLifecycleIdentity
    control_epoch: str
    generation: str
    drain: _DrainRecord
    last_mode: _ModeRecord | None = None


@dataclass(frozen=True, slots=True)
class EnforceUnloading:
    identity: BoundLifecycleIdentity
    control_epoch: str
    generation: str
    drain: _DrainRecord | None = None
    last_mode: _ModeRecord | None = None
    active_unload: _CleanupRecord | None = None
    is_idle_unload: bool = False


@dataclass(frozen=True, slots=True)
class Unknown:
    gate: LifecycleGate
    unmanaged_tainted: bool = True
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None
    last_mode: _ModeRecord | None = None
    last_reset: _CleanupRecord | None = None


@dataclass(frozen=True, slots=True)
class TerminalDraining:
    gate: LifecycleGate
    terminal_identity: tuple[str, ...]
    terminal_task: asyncio.Task[dict[str, Any]]
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None
    drain: _DrainRecord | None = None


@dataclass(frozen=True, slots=True)
class TerminalUnloading:
    gate: LifecycleGate
    terminal_identity: tuple[str, ...]
    terminal_task: asyncio.Task[dict[str, Any]]
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None
    drain: _DrainRecord | None = None


@dataclass(frozen=True, slots=True)
class Terminated:
    gate: LifecycleGate
    terminal_identity: tuple[str, ...]
    terminal_task: asyncio.Task[dict[str, Any]]
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None
    drain: _DrainRecord | None = None


@dataclass(frozen=True, slots=True)
class TerminalFailed:
    gate: LifecycleGate
    terminal_identity: tuple[str, ...]
    terminal_task: asyncio.Task[dict[str, Any]]
    error: str = ""
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None
    drain: _DrainRecord | None = None


@dataclass(frozen=True, slots=True)
class ShuttingDown:
    previous_gate: LifecycleGate
    previous_terminal: bool = False
    previous_unknown: bool = False
    terminal_identity: tuple[str, ...] | None = None
    terminal_task: asyncio.Task[dict[str, Any]] | None = None
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None


@dataclass(frozen=True, slots=True)
class Closed:
    gate: LifecycleGate
    terminal: bool = False
    unknown: bool = False
    terminal_identity: tuple[str, ...] | None = None
    terminal_task: asyncio.Task[dict[str, Any]] | None = None
    identity: BoundLifecycleIdentity | None = None
    control_epoch: str | None = None
    generation: str | None = None


LifecycleStateVariant = (
    LegacyIdle
    | LegacyCleaning
    | EnforceIdle
    | EnforceOpen
    | EnforceDraining
    | EnforceUnloading
    | Unknown
    | TerminalDraining
    | TerminalUnloading
    | Terminated
    | TerminalFailed
    | ShuttingDown
    | Closed
)

_TERMINAL_STATES = (TerminalDraining, TerminalUnloading, Terminated, TerminalFailed)
_FENCED_STATES = (
    TerminalDraining,
    TerminalUnloading,
    Terminated,
    TerminalFailed,
    ShuttingDown,
    Closed,
)

LIFECYCLE_TRANSITIONS: dict[
    type[LifecycleStateVariant], frozenset[type[LifecycleStateVariant]]
] = {
    LegacyIdle: frozenset(
        {
            LegacyIdle,
            LegacyCleaning,
            EnforceIdle,
            Unknown,
            TerminalDraining,
            ShuttingDown,
        }
    ),
    LegacyCleaning: frozenset(
        {LegacyIdle, Unknown, TerminalDraining, ShuttingDown}
    ),
    EnforceIdle: frozenset(
        {
            EnforceIdle,
            EnforceOpen,
            EnforceDraining,
            EnforceUnloading,
            LegacyIdle,
            Unknown,
            TerminalDraining,
            ShuttingDown,
        }
    ),
    EnforceOpen: frozenset(
        {
            EnforceOpen,
            EnforceIdle,
            EnforceDraining,
            EnforceUnloading,
            LegacyIdle,
            Unknown,
            TerminalDraining,
            ShuttingDown,
        }
    ),
    EnforceDraining: frozenset(
        {EnforceOpen, EnforceUnloading, TerminalDraining, ShuttingDown}
    ),
    EnforceUnloading: frozenset(
        {EnforceIdle, EnforceOpen, Unknown, TerminalDraining, ShuttingDown}
    ),
    Unknown: frozenset(
        {LegacyIdle, LegacyCleaning, TerminalDraining, ShuttingDown}
    ),
    TerminalDraining: frozenset({TerminalUnloading, TerminalFailed, ShuttingDown}),
    TerminalUnloading: frozenset({Terminated, TerminalFailed, ShuttingDown}),
    Terminated: frozenset({ShuttingDown}),
    TerminalFailed: frozenset({ShuttingDown}),
    ShuttingDown: frozenset({Closed}),
    Closed: frozenset(),
}


class WorkloadOperation:
    """One admitted request whose active lifetime may outlive its HTTP coroutine."""

    def __init__(
        self,
        lifecycle: ManagedGpuLifecycle,
        operation_id: str,
        *,
        managed: bool,
        generation: str | None,
    ) -> None:
        self._lifecycle = lifecycle
        self._operation_id = operation_id
        self._pending_futures: set[asyncio.Future[Any]] = set()
        self._close_task: asyncio.Task[None] | None = None
        self._closed = False
        self.managed = managed
        self.generation = generation

    def track_future(self, future: asyncio.Future[Any] | None) -> None:
        """Keep backend active until a real builder/executor future has finished."""

        if future is None or future.done():
            return
        if self._closed or self._close_task is not None:
            raise RuntimeError("cannot track a future after workload close")
        self._pending_futures.add(future)

    async def close(self) -> None:
        if self._closed:
            return
        if self._close_task is None:
            pending = set(self._pending_futures)
            self._pending_futures.clear()
            self._close_task = asyncio.create_task(
                self._lifecycle._close_workload(  # noqa: SLF001
                    self._operation_id,
                    pending,
                )
            )

        cancelled = False
        while not self._close_task.done():
            try:
                await asyncio.shield(self._close_task)
            except asyncio.CancelledError:
                cancelled = True

        # Surface an internal close failure before making the operation terminal.
        self._close_task.result()
        self._closed = True
        if cancelled:
            raise asyncio.CancelledError


class TerminalDrainMixin:
    """Irreversibly fence an installation and empty its owned pools."""

    async def terminal_drain(
        self,
        *,
        registry_id: str,
        boot_id: str,
        operation_id: str,
    ) -> dict[str, Any]:
        """Permanently fence an explicitly configured CPU installation."""
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        identity = ("cpu", registry_id, boot_id, operation_id)
        async with self._lock:
            if isinstance(self._state, (ShuttingDown, Closed)):
                raise LifecycleHTTPError(
                    LifecycleErrorCode.BACKEND_DRAINING,
                    message="installation is shutting down",
                )
            if (
                not self._terminal_cpu_enabled
                or not self._expected_registry_id
                or self._expected_gpu_resource_id
                or registry_id != self._expected_registry_id
                or boot_id != self._boot_id
                or self._state_identity(self._state) is not None
                or self._state_gate(self._state) is not LifecycleGate.LEGACY
            ):
                raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
            proof = {
                "registry_id": registry_id,
                "boot_id": boot_id,
                "operation_id": operation_id,
                "control_epoch": None,
                "generation": None,
                "pool_ids": list(self._terminal_pool_ids),
                "unloaded": True,
            }
            task = self._start_terminal_locked(
                identity,
                proof,
                gate=LifecycleGate.LEGACY,
                bound_identity=None,
                control_epoch=None,
                generation=None,
                drain=None,
            )
        return {**await asyncio.shield(task), "pool_ids": list(self._terminal_pool_ids)}

    async def terminal_drain_signed(
        self,
        generation: str,
        *,
        generation_header: str | None,
        token: str | None,
    ) -> dict[str, Any]:
        """Permanently fence a GPU installation using signed drain authority."""
        claims, canonical = self._transition_claims(
            AdmissionScope.DRAIN,
            generation,
            generation_header,
            token,
        )
        identity = (
            "gpu",
            claims.backend_registry_id,
            claims.gpu_resource_id,
            claims.boot_id,
            claims.control_epoch,
            canonical,
            claims.owner or "",
            claims.operation or "",
        )
        async with self._lock:
            if isinstance(self._state, (ShuttingDown, Closed)):
                raise LifecycleHTTPError(
                    LifecycleErrorCode.BACKEND_DRAINING,
                    message="installation is shutting down",
                )
            if self._expected_identity != BoundLifecycleIdentity(
                backend_registry_id=claims.backend_registry_id,
                gpu_resource_id=claims.gpu_resource_id,
            ):
                raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
            self._validate_control_claim_locked(claims, AdmissionScope.DRAIN)
            current_identity = self._state_identity(self._state)
            current_epoch = self._state_control_epoch(self._state)
            current_gate = self._state_gate(self._state)
            if current_identity is not None and claims.control_epoch != current_epoch:
                raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
            if current_identity is None and (
                current_gate is not LifecycleGate.LEGACY or current_epoch is not None
            ):
                raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
            if not claims.owner or not claims.operation:
                raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)

            expected_drain = _DrainRecord(canonical, claims.owner, claims.operation)
            bound_id = self._bound_identity_from_claims(claims)
            if not isinstance(self._state, _TERMINAL_STATES):
                current_gen = self._state_generation(self._state)
                if (
                    isinstance(self._state, EnforceDraining)
                    and self._state.generation == canonical
                ):
                    if self._state.drain != expected_drain:
                        raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                elif (
                    isinstance(
                        self._state,
                        (LegacyCleaning, EnforceUnloading, Unknown),
                    )
                    or (
                        current_gen is not None
                        and int(canonical) <= int(current_gen)
                    )
                ):
                    raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)

            self._consume_jti_locked(
                claims,
                self._fingerprint("/terminal-drain", canonical, claims),
                workload=False,
            )
            proof = {
                "registry_id": claims.backend_registry_id,
                "gpu_resource_id": claims.gpu_resource_id,
                "boot_id": claims.boot_id,
                "operation_id": claims.operation,
                "control_epoch": claims.control_epoch,
                "generation": canonical,
                "pool_ids": list(self._terminal_pool_ids),
                "unloaded": True,
            }
            task = self._start_terminal_locked(
                identity,
                proof,
                gate=LifecycleGate.ENFORCE,
                bound_identity=bound_id,
                control_epoch=claims.control_epoch,
                generation=canonical,
                drain=expected_drain,
            )
        return {**await asyncio.shield(task), "pool_ids": list(self._terminal_pool_ids)}

    def _start_terminal_locked(
        self,
        identity: tuple[str, ...],
        proof: dict[str, Any],
        *,
        gate: LifecycleGate,
        bound_identity: BoundLifecycleIdentity | None,
        control_epoch: str | None,
        generation: str | None,
        drain: _DrainRecord | None,
    ) -> asyncio.Task[dict[str, Any]]:
        if isinstance(self._state, _TERMINAL_STATES):
            if self._state.terminal_identity != identity:
                raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
            return self._state.terminal_task
        task = asyncio.create_task(self._execute_terminal_drain(proof))
        task.add_done_callback(self._consume_task_result)
        self._transition_locked(
            TerminalDraining(
                gate=gate,
                terminal_identity=identity,
                terminal_task=task,
                identity=bound_identity,
                control_epoch=control_epoch,
                generation=generation,
                drain=drain,
            )
        )
        return task

    async def _execute_terminal_drain(self, proof: dict[str, Any]) -> dict[str, Any]:
        try:
            while True:
                async with self._lock:
                    if not isinstance(self._state, TerminalDraining):
                        raise RuntimeError(
                            f"terminal drain interrupted by {type(self._state).__name__}"
                        )
                    _per_pool, snapshot = await self._snapshot_pools()
                    if not self._active and not self._pool_is_active(snapshot):
                        self._transition_locked(
                            TerminalUnloading(
                                gate=self._state.gate,
                                terminal_identity=self._state.terminal_identity,
                                terminal_task=self._state.terminal_task,
                                identity=self._state.identity,
                                control_epoch=self._state.control_epoch,
                                generation=self._state.generation,
                                drain=self._state.drain,
                            )
                        )
                        break
                await asyncio.sleep(0.01)

            if self._retire_sessions is not None:
                await self._retire_sessions()
            await self._unload_all_pools(reason="manual", force_cleanup=True)

            async with self._lock:
                _per_pool, snapshot = await self._snapshot_pools()
                if (
                    self._active
                    or not self._pool_is_trusted_empty(snapshot)
                    or int(snapshot.get("active_sessions", 0)) != 0
                ):
                    raise RuntimeError(
                        "terminal drain did not produce trusted empty state"
                    )
                if isinstance(self._state, TerminalUnloading):
                    self._transition_locked(
                        Terminated(
                            gate=self._state.gate,
                            terminal_identity=self._state.terminal_identity,
                            terminal_task=self._state.terminal_task,
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=self._state.generation,
                            drain=self._state.drain,
                        )
                    )
            return proof
        except BaseException as exc:
            async with self._lock:
                if isinstance(self._state, (TerminalDraining, TerminalUnloading)):
                    self._transition_locked(
                        TerminalFailed(
                            gate=self._state.gate,
                            terminal_identity=self._state.terminal_identity,
                            terminal_task=self._state.terminal_task,
                            error=str(exc),
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=self._state.generation,
                            drain=self._state.drain,
                        )
                    )
            raise LifecycleHTTPError(
                LifecycleErrorCode.UNLOAD_FAILED,
                message=str(exc),
            ) from exc

    def _require_not_terminal_locked(self) -> None:
        if isinstance(self._state, _FENCED_STATES):
            raise LifecycleHTTPError(
                LifecycleErrorCode.BACKEND_DRAINING,
                message="installation is permanently draining",
            )


class ManagedGpuLifecycle(TerminalDrainMixin):
    """Single-process managed lifecycle guard for one or more model pools."""

    def __init__(
        self,
        pool: LifecyclePool | Mapping[str, LifecyclePool] | None = None,
        *,
        verify_keyring: Mapping[str, Ed25519PublicKey],
        evictable_verified: bool = False,
        boot_id: str | None = None,
        expected_registry_id: str | None = None,
        expected_gpu_resource_id: str | None = None,
        terminal_cpu_enabled: bool = False,
        allow_legacy_workloads: bool = True,
        pool_id: str = "models",
        pool_ids: Sequence[str] | None = None,
        pools: Mapping[str, LifecyclePool] | None = None,
        session_owned_pool_ids: Iterable[str] = (),
        retire_sessions: Callable[[], Awaitable[None]] | None = None,
        legacy_unload_fn: Callable[[], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        if expected_gpu_resource_id and not expected_registry_id:
            raise ValueError("GPU lifecycle identity requires a registry identity")
        if pool is not None and pools is not None:
            raise ValueError("provide either pool or pools, not both")

        self._composite_pool: LifecyclePool | None = None
        if pools is not None:
            if not pools:
                raise ValueError("pools mapping must not be empty")
            self._pools: dict[str, LifecyclePool] = dict(pools)
            self._single_pool_mode = False
            self._terminal_pool_ids = tuple(self._pools.keys())
            if pool_ids is not None and tuple(pool_ids) != self._terminal_pool_ids:
                raise ValueError("pool_ids must match pools keys when both are given")
        elif isinstance(pool, Mapping):
            if not pool:
                raise ValueError("pools mapping must not be empty")
            self._pools = dict(pool)
            self._single_pool_mode = False
            self._terminal_pool_ids = tuple(self._pools.keys())
            if pool_ids is not None and tuple(pool_ids) != self._terminal_pool_ids:
                raise ValueError("pool_ids must match pools keys when both are given")
        elif pool is not None:
            if pool_ids is not None:
                ids = tuple(pool_ids)
                if not ids or len(set(ids)) != len(ids):
                    raise ValueError("pool_ids must be non-empty and unique")
                if len(ids) == 1:
                    self._pools = {ids[0]: pool}
                    self._single_pool_mode = True
                else:
                    self._pools = {ids[0]: pool}
                    self._single_pool_mode = False
                    self._composite_pool = pool
                self._terminal_pool_ids = ids
            else:
                self._pools = {pool_id: pool}
                self._single_pool_mode = True
                self._terminal_pool_ids = (pool_id,)
        else:
            raise ValueError("a pool or pools mapping is required")

        self._session_owned_pool_ids = frozenset(session_owned_pool_ids)
        unknown_session_pools = self._session_owned_pool_ids - set(
            self._terminal_pool_ids
        )
        if unknown_session_pools:
            raise ValueError(
                f"unknown session_owned_pool_ids: {sorted(unknown_session_pools)}"
            )

        self._expected_registry_id = expected_registry_id
        self._expected_gpu_resource_id = expected_gpu_resource_id
        self._terminal_cpu_enabled = terminal_cpu_enabled
        self._allow_legacy_workloads = allow_legacy_workloads
        self._retire_sessions = retire_sessions
        self._legacy_unload_fn = legacy_unload_fn
        self._expected_identity = (
            BoundLifecycleIdentity(
                backend_registry_id=expected_registry_id,
                gpu_resource_id=expected_gpu_resource_id,
            )
            if expected_registry_id and expected_gpu_resource_id
            else None
        )
        self._verify_keyring = dict(verify_keyring)
        self._evictable_verified = evictable_verified
        self._boot_id = boot_id or uuid.uuid4().hex
        self._lock = asyncio.Lock()

        self._state: LifecycleStateVariant = LegacyIdle()
        self._active: dict[str, _ActiveOperation] = {}
        self._jti_records: dict[str, _JTIRecord] = {}
        self._reap_tasks: set[asyncio.Task[None]] = set()
        self._idle_unload_task: asyncio.Task[int] | None = None
        self._shutdown_task: asyncio.Task[None] | None = None

    @property
    def boot_id(self) -> str:
        return self._boot_id

    @property
    def state(self) -> LifecycleStateVariant:
        return self._state

    @property
    def pool_ids(self) -> tuple[str, ...]:
        return self._terminal_pool_ids

    @property
    def _terminal_identity(self) -> tuple[str, ...] | None:
        return self._state_terminal_identity(self._state)

    def _transition_locked(self, new_state: LifecycleStateVariant) -> None:
        allowed = LIFECYCLE_TRANSITIONS.get(type(self._state), frozenset())
        if type(new_state) not in allowed:
            raise LifecycleHTTPError(
                LifecycleErrorCode.TRANSITION_CONFLICT,
                message=(
                    f"illegal lifecycle transition "
                    f"{type(self._state).__name__} -> {type(new_state).__name__}"
                ),
            )
        self._state = new_state

    @staticmethod
    def _state_gate(state: LifecycleStateVariant) -> LifecycleGate:
        if isinstance(state, (LegacyIdle, LegacyCleaning)):
            return LifecycleGate.LEGACY
        if isinstance(
            state, (EnforceIdle, EnforceOpen, EnforceDraining, EnforceUnloading)
        ):
            return LifecycleGate.ENFORCE
        if isinstance(state, ShuttingDown):
            return state.previous_gate
        return state.gate

    @staticmethod
    def _state_identity(
        state: LifecycleStateVariant,
    ) -> BoundLifecycleIdentity | None:
        return state.identity

    @staticmethod
    def _state_control_epoch(state: LifecycleStateVariant) -> str | None:
        return state.control_epoch

    @staticmethod
    def _state_generation(state: LifecycleStateVariant) -> str | None:
        return state.generation

    @staticmethod
    def _state_last_mode(state: LifecycleStateVariant) -> _ModeRecord | None:
        if isinstance(
            state,
            (
                LegacyIdle,
                LegacyCleaning,
                EnforceIdle,
                EnforceOpen,
                EnforceDraining,
                EnforceUnloading,
                Unknown,
            ),
        ):
            return state.last_mode
        return None

    @staticmethod
    def _state_last_reset(state: LifecycleStateVariant) -> _CleanupRecord | None:
        if isinstance(state, (LegacyIdle, LegacyCleaning, Unknown)):
            return state.last_reset
        return None

    @staticmethod
    def _state_terminal_identity(
        state: LifecycleStateVariant,
    ) -> tuple[str, ...] | None:
        if isinstance(state, _FENCED_STATES):
            return state.terminal_identity
        return None

    @staticmethod
    def _state_terminal_task(
        state: LifecycleStateVariant,
    ) -> asyncio.Task[dict[str, Any]] | None:
        if isinstance(state, _FENCED_STATES):
            return state.terminal_task
        return None

    @staticmethod
    def _aggregate_pool_snapshots(
        per_pool: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        gpu_values = [snap["gpu_resident"] for snap in per_pool.values()]
        if any(val is True for val in gpu_values):
            gpu_resident: bool | None = True
        elif any(val is None for val in gpu_values):
            gpu_resident = None
        else:
            gpu_resident = False

        devices = {
            snap["device"]
            for snap in per_pool.values()
            if snap.get("device") is not None
        }
        return {
            "cap": sum(int(snap["cap"]) for snap in per_pool.values()),
            "current_size": sum(
                int(snap["current_size"]) for snap in per_pool.values()
            ),
            "builders": sum(int(snap["builders"]) for snap in per_pool.values()),
            "borrowers": sum(int(snap["borrowers"]) for snap in per_pool.values()),
            "waiters": sum(int(snap["waiters"]) for snap in per_pool.values()),
            "cleanup_in_progress": any(
                bool(snap["cleanup_in_progress"]) for snap in per_pool.values()
            ),
            "cleanup_failed": any(
                bool(snap["cleanup_failed"]) for snap in per_pool.values()
            ),
            "gpu_resident": gpu_resident,
            "device": next(iter(devices)) if len(devices) == 1 else None,
            "active_sessions": sum(
                int(snap.get("active_sessions", 0)) for snap in per_pool.values()
            ),
            "pools": per_pool,
        }

    async def _snapshot_pools(
        self,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        if self._composite_pool is not None:
            snapshot_for = getattr(self._composite_pool, "snapshot_for", None)
            if callable(snapshot_for):
                per_pool = {
                    pid: await snapshot_for(pid) for pid in self._terminal_pool_ids
                }
                return per_pool, self._aggregate_pool_snapshots(per_pool)
            raw = await self._composite_pool.snapshot()
            raw_pools = raw.get("pools")
            if isinstance(raw_pools, Mapping):
                per_pool = {
                    pid: dict(raw_pools[pid]) for pid in self._terminal_pool_ids
                }
            else:
                per_pool = {pid: raw for pid in self._terminal_pool_ids}
            return per_pool, raw

        per_pool = {}
        for pid, pool in self._pools.items():
            per_pool[pid] = await pool.snapshot()
        if self._single_pool_mode:
            only = per_pool[self._terminal_pool_ids[0]]
            return per_pool, only
        return per_pool, self._aggregate_pool_snapshots(per_pool)

    def _unique_pools(self) -> tuple[LifecyclePool, ...]:
        if self._composite_pool is not None:
            return (self._composite_pool,)
        return tuple(self._pools.values())

    async def _unload_all_pools(self, *, reason: str, force_cleanup: bool) -> int:
        total = 0
        first_error: BaseException | None = None
        for pool in self._unique_pools():
            try:
                total += await pool.unload_all(
                    reason=reason, force_cleanup=force_cleanup
                )
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        return total

    @staticmethod
    async def _call_unload_idle(
        pool: LifecyclePool,
        *,
        idle_before: float,
        pool_id: str | None,
        include_sessions: bool,
    ) -> int:
        params = inspect.signature(pool.unload_idle).parameters
        accepts_varkw = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict[str, Any] = {"idle_before": idle_before}
        if pool_id is not None and (accepts_varkw or "pool_id" in params):
            kwargs["pool_id"] = pool_id
        if not include_sessions and (accepts_varkw or "include_sessions" in params):
            kwargs["include_sessions"] = False
        return await pool.unload_idle(**kwargs)

    async def _unload_idle_pool(self, pid: str, *, idle_before: float) -> int:
        include_sessions = pid not in self._session_owned_pool_ids
        if self._composite_pool is not None:
            return await self._call_unload_idle(
                self._composite_pool,
                idle_before=idle_before,
                pool_id=pid,
                include_sessions=include_sessions,
            )
        return await self._call_unload_idle(
            self._pools[pid],
            idle_before=idle_before,
            pool_id=None,
            include_sessions=include_sessions,
        )

    async def _unload_idle_pools(self, *, idle_before: float) -> int:
        total = 0
        first_error: BaseException | None = None
        for pid in self._terminal_pool_ids:
            try:
                total += await self._unload_idle_pool(pid, idle_before=idle_before)
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
        return total

    async def _shutdown_pools(self) -> None:
        first_error: BaseException | None = None
        for pool in self._unique_pools():
            try:
                await pool.shutdown()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    async def begin_maintenance(self) -> WorkloadOperation:
        """Admit a non-GPU maintenance operation (e.g. model install) under terminal fencing."""
        async with self._lock:
            self._require_not_terminal_locked()
            operation_id = f"maintenance:{uuid.uuid4().hex}"
            self._active[operation_id] = _ActiveOperation()
            return WorkloadOperation(
                self,
                operation_id,
                managed=False,
                generation=None,
            )

    async def begin_workload(
        self,
        scope: AdmissionScope,
        *,
        generation_header: str | None,
        token: str | None,
    ) -> WorkloadOperation:
        """Admit a workload, validating gate/generation atomically before consuming JTI."""

        if scope not in WORKLOAD_ADMISSION_SCOPES:
            raise ValueError(f"{scope!r} is not a workload scope")

        claims: AdmissionTokenClaims | None = None
        token_error: LifecycleHTTPError | None = None
        generation: str | None = None
        if token is not None or generation_header is not None:
            try:
                generation = self._parse_generation(generation_header)
                claims = self._decode_token(token)
            except LifecycleHTTPError as exc:
                token_error = exc

        async with self._lock:
            self._prune_jtis_locked()
            self._require_not_terminal_locked()
            if isinstance(
                self._state, (EnforceDraining, EnforceUnloading, LegacyCleaning)
            ):
                raise LifecycleHTTPError(
                    LifecycleErrorCode.BACKEND_DRAINING,
                    retry_after_s=1,
                )
            if isinstance(self._state, Unknown):
                raise LifecycleHTTPError(
                    LifecycleErrorCode.TRANSITION_CONFLICT,
                    message="backend residency is unknown; signed reset is required",
                )
            if isinstance(self._state, LegacyIdle) and not self._allow_legacy_workloads:
                raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)

            _per_pool, pool_snapshot = await self._snapshot_pools()
            if (
                isinstance(self._state, (EnforceIdle, EnforceOpen))
                and pool_snapshot["cleanup_failed"]
            ):
                raise LifecycleHTTPError(
                    LifecycleErrorCode.TRANSITION_CONFLICT,
                    message="backend residency is unknown; signed reset is required",
                )

            managed = False
            next_state: LifecycleStateVariant | None = None
            op_generation: str | None = None

            if isinstance(self._state, (EnforceIdle, EnforceOpen)):
                if token is None or generation_header is None:
                    raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
                if token_error is not None:
                    raise token_error
                assert claims is not None and generation is not None
                self._validate_bound_claim_locked(claims, scope)
                self._require_claim_generation(claims, generation)
                next_state = self._plan_enforce_generation_locked(
                    generation, pool_snapshot
                )
                self._consume_jti_locked(
                    claims,
                    self._fingerprint("workload", scope, generation, claims),
                    workload=True,
                )
                if next_state is not None:
                    self._transition_locked(next_state)
                operation_id = claims.jti
                managed = True
                op_generation = generation
            else:
                assert isinstance(self._state, LegacyIdle)
                if token is None and generation_header is None:
                    operation_id = f"legacy:{uuid.uuid4().hex}"
                    self._transition_locked(
                        LegacyIdle(
                            unmanaged_tainted=True,
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=None,
                            generation_open=False,
                            last_mode=self._state.last_mode,
                            last_reset=self._state.last_reset,
                        )
                    )
                else:
                    if token is None or generation_header is None:
                        raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
                    if token_error is not None:
                        raise token_error
                    assert claims is not None and generation is not None
                    self._validate_bound_claim_locked(claims, scope)
                    self._require_claim_generation(claims, generation)
                    if (
                        generation != self._state.generation
                        or not self._state.generation_open
                    ):
                        raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
                    self._consume_jti_locked(
                        claims,
                        self._fingerprint("workload", scope, generation, claims),
                        workload=True,
                    )
                    operation_id = claims.jti
                    managed = True
                    op_generation = generation

            self._active[operation_id] = _ActiveOperation()
            return WorkloadOperation(
                self,
                operation_id,
                managed=managed,
                generation=op_generation,
            )

    def _plan_enforce_generation_locked(
        self,
        generation: str,
        pool_snapshot: dict[str, Any],
    ) -> EnforceOpen | None:
        assert isinstance(self._state, (EnforceIdle, EnforceOpen))
        if isinstance(self._state, EnforceOpen):
            if generation == self._state.generation:
                return None
            if int(generation) <= int(self._state.generation):
                raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
            if self._active or not self._pool_is_trusted_empty(pool_snapshot):
                raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
            return EnforceOpen(
                identity=self._state.identity,
                control_epoch=self._state.control_epoch,
                generation=generation,
                last_mode=self._state.last_mode,
                last_resume=None,
            )
        # EnforceIdle
        if self._state.generation is not None and int(generation) <= int(
            self._state.generation
        ):
            raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
        if self._active or not self._pool_is_trusted_empty(pool_snapshot):
            raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
        return EnforceOpen(
            identity=self._state.identity,
            control_epoch=self._state.control_epoch,
            generation=generation,
            last_mode=self._state.last_mode,
            last_resume=None,
        )

    async def _close_workload(
        self,
        operation_id: str,
        pending_futures: set[asyncio.Future[Any]],
    ) -> None:
        async with self._lock:
            record = self._active.get(operation_id)
            if record is None:
                return
            record.close_requested = True
            record.pending_futures.update(
                future for future in pending_futures if not future.done()
            )
            if not record.pending_futures:
                self._active.pop(operation_id, None)
                return
            for future in list(record.pending_futures):
                future.add_done_callback(
                    lambda done, op_id=operation_id: self._schedule_future_finished(
                        op_id, done
                    )
                )

    def _schedule_future_finished(
        self,
        operation_id: str,
        future: asyncio.Future[Any],
    ) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._future_finished(operation_id, future))
        self._reap_tasks.add(task)
        task.add_done_callback(self._reap_task_done)

    def _reap_task_done(self, task: asyncio.Task[None]) -> None:
        self._reap_tasks.discard(task)
        self._consume_task_result(task)

    async def _future_finished(
        self,
        operation_id: str,
        future: asyncio.Future[Any],
    ) -> None:
        async with self._lock:
            record = self._active.get(operation_id)
            if record is None:
                return
            record.pending_futures.discard(future)
            if record.close_requested and not record.pending_futures:
                self._active.pop(operation_id, None)

    async def residency(self) -> BackendResidency:
        _snapshot, residency = await self.snapshot_and_residency()
        return residency

    async def snapshot_and_residency(
        self,
    ) -> tuple[dict[str, Any], BackendResidency]:
        """Return pool snapshot and lifecycle view from one ordered lock snapshot."""

        async with self._lock:
            per_pool, snapshot = await self._snapshot_pools()
            return snapshot, self._build_residency_locked(per_pool, snapshot)

    async def set_mode(
        self,
        request: LifecycleModeRequest,
        *,
        token: str | None,
    ) -> LifecycleModeResponse:
        claims = self._decode_token(token)
        if claims.scope is not AdmissionScope.MODE:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        if claims.control_epoch != request.control_epoch:
            raise LifecycleHTTPError(
                LifecycleErrorCode.ADMISSION_DENIED,
                message="control epoch does not match request body",
            )
        fingerprint = self._fingerprint(
            "/lifecycle/mode", request.gate.value, request.control_epoch, claims
        )

        async with self._lock:
            self._require_not_terminal_locked()
            self._validate_control_claim_locked(claims, AdmissionScope.MODE)
            if request.gate is LifecycleGate.ENFORCE and not self._evictable_verified:
                raise LifecycleHTTPError(
                    LifecycleErrorCode.TRANSITION_CONFLICT,
                    message="real GPU full-unload verification is required before enforce",
                )
            self._consume_jti_locked(claims, fingerprint, workload=False)
            incoming = int(request.control_epoch)
            current_epoch = self._state_control_epoch(self._state)
            current = int(current_epoch) if current_epoch is not None else None
            mode_record = _ModeRecord(
                request.control_epoch,
                request.gate,
                claims.owner or "",
                claims.operation or "",
            )
            if current == incoming:
                if self._state_last_mode(self._state) != mode_record:
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                per_pool, snapshot = await self._snapshot_pools()
                return self._mode_response_locked(per_pool, snapshot)
            if current is not None and incoming < current:
                raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)

            recovering_to_legacy = (
                isinstance(self._state, Unknown)
                and request.gate is LifecycleGate.LEGACY
            )
            if (
                not isinstance(self._state, (LegacyIdle, EnforceIdle, EnforceOpen))
                and not recovering_to_legacy
            ):
                raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)

            per_pool, snapshot = await self._snapshot_pools()
            if self._active or self._pool_is_active(snapshot):
                raise LifecycleHTTPError(LifecycleErrorCode.BACKEND_ACTIVE)

            unmanaged_tainted = (
                self._state.unmanaged_tainted
                if isinstance(self._state, (LegacyIdle, Unknown))
                else False
            )
            if request.gate is LifecycleGate.ENFORCE and (
                unmanaged_tainted or not self._pool_is_trusted_empty(snapshot)
            ):
                raise LifecycleHTTPError(
                    LifecycleErrorCode.TRANSITION_CONFLICT,
                    message="signed reset and trusted empty residency are required",
                )

            bound_id = self._bound_identity_from_claims(claims)
            if request.gate is LifecycleGate.ENFORCE:
                if isinstance(self._state, EnforceOpen):
                    self._transition_locked(
                        EnforceOpen(
                            identity=bound_id,
                            control_epoch=request.control_epoch,
                            generation=self._state.generation,
                            last_mode=mode_record,
                            last_resume=self._state.last_resume,
                        )
                    )
                else:
                    self._transition_locked(
                        EnforceIdle(
                            identity=bound_id,
                            control_epoch=request.control_epoch,
                            generation=self._state_generation(self._state),
                            last_mode=mode_record,
                            last_unload=None,
                        )
                    )
            else:
                self._transition_locked(
                    LegacyIdle(
                        unmanaged_tainted=unmanaged_tainted,
                        identity=bound_id,
                        control_epoch=request.control_epoch,
                        generation=self._state_generation(self._state),
                        generation_open=isinstance(self._state, EnforceOpen),
                        last_mode=mode_record,
                        last_reset=None,
                    )
                )
            return self._mode_response_locked(per_pool, snapshot)

    async def reset(
        self,
        request: LifecycleResetRequest,
        *,
        token: str | None,
    ) -> LifecycleResetResponse:
        claims = self._decode_token(token)
        if claims.scope is not AdmissionScope.RESET:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        if claims.control_epoch != request.control_epoch:
            raise LifecycleHTTPError(
                LifecycleErrorCode.ADMISSION_DENIED,
                message="control epoch does not match request body",
            )
        fingerprint = self._fingerprint(
            "/lifecycle/reset", request.control_epoch, claims
        )

        async with self._lock:
            self._require_not_terminal_locked()
            self._validate_control_claim_locked(claims, AdmissionScope.RESET)
            self._consume_jti_locked(claims, fingerprint, workload=False)
            incoming = int(request.control_epoch)
            current_epoch = self._state_control_epoch(self._state)
            current = int(current_epoch) if current_epoch is not None else None
            expected = (
                request.control_epoch,
                claims.owner or "",
                claims.operation or "",
            )
            last_reset = self._state_last_reset(self._state)
            if current == incoming:
                if (
                    last_reset is None
                    or (
                        last_reset.epoch,
                        last_reset.owner,
                        last_reset.operation,
                    )
                    != expected
                ):
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                unmanaged_tainted = (
                    self._state.unmanaged_tainted
                    if isinstance(self._state, (LegacyIdle, LegacyCleaning, Unknown))
                    else False
                )
                if (
                    unmanaged_tainted
                    and last_reset.task.done()
                    and last_reset.task.exception() is None
                ):
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                task = last_reset.task
            else:
                if current is not None and incoming < current:
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                if self._state_gate(self._state) is not LifecycleGate.LEGACY:
                    raise LifecycleHTTPError(
                        LifecycleErrorCode.TRANSITION_CONFLICT,
                        message="reset is only allowed in the legacy gate",
                    )
                if isinstance(self._state, LegacyCleaning):
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                _per_pool, snapshot = await self._snapshot_pools()
                if self._active or self._pool_is_active(snapshot):
                    raise LifecycleHTTPError(LifecycleErrorCode.BACKEND_ACTIVE)
                bound_id = self._bound_identity_from_claims(claims)
                task = asyncio.create_task(
                    self._execute_reset(request.control_epoch, bound_id)
                )
                task.add_done_callback(self._consume_task_result)
                reset_record = _CleanupRecord(
                    request.control_epoch,
                    claims.owner or "",
                    claims.operation or "",
                    task,
                )
                unmanaged_tainted = (
                    self._state.unmanaged_tainted
                    if isinstance(self._state, (LegacyIdle, Unknown))
                    else True
                )
                self._transition_locked(
                    LegacyCleaning(
                        unmanaged_tainted=unmanaged_tainted,
                        identity=bound_id,
                        control_epoch=request.control_epoch,
                        generation=self._state_generation(self._state),
                        generation_open=False,
                        last_mode=self._state_last_mode(self._state),
                        last_reset=reset_record,
                        is_idle_unload=False,
                    )
                )
        return await asyncio.shield(task)

    async def drain(
        self,
        generation: str,
        *,
        generation_header: str | None,
        token: str | None,
    ) -> DrainTransitionResponse:
        claims, canonical = self._transition_claims(
            AdmissionScope.DRAIN,
            generation,
            generation_header,
            token,
        )
        fingerprint = self._fingerprint("/drain", canonical, claims)
        async with self._lock:
            self._require_not_terminal_locked()
            self._validate_enforced_transition_locked(claims, AdmissionScope.DRAIN)
            self._consume_jti_locked(claims, fingerprint, workload=False)
            current_gen = self._state_generation(self._state)
            expected = _DrainRecord(
                canonical,
                claims.owner or "",
                claims.operation or "",
            )
            if current_gen == canonical:
                if (
                    not isinstance(self._state, EnforceDraining)
                    or self._state.drain != expected
                ):
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                per_pool, snapshot = await self._snapshot_pools()
                return self._drain_response_locked(per_pool, snapshot, draining=True)
            if current_gen is None or int(canonical) < int(current_gen):
                raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
            if not isinstance(self._state, (EnforceOpen, EnforceIdle)):
                raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)

            self._transition_locked(
                EnforceDraining(
                    identity=self._state.identity,
                    control_epoch=self._state.control_epoch,
                    generation=canonical,
                    drain=expected,
                    last_mode=self._state.last_mode,
                )
            )
            per_pool, snapshot = await self._snapshot_pools()
            return self._drain_response_locked(per_pool, snapshot, draining=True)

    async def cancel_drain(
        self,
        generation: str,
        *,
        generation_header: str | None,
        token: str | None,
    ) -> DrainTransitionResponse:
        claims, canonical = self._transition_claims(
            AdmissionScope.RESUME,
            generation,
            generation_header,
            token,
        )
        fingerprint = self._fingerprint("/drain/cancel", canonical, claims)
        async with self._lock:
            self._require_not_terminal_locked()
            self._validate_enforced_transition_locked(claims, AdmissionScope.RESUME)
            self._consume_jti_locked(claims, fingerprint, workload=False)
            expected_resume = _ResumeRecord(
                canonical,
                claims.owner or "",
                claims.operation or "",
            )
            current_gen = self._state_generation(self._state)
            if current_gen == canonical:
                if (
                    not isinstance(self._state, EnforceOpen)
                    or self._state.last_resume != expected_resume
                ):
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                per_pool, snapshot = await self._snapshot_pools()
                return self._drain_response_locked(per_pool, snapshot, draining=False)
            if current_gen is None or int(canonical) < int(current_gen):
                raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
            if not isinstance(self._state, EnforceDraining):
                raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
            if (
                claims.owner != self._state.drain.owner
                or claims.operation != self._state.drain.operation
            ):
                raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)

            self._transition_locked(
                EnforceOpen(
                    identity=self._state.identity,
                    control_epoch=self._state.control_epoch,
                    generation=canonical,
                    last_mode=self._state.last_mode,
                    last_resume=expected_resume,
                )
            )
            per_pool, snapshot = await self._snapshot_pools()
            return self._drain_response_locked(per_pool, snapshot, draining=False)

    async def managed_unload(
        self,
        generation: str,
        *,
        generation_header: str | None,
        token: str | None,
    ) -> ManagedUnloadResponse:
        claims, canonical = self._transition_claims(
            AdmissionScope.UNLOAD,
            generation,
            generation_header,
            token,
        )
        fingerprint = self._fingerprint("/unload", canonical, claims)
        async with self._lock:
            self._require_not_terminal_locked()
            self._validate_enforced_transition_locked(claims, AdmissionScope.UNLOAD)
            self._consume_jti_locked(claims, fingerprint, workload=False)
            if canonical != self._state_generation(self._state):
                raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
            expected = (
                canonical,
                claims.owner or "",
                claims.operation or "",
            )
            if (
                isinstance(self._state, EnforceUnloading)
                and self._state.active_unload is not None
                and (
                    self._state.active_unload.epoch,
                    self._state.active_unload.owner,
                    self._state.active_unload.operation,
                )
                == expected
            ):
                task = self._state.active_unload.task
            elif (
                isinstance(self._state, EnforceIdle)
                and self._state.last_unload is not None
                and (
                    self._state.last_unload.epoch,
                    self._state.last_unload.owner,
                    self._state.last_unload.operation,
                )
                == expected
            ):
                task = self._state.last_unload.task
            else:
                if not isinstance(self._state, EnforceDraining):
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                if (
                    claims.owner != self._state.drain.owner
                    or claims.operation != self._state.drain.operation
                ):
                    raise LifecycleHTTPError(LifecycleErrorCode.TRANSITION_CONFLICT)
                _per_pool, snapshot = await self._snapshot_pools()
                if self._active or self._pool_is_active(snapshot):
                    raise LifecycleHTTPError(LifecycleErrorCode.BACKEND_ACTIVE)
                task = asyncio.create_task(self._execute_managed_unload(canonical))
                task.add_done_callback(self._consume_task_result)
                unload_record = _CleanupRecord(
                    canonical,
                    claims.owner or "",
                    claims.operation or "",
                    task,
                )
                self._transition_locked(
                    EnforceUnloading(
                        identity=self._state.identity,
                        control_epoch=self._state.control_epoch,
                        generation=canonical,
                        drain=self._state.drain,
                        last_mode=self._state.last_mode,
                        active_unload=unload_record,
                        is_idle_unload=False,
                    )
                )
        return await asyncio.shield(task)

    async def legacy_unload(self) -> dict[str, Any]:
        async with self._lock:
            self._require_not_terminal_locked()
            if self._state_gate(self._state) is LifecycleGate.ENFORCE:
                raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
            if not isinstance(self._state, LegacyIdle):
                return {"ok": True, "unloaded": 0}
            _per_pool, snapshot = await self._snapshot_pools()
            if self._active or self._pool_is_active(snapshot):
                return {"ok": True, "unloaded": 0}
            self._transition_locked(
                LegacyCleaning(
                    unmanaged_tainted=self._state.unmanaged_tainted,
                    identity=self._state.identity,
                    control_epoch=self._state.control_epoch,
                    generation=self._state.generation,
                    generation_open=self._state.generation_open,
                    last_mode=self._state.last_mode,
                    last_reset=self._state.last_reset,
                    is_idle_unload=False,
                )
            )
            task = asyncio.create_task(self._execute_legacy_unload())
            task.add_done_callback(self._consume_task_result)

        # Client disconnect must not cancel the cleanup owner and strand a legacy-only
        # deployment in unknown without a configured keyring for signed reset.
        return await asyncio.shield(task)

    async def _execute_legacy_unload(self) -> dict[str, Any]:
        try:
            if self._legacy_unload_fn is not None:
                result = dict(await self._legacy_unload_fn())
            else:
                if self._retire_sessions is not None:
                    await self._retire_sessions()
                count = await self._unload_all_pools(
                    reason="manual", force_cleanup=True
                )
                result = {"ok": True, "unloaded": count}
        except BaseException:
            async with self._lock:
                if isinstance(self._state, LegacyCleaning):
                    self._transition_locked(
                        Unknown(
                            gate=LifecycleGate.LEGACY,
                            unmanaged_tainted=True,
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=None,
                            last_mode=self._state.last_mode,
                            last_reset=None,
                        )
                    )
            raise
        async with self._lock:
            if isinstance(self._state, LegacyCleaning):
                self._transition_locked(
                    LegacyIdle(
                        unmanaged_tainted=True,
                        identity=self._state.identity,
                        control_epoch=self._state.control_epoch,
                        generation=None,
                        generation_open=False,
                        last_mode=self._state.last_mode,
                        last_reset=None,
                    )
                )
        return result

    async def try_idle_unload(
        self,
        pool_id: str | None = None,
        *,
        idle_before: float,
    ) -> int:
        if pool_id is not None and pool_id not in self._terminal_pool_ids:
            raise ValueError(f"unknown pool_id: {pool_id!r}")
        async with self._lock:
            if (
                not isinstance(self._state, (LegacyIdle, EnforceOpen, EnforceIdle))
                or self._active
            ):
                return 0
            per_pool, snapshot = await self._snapshot_pools()
            if self._pool_is_active(snapshot):
                return 0
            if pool_id is not None:
                target_snap = per_pool[pool_id]
                if (
                    self._pool_is_active(target_snap)
                    or target_snap["current_size"] == 0
                ):
                    return 0
            elif snapshot["current_size"] == 0:
                return 0
            prev_state = self._state
            if isinstance(prev_state, LegacyIdle):
                self._transition_locked(
                    LegacyCleaning(
                        unmanaged_tainted=prev_state.unmanaged_tainted,
                        identity=prev_state.identity,
                        control_epoch=prev_state.control_epoch,
                        generation=prev_state.generation,
                        generation_open=prev_state.generation_open,
                        last_mode=prev_state.last_mode,
                        last_reset=prev_state.last_reset,
                        is_idle_unload=True,
                    )
                )
            else:
                self._transition_locked(
                    EnforceUnloading(
                        identity=prev_state.identity,
                        control_epoch=prev_state.control_epoch,
                        generation=prev_state.generation or "",
                        drain=None,
                        last_mode=prev_state.last_mode,
                        active_unload=None,
                        is_idle_unload=True,
                    )
                )
            task = asyncio.create_task(
                self._execute_idle_unload(
                    pool_id=pool_id,
                    idle_before=idle_before,
                    prev_state=prev_state,
                )
            )
            task.add_done_callback(self._consume_task_result)
            self._idle_unload_task = task

        # Shield so outer cancellation while awaiting the lock or pool cleanup
        # never strands the lifecycle in unloading or mislabels a completed unload.
        return await asyncio.shield(task)

    async def _execute_idle_unload(
        self,
        *,
        pool_id: str | None,
        idle_before: float,
        prev_state: LegacyIdle | EnforceOpen | EnforceIdle,
    ) -> int:
        try:
            if pool_id is not None:
                count = await self._unload_idle_pool(pool_id, idle_before=idle_before)
            else:
                count = await self._unload_idle_pools(idle_before=idle_before)
        except BaseException:
            async with self._lock:
                if self._idle_unload_task is asyncio.current_task():
                    self._idle_unload_task = None
                if isinstance(self._state, (LegacyCleaning, EnforceUnloading)) and (
                    self._state.is_idle_unload
                ):
                    self._transition_locked(
                        Unknown(
                            gate=self._state_gate(self._state),
                            unmanaged_tainted=(
                                prev_state.unmanaged_tainted
                                if isinstance(prev_state, LegacyIdle)
                                else False
                            ),
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=prev_state.generation,
                            last_mode=self._state.last_mode,
                            last_reset=(
                                prev_state.last_reset
                                if isinstance(prev_state, LegacyIdle)
                                else None
                            ),
                        )
                    )
            raise

        async with self._lock:
            if self._idle_unload_task is asyncio.current_task():
                self._idle_unload_task = None
            if (
                not isinstance(self._state, (LegacyCleaning, EnforceUnloading))
                or not self._state.is_idle_unload
            ):
                return count
            _post_per_pool, post_snapshot = await self._snapshot_pools()
            all_trusted_empty = self._pool_is_trusted_empty(post_snapshot)
            if isinstance(prev_state, LegacyIdle):
                managed = (
                    prev_state.generation is not None
                    and not prev_state.unmanaged_tainted
                )
                if count and all_trusted_empty:
                    self._transition_locked(
                        LegacyIdle(
                            unmanaged_tainted=prev_state.unmanaged_tainted,
                            identity=prev_state.identity,
                            control_epoch=prev_state.control_epoch,
                            generation=prev_state.generation if managed else None,
                            generation_open=False,
                            last_mode=prev_state.last_mode,
                            last_reset=prev_state.last_reset,
                        )
                    )
                else:
                    self._transition_locked(prev_state)
            elif isinstance(prev_state, EnforceOpen):
                if count and all_trusted_empty:
                    self._transition_locked(
                        EnforceIdle(
                            identity=prev_state.identity,
                            control_epoch=prev_state.control_epoch,
                            generation=prev_state.generation,
                            last_mode=prev_state.last_mode,
                            last_unload=None,
                        )
                    )
                else:
                    self._transition_locked(prev_state)
            else:
                self._transition_locked(prev_state)
        return count

    async def shutdown(self) -> None:
        async with self._lock:
            if not isinstance(self._state, (ShuttingDown, Closed)):
                self._transition_locked(
                    ShuttingDown(
                        previous_gate=self._state_gate(self._state),
                        previous_terminal=isinstance(self._state, _TERMINAL_STATES),
                        previous_unknown=isinstance(
                            self._state, (Unknown, TerminalFailed)
                        ),
                        terminal_identity=self._state_terminal_identity(self._state),
                        terminal_task=self._state_terminal_task(self._state),
                        identity=self._state_identity(self._state),
                        control_epoch=self._state_control_epoch(self._state),
                        generation=self._state_generation(self._state),
                    )
                )
            if self._shutdown_task is None:
                self._shutdown_task = asyncio.create_task(self._shutdown_impl())
                self._shutdown_task.add_done_callback(self._consume_task_result)
            task = self._shutdown_task

        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
            except BaseException:
                pass

        shutdown_error: BaseException | None = None
        try:
            task.result()
        except BaseException as exc:
            shutdown_error = exc
        if shutdown_error is not None:
            if cancelled:
                raise asyncio.CancelledError from shutdown_error
            raise shutdown_error
        if cancelled:
            raise asyncio.CancelledError

    async def _shutdown_impl(self) -> None:
        async with self._lock:
            state = self._state
            terminal_task = self._state_terminal_task(state)
            idle_task = self._idle_unload_task

        first_error: BaseException | None = None
        failed = False
        try:
            if terminal_task is not None:
                try:
                    await asyncio.shield(terminal_task)
                except BaseException as exc:
                    failed = True
                    if first_error is None:
                        first_error = exc

            if idle_task is not None and not idle_task.done():
                try:
                    await asyncio.shield(idle_task)
                except BaseException as exc:
                    failed = True
                    if first_error is None:
                        first_error = exc

            while True:
                async with self._lock:
                    reap = [t for t in self._reap_tasks if not t.done()]
                    has_active = bool(self._active)
                if not has_active and not reap:
                    break
                if reap:
                    await asyncio.gather(
                        *(asyncio.shield(t) for t in reap),
                        return_exceptions=True,
                    )
                else:
                    await asyncio.sleep(0.01)

            if self._retire_sessions is not None:
                try:
                    await self._retire_sessions()
                except BaseException as exc:
                    failed = True
                    if first_error is None:
                        first_error = exc
        finally:
            try:
                await self._shutdown_pools()
            except BaseException as exc:
                failed = True
                if first_error is None:
                    first_error = exc
            async with self._lock:
                _per_pool, snapshot = await self._snapshot_pools()
                pool_unknown = bool(snapshot.get("cleanup_failed"))
                if isinstance(self._state, ShuttingDown):
                    self._transition_locked(
                        Closed(
                            gate=self._state.previous_gate,
                            terminal=self._state.previous_terminal,
                            unknown=(
                                self._state.previous_unknown or failed or pool_unknown
                            ),
                            terminal_identity=self._state.terminal_identity,
                            terminal_task=self._state.terminal_task,
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=self._state.generation,
                        )
                    )
        if first_error is not None:
            raise first_error

    async def _execute_reset(
        self,
        control_epoch: str,
        bound_identity: BoundLifecycleIdentity,
    ) -> LifecycleResetResponse:
        try:
            if self._retire_sessions is not None:
                await self._retire_sessions()
            count = await self._unload_all_pools(reason="manual", force_cleanup=True)
            per_pool, snapshot = await self._snapshot_pools()
            if not self._pool_is_trusted_empty(snapshot):
                raise RuntimeError(
                    "full-pool reset did not produce trusted empty state"
                )
        except BaseException as exc:
            async with self._lock:
                if isinstance(self._state, LegacyCleaning):
                    self._transition_locked(
                        Unknown(
                            gate=LifecycleGate.LEGACY,
                            unmanaged_tainted=True,
                            identity=bound_identity,
                            control_epoch=control_epoch,
                            generation=None,
                            last_mode=self._state.last_mode,
                            last_reset=self._state.last_reset,
                        )
                    )
            raise LifecycleHTTPError(
                LifecycleErrorCode.UNLOAD_FAILED,
                message=str(exc),
            ) from exc

        async with self._lock:
            if isinstance(self._state, LegacyCleaning):
                self._transition_locked(
                    LegacyIdle(
                        unmanaged_tainted=False,
                        identity=bound_identity,
                        control_epoch=control_epoch,
                        generation=None,
                        generation_open=False,
                        last_mode=self._state.last_mode,
                        last_reset=self._state.last_reset,
                    )
                )
            residency = self._build_residency_locked(per_pool, snapshot)
            return LifecycleResetResponse(
                control_epoch=control_epoch,
                unloaded=True,
                unloaded_count=count,
                residency=residency,
            )

    async def _execute_managed_unload(
        self,
        generation: str,
    ) -> ManagedUnloadResponse:
        try:
            if self._retire_sessions is not None:
                await self._retire_sessions()
            count = await self._unload_all_pools(reason="manual", force_cleanup=True)
            per_pool, snapshot = await self._snapshot_pools()
            if not self._pool_is_trusted_empty(snapshot):
                raise RuntimeError("managed unload did not produce trusted empty state")
        except BaseException as exc:
            async with self._lock:
                if isinstance(self._state, EnforceUnloading):
                    self._transition_locked(
                        Unknown(
                            gate=LifecycleGate.ENFORCE,
                            unmanaged_tainted=False,
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=self._state.generation,
                            last_mode=self._state.last_mode,
                            last_reset=None,
                        )
                    )
            raise LifecycleHTTPError(
                LifecycleErrorCode.UNLOAD_FAILED,
                message=str(exc),
            ) from exc

        async with self._lock:
            if (
                not isinstance(self._state, EnforceUnloading)
                or self._state.generation != generation
            ):
                if isinstance(self._state, EnforceUnloading):
                    self._transition_locked(
                        Unknown(
                            gate=LifecycleGate.ENFORCE,
                            unmanaged_tainted=False,
                            identity=self._state.identity,
                            control_epoch=self._state.control_epoch,
                            generation=self._state.generation,
                            last_mode=self._state.last_mode,
                            last_reset=None,
                        )
                    )
                raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_CONFLICT)
            self._transition_locked(
                EnforceIdle(
                    identity=self._state.identity,
                    control_epoch=self._state.control_epoch,
                    generation=generation,
                    last_mode=self._state.last_mode,
                    last_unload=self._state.active_unload,
                )
            )
            residency = self._build_residency_locked(per_pool, snapshot)
            return ManagedUnloadResponse(
                generation=generation,
                unloaded=True,
                unloaded_count=count,
                residency=residency,
            )

    def _build_residency_locked(
        self,
        per_pool: Mapping[str, dict[str, Any]],
        snapshot: dict[str, Any],
    ) -> BackendResidency:
        builders = int(snapshot["builders"])
        borrowers = int(snapshot["borrowers"])
        gpu_loaded = snapshot["gpu_resident"]
        if gpu_loaded is False and (builders or borrowers):
            gpu_loaded = None

        st = self._state
        draining = False

        if (
            isinstance(st, (Unknown, TerminalFailed))
            or (isinstance(st, Closed) and st.unknown)
            or snapshot["cleanup_failed"]
        ):
            state = LifecycleState.UNKNOWN
            gpu_loaded = None
        elif (
            isinstance(
                st,
                (
                    LegacyCleaning,
                    EnforceUnloading,
                    TerminalUnloading,
                    ShuttingDown,
                ),
            )
            or snapshot["cleanup_in_progress"]
        ):
            state = LifecycleState.UNLOADING
            gpu_loaded = None
        elif isinstance(st, (EnforceDraining, TerminalDraining, Terminated)) or (
            isinstance(st, Closed) and st.terminal
        ):
            state = LifecycleState.DRAINING
            draining = True
        elif builders:
            state = LifecycleState.LOADING
        elif snapshot["current_size"]:
            state = (
                LifecycleState.UNKNOWN
                if gpu_loaded is None
                else LifecycleState.RESIDENT
            )
        elif gpu_loaded is None:
            state = LifecycleState.UNKNOWN
        else:
            state = LifecycleState.UNLOADED

        pools_residency: dict[str, PoolResidency] = {}
        for pid, ps in per_pool.items():
            p_builders = int(ps["builders"])
            p_borrowers = int(ps["borrowers"])
            p_gpu = ps["gpu_resident"]
            if p_gpu is False and (p_builders or p_borrowers):
                p_gpu = None
            if (
                state in {LifecycleState.UNKNOWN, LifecycleState.UNLOADING}
                or ps["cleanup_failed"]
                or ps["cleanup_in_progress"]
            ):
                p_resident: bool | None = None
            elif ps["current_size"] == 0 and p_builders == 0 and p_gpu is False:
                p_resident = False
            else:
                p_resident = p_gpu
            pools_residency[pid] = PoolResidency(
                resident=p_resident,
                device=ps["device"],
                provider=ps.get("provider"),
            )

        evictable = (
            self._evictable_verified
            and isinstance(st, EnforceOpen)
            and state is LifecycleState.RESIDENT
            and gpu_loaded is True
        )
        return BackendResidency(
            state=state,
            gpu_loaded=gpu_loaded,
            active_requests=len(self._active),
            builders=builders,
            borrowers=borrowers,
            draining=draining,
            evictable=evictable,
            generation=self._state_generation(st),
            pools=pools_residency,
            boot_id=self._boot_id,
            lifecycle_gate=self._state_gate(st),
            control_epoch=self._state_control_epoch(st),
            identity=self._state_identity(st),
        )

    def _mode_response_locked(
        self,
        per_pool: Mapping[str, dict[str, Any]],
        snapshot: dict[str, Any],
    ) -> LifecycleModeResponse:
        epoch = self._state_control_epoch(self._state)
        assert epoch is not None
        return LifecycleModeResponse(
            gate=self._state_gate(self._state),
            control_epoch=epoch,
            residency=self._build_residency_locked(per_pool, snapshot),
        )

    def _drain_response_locked(
        self,
        per_pool: Mapping[str, dict[str, Any]],
        snapshot: dict[str, Any],
        *,
        draining: bool,
    ) -> DrainTransitionResponse:
        gen = self._state_generation(self._state)
        assert gen is not None
        active_requests = len(self._active)
        ready = (
            draining
            and active_requests == 0
            and snapshot["builders"] == 0
            and snapshot["borrowers"] == 0
        )
        return DrainTransitionResponse(
            generation=gen,
            draining=draining,
            active_requests=active_requests,
            ready_to_unload=ready,
            residency=self._build_residency_locked(per_pool, snapshot),
        )

    def _transition_claims(
        self,
        scope: AdmissionScope,
        body_generation: str,
        generation_header: str | None,
        token: str | None,
    ) -> tuple[AdmissionTokenClaims, str]:
        try:
            canonical_body = validate_canonical_positive_int64(body_generation)
        except (TypeError, ValueError) as exc:
            raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_INVALID) from exc
        canonical_header = self._parse_generation(generation_header)
        claims = self._decode_token(token)
        if canonical_body != canonical_header or claims.generation != canonical_body:
            raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_MISMATCH)
        if claims.scope is not scope:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        return claims, canonical_body

    @staticmethod
    def _parse_generation(value: str | None) -> str:
        try:
            return validate_canonical_positive_int64(value)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_INVALID) from exc

    def _decode_token(self, token: str | None) -> AdmissionTokenClaims:
        if not self._verify_keyring:
            raise LifecycleHTTPError(
                LifecycleErrorCode.ADMISSION_DENIED,
                message="lifecycle verify keyring is not configured",
            )
        try:
            return verify_admission_token(token or "", keyring=self._verify_keyring)
        except AdmissionTokenError as exc:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED) from exc

    def _validate_control_claim_locked(
        self,
        claims: AdmissionTokenClaims,
        scope: AdmissionScope,
    ) -> None:
        if (
            self._expected_identity is None
            or self._expected_identity
            != BoundLifecycleIdentity(
                backend_registry_id=claims.backend_registry_id,
                gpu_resource_id=claims.gpu_resource_id,
            )
        ):
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        if claims.scope is not scope or claims.boot_id != self._boot_id:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        current_id = self._state_identity(self._state)
        if current_id is not None and not self._identity_matches(claims):
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)

    def _validate_bound_claim_locked(
        self,
        claims: AdmissionTokenClaims,
        scope: AdmissionScope,
    ) -> None:
        current_id = self._state_identity(self._state)
        if (
            claims.scope is not scope
            or claims.boot_id != self._boot_id
            or current_id is None
            or not self._identity_matches(claims)
            or claims.control_epoch != self._state_control_epoch(self._state)
        ):
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)

    def _validate_enforced_transition_locked(
        self,
        claims: AdmissionTokenClaims,
        scope: AdmissionScope,
    ) -> None:
        if self._state_gate(self._state) is not LifecycleGate.ENFORCE:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        self._validate_bound_claim_locked(claims, scope)

    @staticmethod
    def _require_claim_generation(
        claims: AdmissionTokenClaims,
        generation: str,
    ) -> None:
        if claims.generation != generation:
            raise LifecycleHTTPError(LifecycleErrorCode.GENERATION_MISMATCH)

    def _bound_identity_from_claims(
        self,
        claims: AdmissionTokenClaims,
    ) -> BoundLifecycleIdentity:
        identity = BoundLifecycleIdentity(
            backend_registry_id=claims.backend_registry_id,
            gpu_resource_id=claims.gpu_resource_id,
        )
        current = self._state_identity(self._state)
        if current is not None and current != identity:
            raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED)
        return identity

    def _identity_matches(self, claims: AdmissionTokenClaims) -> bool:
        return self._state_identity(self._state) == BoundLifecycleIdentity(
            backend_registry_id=claims.backend_registry_id,
            gpu_resource_id=claims.gpu_resource_id,
        )

    def _consume_jti_locked(
        self,
        claims: AdmissionTokenClaims,
        fingerprint: Fingerprint,
        *,
        workload: bool,
    ) -> None:
        self._prune_jtis_locked()
        previous = self._jti_records.get(claims.jti)
        if previous is not None:
            if workload or previous.workload or previous.fingerprint != fingerprint:
                raise LifecycleHTTPError(
                    LifecycleErrorCode.ADMISSION_DENIED,
                    message="admission token replay was rejected",
                )
            return
        self._jti_records[claims.jti] = _JTIRecord(
            fingerprint=fingerprint,
            expires_at=claims.exp,
            workload=workload,
        )

    def _prune_jtis_locked(self) -> None:
        now = int(time.time())
        active_ids = set(self._active)
        for jti, record in list(self._jti_records.items()):
            if record.expires_at < now and jti not in active_ids:
                self._jti_records.pop(jti, None)

    @staticmethod
    def _fingerprint(*parts: Any) -> Fingerprint:
        normalized: list[Any] = []
        for part in parts:
            if isinstance(part, AdmissionTokenClaims):
                normalized.extend(
                    (
                        part.scope.value,
                        part.backend_registry_id,
                        part.gpu_resource_id,
                        part.boot_id,
                        part.generation,
                        part.control_epoch,
                        part.owner,
                        part.operation,
                    )
                )
            else:
                normalized.append(part)
        return tuple(normalized)

    @staticmethod
    def _pool_is_active(snapshot: dict[str, Any]) -> bool:
        return bool(
            snapshot["builders"]
            or snapshot["borrowers"]
            or snapshot["waiters"]
            or snapshot["cleanup_in_progress"]
        )

    @classmethod
    def _pool_is_trusted_empty(cls, snapshot: dict[str, Any]) -> bool:
        return bool(
            snapshot["current_size"] == 0
            and not cls._pool_is_active(snapshot)
            and not snapshot["cleanup_failed"]
            and snapshot["gpu_resident"] is False
        )

    @staticmethod
    def _consume_task_result(task: asyncio.Task[Any]) -> None:
        if not task.cancelled():
            task.exception()


__all__ = [
    "Closed",
    "EnforceDraining",
    "EnforceIdle",
    "EnforceOpen",
    "EnforceUnloading",
    "LIFECYCLE_TRANSITIONS",
    "LegacyCleaning",
    "LegacyIdle",
    "LifecyclePool",
    "LifecycleStateVariant",
    "ManagedGpuLifecycle",
    "ShuttingDown",
    "TerminalDraining",
    "TerminalFailed",
    "TerminalUnloading",
    "Terminated",
    "Unknown",
    "WorkloadOperation",
]

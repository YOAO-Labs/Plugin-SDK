from __future__ import annotations

import asyncio
import logging
import secrets
import sys
import time
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from enum import Enum
from typing import Any, Generic, TypeVar

from .managed_pool import ResourceLease, _PoolEntryRetired

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


logger = logging.getLogger("yoao_plugin_sdk.inference.runtime.tracker-sessions")

ResourceT = TypeVar("ResourceT")
StateT = TypeVar("StateT")
ResultT = TypeVar("ResultT")


class SessionPhase(StrEnum):
    """Explicit lifecycle phase of a single tracker session."""

    OPENING = "opening"
    ACTIVE = "active"
    CLOSING = "closing"
    CLOSED = "closed"


class OwnedCleanupPhase(StrEnum):
    """Explicit cleanup lifecycle phase of a pool-attached session state."""

    LIVE = "live"
    RETIRED = "retired"
    CLEANING = "cleaning"
    CLEANED = "cleaned"
    POISONED = "poisoned"


class ManagerPhase(StrEnum):
    """Explicit lifecycle phase of a TrackerSessionManager."""

    RUNNING = "running"
    SHUTTING_DOWN = "shutting_down"
    CLOSED = "closed"


SESSION_TRANSITIONS: dict[SessionPhase, frozenset[SessionPhase]] = {
    SessionPhase.OPENING: frozenset(
        {SessionPhase.ACTIVE, SessionPhase.CLOSING, SessionPhase.CLOSED}
    ),
    SessionPhase.ACTIVE: frozenset({SessionPhase.CLOSING, SessionPhase.CLOSED}),
    SessionPhase.CLOSING: frozenset({SessionPhase.CLOSED}),
    SessionPhase.CLOSED: frozenset(),
}

OWNED_CLEANUP_TRANSITIONS: dict[OwnedCleanupPhase, frozenset[OwnedCleanupPhase]] = {
    OwnedCleanupPhase.LIVE: frozenset(
        {OwnedCleanupPhase.RETIRED, OwnedCleanupPhase.CLEANING}
    ),
    OwnedCleanupPhase.RETIRED: frozenset({OwnedCleanupPhase.CLEANING}),
    OwnedCleanupPhase.CLEANING: frozenset(
        {OwnedCleanupPhase.CLEANED, OwnedCleanupPhase.POISONED}
    ),
    OwnedCleanupPhase.CLEANED: frozenset(),
    OwnedCleanupPhase.POISONED: frozenset(),
}

MANAGER_TRANSITIONS: dict[ManagerPhase, frozenset[ManagerPhase]] = {
    ManagerPhase.RUNNING: frozenset({ManagerPhase.SHUTTING_DOWN}),
    ManagerPhase.SHUTTING_DOWN: frozenset({ManagerPhase.CLOSED}),
    ManagerPhase.CLOSED: frozenset(),
}


async def _await_completion(future: asyncio.Future[ResultT]) -> ResultT:
    """Keep the caller alive until its owned work settles, even on cancellation."""
    cancellation: asyncio.CancelledError | None = None
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError as exc:
            if future.cancelled():
                raise
            cancellation = cancellation or exc
        except BaseException:
            if not future.done():
                raise
    if cancellation is not None:
        try:
            future.result()
        except BaseException as exc:
            if exc is not cancellation:
                raise cancellation from exc
        raise cancellation
    return future.result()


class TrackerSessionLost(KeyError):
    pass


@dataclass(slots=True)
class _Command(Generic[ResourceT, StateT]):
    run: Callable[[ResourceT, StateT], Awaitable[Any]]
    future: asyncio.Future[Any]


@dataclass(slots=True)
class _Session(Generic[ResourceT, StateT]):
    binding: tuple[str, ...]
    queue: asyncio.Queue[_Command[ResourceT, StateT] | None]
    task: asyncio.Task[None]
    last_used_at: float
    phase: SessionPhase = SessionPhase.OPENING
    in_flight: int = 0

    def transition(self, target: SessionPhase) -> None:
        allowed = SESSION_TRANSITIONS.get(self.phase, frozenset())
        if target not in allowed:
            raise RuntimeError(
                f"illegal session transition {self.phase.value!r} -> {target.value!r}"
            )
        self.phase = target


@dataclass(frozen=True, slots=True)
class _OwnedPayload(Generic[ResourceT, StateT]):
    lease: ResourceLease[Any, Any]
    resource: ResourceT
    state: StateT
    close: Callable[[ResourceT, StateT], Awaitable[None]]
    invalidate: Callable[[], None]


class _OwnedState(Generic[ResourceT, StateT]):
    """The pool artifact roots the state until its one cleanup has succeeded."""

    def __init__(
        self,
        lease: ResourceLease[Any, Any],
        resource: ResourceT,
        state: StateT,
        close: Callable[[ResourceT, StateT], Awaitable[None]],
        invalidate: Callable[[], None],
    ) -> None:
        self._payload: _OwnedPayload[ResourceT, StateT] | None = _OwnedPayload(
            lease=lease,
            resource=resource,
            state=state,
            close=close,
            invalidate=invalidate,
        )
        self._phase: OwnedCleanupPhase = OwnedCleanupPhase.LIVE
        self._retired: bool = False
        self._cleanup_task: asyncio.Task[None] | None = None
        self._poison_error: BaseException | None = None

    @property
    def phase(self) -> OwnedCleanupPhase:
        return self._phase

    @property
    def retired(self) -> bool:
        return self._retired

    @property
    def poisoned(self) -> bool:
        return self._phase is OwnedCleanupPhase.POISONED

    def _transition_phase(self, target: OwnedCleanupPhase) -> None:
        allowed = OWNED_CLEANUP_TRANSITIONS.get(self._phase, frozenset())
        if target not in allowed:
            raise RuntimeError(
                f"illegal owned cleanup transition "
                f"{self._phase.value!r} -> {target.value!r}"
            )
        self._phase = target

    def invalidate(self) -> None:
        self._retired = True
        if self._phase is OwnedCleanupPhase.LIVE:
            self._transition_phase(OwnedCleanupPhase.RETIRED)
        payload = self._payload
        if payload is not None:
            payload.invalidate()

    async def cleanup(self) -> None:
        if self._phase is OwnedCleanupPhase.CLEANED:
            return
        if self._phase is OwnedCleanupPhase.POISONED:
            assert self._poison_error is not None
            raise self._poison_error
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup())
        await _await_completion(self._cleanup_task)

    async def _cleanup(self) -> None:
        self._transition_phase(OwnedCleanupPhase.CLEANING)
        payload = self._payload
        if payload is None:
            self._transition_phase(OwnedCleanupPhase.CLEANED)
            return
        try:
            await payload.close(payload.resource, payload.state)
            if getattr(payload.lease.resource, "cleanup_uncertain", False) is True:
                raise RuntimeError("tracker session cleanup is uncertain")
        except BaseException as exc:
            payload.lease._mark_cleanup_uncertain()
            self._poison_error = exc
            self._transition_phase(OwnedCleanupPhase.POISONED)
            raise
        payload.lease._detach_owned_state(self)
        self._payload = None
        self._transition_phase(OwnedCleanupPhase.CLEANED)


class TrackerSessionManager(Generic[ResourceT, StateT]):
    """Keep opaque state on its exact pool entry, borrowing only for dispatches."""

    def __init__(self, *, ttl_seconds: float = 300.0) -> None:
        self._ttl_seconds = ttl_seconds
        self._phase: ManagerPhase = ManagerPhase.RUNNING
        self._sessions: dict[str, _Session[ResourceT, StateT]] = {}
        self._shutdown_task: asyncio.Task[None] | None = None
        self._expiry_task: asyncio.Task[None] | None = None

    @property
    def phase(self) -> ManagerPhase:
        return self._phase

    @property
    def active_count(self) -> int:
        return sum(
            1
            for session in self._sessions.values()
            if session.phase in {SessionPhase.OPENING, SessionPhase.ACTIVE}
        )

    def _transition_manager(self, target: ManagerPhase) -> None:
        allowed = MANAGER_TRANSITIONS.get(self._phase, frozenset())
        if target not in allowed:
            raise RuntimeError(
                f"illegal session manager transition "
                f"{self._phase.value!r} -> {target.value!r}"
            )
        self._phase = target

    def _owner_finished(
        self,
        token: str,
        ready: asyncio.Future[None],
        task: asyncio.Task[None],
    ) -> None:
        failure = asyncio.CancelledError() if task.cancelled() else task.exception()
        if not ready.done():
            ready.set_exception(failure or TrackerSessionLost(token))
        session = self._sessions.pop(token, None)
        if session is not None and session.phase is not SessionPhase.CLOSED:
            session.transition(SessionPhase.CLOSED)

    async def start(
        self,
        *,
        binding: tuple[str, ...],
        borrow: Callable[
            [], AbstractAsyncContextManager[tuple[ResourceLease[Any, Any], ResourceT]]
        ],
        open_session: Callable[[ResourceT], Awaitable[StateT]],
        close_session: Callable[[ResourceT, StateT], Awaitable[None]],
    ) -> str:
        if self._phase is not ManagerPhase.RUNNING:
            raise TrackerSessionLost("session manager is not running")
        token = secrets.token_urlsafe(32)
        ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        queue: asyncio.Queue[_Command[ResourceT, StateT] | None] = asyncio.Queue()
        task = asyncio.create_task(
            self._serve(token, borrow, open_session, close_session, queue, ready)
        )
        session = _Session(
            binding=binding,
            queue=queue,
            task=task,
            last_used_at=time.monotonic(),
            phase=SessionPhase.OPENING,
            in_flight=1,
        )
        task.add_done_callback(
            lambda owner: self._owner_finished(token, ready, owner)
        )
        self._sessions[token] = session
        try:
            await _await_completion(ready)
            if (
                self._phase is not ManagerPhase.RUNNING
                or session.phase is not SessionPhase.ACTIVE
                or token not in self._sessions
            ):
                raise TrackerSessionLost(token)
        except BaseException:
            self._begin_close(session)
            await _await_completion(asyncio.gather(task, return_exceptions=True))
            raise
        finally:
            session.in_flight -= 1
            session.last_used_at = time.monotonic()
        return token

    async def call(
        self,
        token: str,
        binding: tuple[str, ...],
        run: Callable[[ResourceT, StateT], Awaitable[ResultT]],
    ) -> ResultT:
        session = self._get(token, binding)
        future: asyncio.Future[ResultT] = asyncio.get_running_loop().create_future()
        session.last_used_at = time.monotonic()
        session.in_flight += 1
        try:
            session.queue.put_nowait(_Command(run=run, future=future))
            return await _await_completion(future)
        finally:
            session.in_flight -= 1
            session.last_used_at = time.monotonic()

    async def close(self, token: str, binding: tuple[str, ...]) -> None:
        session = self._get(token, binding)
        self._begin_close(session)
        await _await_completion(session.task)

    @staticmethod
    def _begin_close(session: _Session[ResourceT, StateT]) -> None:
        if session.phase in {SessionPhase.OPENING, SessionPhase.ACTIVE}:
            session.transition(SessionPhase.CLOSING)
            if not session.task.done():
                session.queue.put_nowait(None)

    async def _wait_closed(self, sessions: list[_Session[ResourceT, StateT]]) -> None:
        if not sessions:
            return
        results = await _await_completion(
            asyncio.gather(
                *(session.task for session in sessions), return_exceptions=True
            )
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def expire(self) -> int:
        if self._phase is not ManagerPhase.RUNNING:
            return 0
        cutoff = time.monotonic() - self._ttl_seconds
        expired = [
            session
            for session in self._sessions.values()
            if session.phase is SessionPhase.ACTIVE
            and session.in_flight == 0
            and session.last_used_at <= cutoff
        ]
        for session in expired:
            self._begin_close(session)
        await self._wait_closed(expired)
        return len(expired)

    def start_expiry_loop(
        self,
        *,
        interval_seconds: float | None = None,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> asyncio.Task[None]:
        """Start an independent background TTL expiration loop.

        Runs independently of model idle-unload settings so expired tracker
        sessions are still reclaimed when ``IDLE_UNLOAD_SECONDS=0``.
        """
        if self._phase is not ManagerPhase.RUNNING:
            raise TrackerSessionLost("session manager is not running")
        if self._expiry_task is not None and not self._expiry_task.done():
            return self._expiry_task
        interval = (
            interval_seconds
            if interval_seconds is not None
            else (
                max(0.5, min(self._ttl_seconds / 2.0, 30.0))
                if self._ttl_seconds > 0
                else 1.0
            )
        )
        if interval <= 0:
            raise ValueError("interval_seconds must be positive")

        async def _loop() -> None:
            while self._phase is ManagerPhase.RUNNING:
                await asyncio.sleep(interval)
                if self._phase is not ManagerPhase.RUNNING:
                    break
                try:
                    await self.expire()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    if on_error is not None:
                        on_error(exc)
                    else:
                        logger.warning("tracker session expiry failed: %s", exc)

        self._expiry_task = asyncio.create_task(_loop())
        return self._expiry_task

    async def stop_expiry_loop(self) -> None:
        task = self._expiry_task
        self._expiry_task = None
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def shutdown(self) -> None:
        """Close current owners after fencing new admission."""
        if self._phase is ManagerPhase.RUNNING:
            self._transition_manager(ManagerPhase.SHUTTING_DOWN)
        if self._shutdown_task is None:
            self._shutdown_task = asyncio.create_task(self._shutdown_impl())
        await _await_completion(self._shutdown_task)

    async def _shutdown_impl(self) -> None:
        try:
            await self.stop_expiry_loop()
            sessions = list(self._sessions.values())
            for session in sessions:
                self._begin_close(session)
            await self._wait_closed(sessions)
        finally:
            if self._phase is ManagerPhase.SHUTTING_DOWN:
                self._transition_manager(ManagerPhase.CLOSED)

    def _get(self, token: str, binding: tuple[str, ...]) -> _Session[ResourceT, StateT]:
        if self._phase is not ManagerPhase.RUNNING:
            raise TrackerSessionLost(token)
        session = self._sessions.get(token)
        if (
            session is None
            or session.binding != binding
            or session.phase is not SessionPhase.ACTIVE
            or session.task.done()
        ):
            raise TrackerSessionLost(token)
        return session

    def _invalidate(self, token: str) -> None:
        session = self._sessions.get(token)
        if session is not None:
            self._begin_close(session)

    async def _serve(
        self,
        token: str,
        borrow: Callable[
            [], AbstractAsyncContextManager[tuple[ResourceLease[Any, Any], ResourceT]]
        ],
        open_session: Callable[[ResourceT], Awaitable[StateT]],
        close_session: Callable[[ResourceT, StateT], Awaitable[None]],
        queue: asyncio.Queue[_Command[ResourceT, StateT] | None],
        ready: asyncio.Future[None],
    ) -> None:
        session = self._sessions.get(token)
        owned: _OwnedState[ResourceT, StateT] | None = None
        if session is None:
            if not ready.done():
                ready.set_exception(TrackerSessionLost(token))
            return
        try:
            async with borrow() as (lease, resource):
                state = await open_session(resource)
                owned = _OwnedState(
                    lease,
                    resource,
                    state,
                    close_session,
                    lambda: self._invalidate(token),
                )
                lease._attach_owned_state(owned)
            # Do not retain callback wrappers or model roots in this coroutine.
            del lease, resource, state, borrow, open_session, close_session
            if (
                owned.retired
                or session.phase is not SessionPhase.OPENING
                or self._phase is not ManagerPhase.RUNNING
            ):
                if session.phase is SessionPhase.OPENING:
                    session.transition(SessionPhase.CLOSING)
                if not ready.done():
                    ready.set_exception(TrackerSessionLost(token))
                return
            session.transition(SessionPhase.ACTIVE)
            if not ready.done():
                ready.set_result(None)
            while True:
                command = await queue.get()
                if command is None:
                    if session.phase is SessionPhase.ACTIVE:
                        session.transition(SessionPhase.CLOSING)
                    break
                if owned.retired or session.phase is not SessionPhase.ACTIVE:
                    if session.phase is SessionPhase.ACTIVE:
                        session.transition(SessionPhase.CLOSING)
                    command.future.set_exception(TrackerSessionLost(token))
                    break
                payload = owned._payload
                if payload is None:
                    if session.phase is SessionPhase.ACTIVE:
                        session.transition(SessionPhase.CLOSING)
                    command.future.set_exception(TrackerSessionLost(token))
                    break
                try:
                    async with payload.lease._borrow_entry():
                        result = await command.run(payload.resource, payload.state)
                except _PoolEntryRetired:
                    del payload
                    if session.phase is SessionPhase.ACTIVE:
                        session.transition(SessionPhase.CLOSING)
                    if not command.future.done():
                        command.future.set_exception(TrackerSessionLost(token))
                    break
                except BaseException as exc:
                    del payload
                    if session.phase is SessionPhase.ACTIVE:
                        session.transition(SessionPhase.CLOSING)
                    if not command.future.done():
                        command.future.set_exception(exc)
                    break
                del payload
                if not command.future.done():
                    command.future.set_result(result)
                del command, result
        except BaseException as exc:
            if session.phase in {SessionPhase.OPENING, SessionPhase.ACTIVE}:
                session.transition(SessionPhase.CLOSING)
            if not ready.done():
                ready.set_exception(exc)
            else:
                raise
        finally:
            if session.phase in {SessionPhase.OPENING, SessionPhase.ACTIVE}:
                session.transition(SessionPhase.CLOSING)
            try:
                if owned is not None:
                    if owned.retired:
                        await owned.cleanup()
                    else:
                        payload = owned._payload
                        if payload is None:
                            await owned.cleanup()
                        else:
                            lease = payload.lease
                            del payload
                            try:
                                async with lease._borrow_entry(for_cleanup=True):
                                    del lease
                                    await owned.cleanup()
                            except _PoolEntryRetired:
                                await owned.cleanup()
            finally:
                if session.phase is not SessionPhase.CLOSED:
                    session.transition(SessionPhase.CLOSED)
                while not queue.empty():
                    command = queue.get_nowait()
                    if command is not None and not command.future.done():
                        command.future.set_exception(TrackerSessionLost(token))


__all__ = [
    "MANAGER_TRANSITIONS",
    "ManagerPhase",
    "OWNED_CLEANUP_TRANSITIONS",
    "OwnedCleanupPhase",
    "SESSION_TRANSITIONS",
    "SessionPhase",
    "TrackerSessionLost",
    "TrackerSessionManager",
]

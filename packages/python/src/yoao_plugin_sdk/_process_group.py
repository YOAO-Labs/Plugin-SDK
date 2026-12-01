"""Shared explicit subprocess-group lifecycle state machine (pure stdlib).

Prevents PID-reuse hazards (never sends ``os.killpg`` after ``poll() is not None``)
and bounds reaping with a hard timeout so orphaned pipes or uninterruptible
children cannot hang verifiers or dev servers forever.
"""

from __future__ import annotations

from enum import Enum
import os
import signal
import subprocess
import sys
from typing import Any

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


class _ProcessGroupState(StrEnum):
    RUNNING = "running"
    TERMINATING = "terminating"
    KILLED = "killed"
    REAPED = "reaped"


_PROCESS_GROUP_TRANSITIONS: dict[
    _ProcessGroupState, frozenset[_ProcessGroupState]
] = {
    _ProcessGroupState.RUNNING: frozenset(
        {
            _ProcessGroupState.TERMINATING,
            _ProcessGroupState.KILLED,
            _ProcessGroupState.REAPED,
        }
    ),
    _ProcessGroupState.TERMINATING: frozenset(
        {
            _ProcessGroupState.KILLED,
            _ProcessGroupState.REAPED,
        }
    ),
    _ProcessGroupState.KILLED: frozenset({_ProcessGroupState.REAPED}),
    _ProcessGroupState.REAPED: frozenset(),
}


class _ManagedProcessGroup:
    """Explicit ``RUNNING -> TERMINATING -> KILLED -> REAPED`` process-group guard."""

    def __init__(
        self,
        proc: subprocess.Popen[Any],
        *,
        new_session: bool = (os.name == "posix"),
        reap_timeout: float = 5.0,
    ) -> None:
        self.proc = proc
        self._new_session = bool(new_session)
        self._reap_timeout = float(reap_timeout)
        self._state: _ProcessGroupState = _ProcessGroupState.RUNNING
        if self.proc.poll() is not None:
            self._state = _ProcessGroupState.REAPED

    @property
    def state(self) -> _ProcessGroupState:
        if (
            self._state is not _ProcessGroupState.REAPED
            and self.proc.poll() is not None
        ):
            self._state = _ProcessGroupState.REAPED
        return self._state

    def _transition(self, target: _ProcessGroupState) -> None:
        if target is self._state:
            return
        allowed = _PROCESS_GROUP_TRANSITIONS[self._state]
        if target not in allowed:
            raise RuntimeError(
                f"Illegal process group transition {self._state.value!r} -> {target.value!r}"
            )
        self._state = target

    def mark_reaped(self) -> None:
        if self._state is not _ProcessGroupState.REAPED:
            self._transition(_ProcessGroupState.REAPED)

    def _posix_pgid(self) -> int | None:
        if os.name != "posix" or not self._new_session:
            return None
        pid = getattr(self.proc, "pid", None)
        if type(pid) is int and pid > 0:
            return pid
        return None

    def _close_stdio_pipes(self) -> None:
        for stream_name in ("stdin", "stdout", "stderr"):
            stream = getattr(self.proc, stream_name, None)
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def terminate(self, sig: int = signal.SIGTERM) -> bool:
        """Send termination signal to the process group if still alive.

        Returns ``True`` only when the signal was dispatched to a live process;
        returns ``False`` if the process had already exited/been reaped.
        """
        if self._state is _ProcessGroupState.REAPED:
            return False
        if self.proc.poll() is not None:
            self.mark_reaped()
            return False

        pgid = self._posix_pgid()
        try:
            if pgid is not None:
                os.killpg(pgid, sig)
            elif sig == signal.SIGTERM and hasattr(self.proc, "terminate"):
                self.proc.terminate()
            else:
                self.proc.send_signal(sig)
        except ProcessLookupError:
            if self.proc.poll() is not None:
                self.mark_reaped()
            return False

        if self._state is _ProcessGroupState.RUNNING:
            self._transition(_ProcessGroupState.TERMINATING)
        return True

    def kill(self) -> bool:
        """Force-kill the process group with SIGKILL if still alive."""
        if self._state is _ProcessGroupState.REAPED:
            return False
        if self.proc.poll() is not None:
            self.mark_reaped()
            return False

        pgid = self._posix_pgid()
        try:
            if pgid is not None:
                os.killpg(pgid, signal.SIGKILL)
            elif hasattr(self.proc, "kill"):
                self.proc.kill()
            else:
                self.proc.terminate()
        except ProcessLookupError:
            if self.proc.poll() is not None:
                self.mark_reaped()
            return False

        if self._state in (
            _ProcessGroupState.RUNNING,
            _ProcessGroupState.TERMINATING,
        ):
            self._transition(_ProcessGroupState.KILLED)
        return True

    def reap(self, *, timeout: float | None = None) -> int | None:
        """Reap the child process with a hard timeout so cleanup never hangs."""
        hard_timeout = self._reap_timeout if timeout is None else float(timeout)
        if self._state is _ProcessGroupState.REAPED:
            return self.proc.poll()
        if self.proc.poll() is not None:
            self._close_stdio_pipes()
            self.mark_reaped()
            return self.proc.returncode

        has_pipes = (
            getattr(self.proc, "stdout", None) is not None
            or getattr(self.proc, "stderr", None) is not None
        ) and hasattr(self.proc, "communicate")
        try:
            if has_pipes:
                self.proc.communicate(timeout=hard_timeout)
            else:
                self.proc.wait(timeout=hard_timeout)
        except subprocess.TimeoutExpired:
            self._close_stdio_pipes()
            try:
                self.proc.wait(timeout=hard_timeout)
            except subprocess.TimeoutExpired:
                return self.proc.poll()

        if self.proc.poll() is not None:
            self.mark_reaped()
        return self.proc.poll()

    def terminate_and_reap(
        self,
        *,
        grace_timeout: float = 30.0,
        reap_timeout: float | None = None,
    ) -> int | None:
        """Gracefully terminate the process group, escalating to SIGKILL on timeout."""
        if self._state is _ProcessGroupState.REAPED:
            return self.proc.poll()
        if self.proc.poll() is not None:
            self._close_stdio_pipes()
            self.mark_reaped()
            return self.proc.returncode

        if not self.terminate(signal.SIGTERM):
            return self.reap(timeout=reap_timeout)
        try:
            self.proc.wait(timeout=grace_timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            return self.reap(timeout=reap_timeout)

        self._close_stdio_pipes()
        if self.proc.poll() is not None:
            self.mark_reaped()
        return self.proc.poll()

    def cleanup(self) -> None:
        """Ensure any still-live process group is killed and reaped without touching reaped PIDs."""
        if self._state is _ProcessGroupState.REAPED:
            return
        if self.proc.poll() is not None:
            self._close_stdio_pipes()
            self.mark_reaped()
            return
        self.kill()
        self.reap()


__all__ = [
    "_PROCESS_GROUP_TRANSITIONS",
    "_ManagedProcessGroup",
    "_ProcessGroupState",
]

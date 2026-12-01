"""Ownership, cancellation, capacity, and cleanup regressions for managed pools."""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref
from dataclasses import dataclass

import pytest

from yoao_plugin_sdk.inference.runtime import (
    POOL_TRANSITIONS,
    BuildArtifact,
    BuildStage,
    ManagedLruPool,
    ManagedPoolBusyError,
    PoolPhase,
    run_blocking_until_complete,
)


@dataclass
class _Resource:
    key: str
    device: str = "cpu"
    cleanup_uncertain: bool = False


@dataclass
class _Attachment:
    key: str


def _run(coro):
    return asyncio.run(coro)


def test_same_key_single_flight_and_per_entry_use_lock() -> None:
    async def scenario() -> None:
        builds = 0
        entered: list[str] = []
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        def build(key: str) -> BuildArtifact[_Resource]:
            nonlocal builds
            builds += 1
            return BuildArtifact(_Resource(key))

        pool = ManagedLruPool(1, build, str, lambda: None)

        async def use(name: str) -> None:
            async with pool.borrow("same"):
                entered.append(name)
                if name == "first":
                    first_entered.set()
                    await release_first.wait()

        first = asyncio.create_task(use("first"))
        await first_entered.wait()
        second = asyncio.create_task(use("second"))
        await asyncio.sleep(0)
        snapshot = await pool.snapshot()
        assert snapshot["borrowers"] == 2
        assert entered == ["first"]
        release_first.set()
        await asyncio.gather(first, second)
        assert entered == ["first", "second"]
        assert builds == 1
        await pool.shutdown()

    _run(scenario())


def test_active_entry_cannot_be_evicted() -> None:
    async def scenario() -> None:
        pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(_Resource(key)),
            str,
            lambda: None,
        )
        async with pool.borrow("active"):
            with pytest.raises(ManagedPoolBusyError):
                async with pool.borrow("other"):
                    pass
        await pool.shutdown()

    _run(scenario())


def test_cancelled_use_lock_waiter_releases_borrower() -> None:
    async def scenario() -> None:
        pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(_Resource(key)),
            str,
            lambda: None,
        )
        first_entered = asyncio.Event()
        release_first = asyncio.Event()

        async def first() -> None:
            async with pool.borrow("same"):
                first_entered.set()
                await release_first.wait()

        async def waiting() -> None:
            async with pool.borrow("same"):
                raise AssertionError("cancelled waiter entered use section")

        owner = asyncio.create_task(first())
        await first_entered.wait()
        waiter = asyncio.create_task(waiting())
        while (await pool.snapshot())["borrowers"] != 2:
            await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert (await pool.snapshot())["borrowers"] == 1
        release_first.set()
        await owner
        assert (await pool.snapshot())["borrowers"] == 0
        await pool.shutdown()

    _run(scenario())


def test_prestart_builder_cancel_still_cleans_evicted_root() -> None:
    async def scenario() -> None:
        attachment_cleanups: list[str] = []
        strict_cleanups = 0

        def strict_cleanup() -> None:
            nonlocal strict_cleanups
            strict_cleanups += 1

        pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(_Resource(key), (_Attachment(key),)),
            str,
            strict_cleanup,
            cleanup_attachments=lambda items: attachment_cleanups.extend(
                item.key for item in items
            ),
        )
        await pool.warmup("old")
        async with pool._lock:  # noqa: SLF001 - exact prestart cancellation regression
            builder = pool._get_or_start_builder_locked("new")  # noqa: SLF001
            builder.cancel()
        while (await pool.snapshot())["builders"]:
            await asyncio.sleep(0)
        snapshot = await pool.snapshot()
        assert attachment_cleanups == ["old"]
        assert strict_cleanups == 1
        assert snapshot["cleanup_failed"] is False
        assert snapshot["gpu_resident"] is False
        await pool.shutdown()

    _run(scenario())


def test_unload_releases_model_roots_before_allocator_cleanup() -> None:
    async def scenario() -> None:
        resource_refs: list[weakref.ReferenceType[_Resource]] = []

        def build(key: str) -> BuildArtifact[_Resource]:
            resource = _Resource(key)
            resource_refs.append(weakref.ref(resource))
            return BuildArtifact(resource)

        def strict_cleanup() -> None:
            assert all(reference() is None for reference in resource_refs)

        pool = ManagedLruPool(2, build, str, strict_cleanup)
        await pool.warmup("first")
        await pool.warmup("last")
        await pool.unload_all(reason="manual", force_cleanup=True)
        await pool.shutdown()

    _run(scenario())


def test_failed_attachment_cleanup_keeps_root_for_force_retry() -> None:
    async def scenario() -> None:
        attempts = 0
        attachment_ref: weakref.ReferenceType[_Attachment] | None = None

        def build(key: str) -> BuildArtifact[_Resource]:
            nonlocal attachment_ref
            attachment = _Attachment(key)
            attachment_ref = weakref.ref(attachment)
            return BuildArtifact(_Resource(key), (attachment,))

        def cleanup_attachments(_items: tuple[object, ...]) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("first cleanup fails")

        pool = ManagedLruPool(
            1,
            build,
            str,
            lambda: None,
            cleanup_attachments=cleanup_attachments,
        )
        await pool.warmup("model")
        with pytest.raises(RuntimeError, match="first cleanup fails"):
            await pool.unload_all(reason="manual", force_cleanup=True)
        assert attachment_ref is not None and attachment_ref() is not None
        failed = await pool.snapshot()
        assert failed["cleanup_failed"] is True
        assert failed["gpu_resident"] is None

        await pool.unload_all(reason="manual", force_cleanup=True)
        gc.collect()
        assert attempts == 2
        assert attachment_ref() is None
        recovered = await pool.snapshot()
        assert recovered["cleanup_failed"] is False
        assert recovered["gpu_resident"] is False
        await pool.shutdown()

    _run(scenario())


def test_builder_file_error_is_unknown_until_force_cleanup() -> None:
    async def scenario() -> None:
        strict_calls = 0

        def build(key: str) -> BuildArtifact[_Resource]:
            if key == "missing":
                raise FileNotFoundError(key)
            return BuildArtifact(_Resource(key))

        def strict_cleanup() -> None:
            nonlocal strict_calls
            strict_calls += 1

        pool = ManagedLruPool(1, build, str, strict_cleanup)
        with pytest.raises(FileNotFoundError):
            await pool.warmup("missing")
        failed = await pool.snapshot()
        assert failed["cleanup_failed"] is True
        assert failed["gpu_resident"] is None
        with pytest.raises(ManagedPoolBusyError):
            await pool.warmup("available")

        await pool.unload_all(reason="manual", force_cleanup=True)
        hit, _load_ms, _evicted = await pool.warmup("available")
        assert hit is False
        assert strict_calls >= 1
        await pool.shutdown()

    _run(scenario())


def test_partial_build_root_in_exception_traceback_never_reports_empty() -> None:
    async def scenario() -> None:
        retained_errors: list[FileNotFoundError] = []
        partial_ref: weakref.ReferenceType[_Resource] | None = None

        def build(_key: str) -> BuildArtifact[_Resource]:
            nonlocal partial_ref
            partial = _Resource("partial", device="cuda:0")
            partial_ref = weakref.ref(partial)
            try:
                raise FileNotFoundError("later composite component is missing")
            except FileNotFoundError as exc:
                retained_errors.append(exc)
                raise

        pool = ManagedLruPool(1, build, str, lambda: None)
        with pytest.raises(FileNotFoundError):
            await pool.warmup("composite")
        gc.collect()
        assert partial_ref is not None and partial_ref() is not None
        snapshot = await pool.snapshot()
        assert snapshot["current_size"] == 0
        assert snapshot["cleanup_failed"] is True
        assert snapshot["gpu_resident"] is None

        retained_errors.clear()
        await pool.unload_all(reason="manual", force_cleanup=True)
        await pool.shutdown()

    _run(scenario())


def test_preflight_missing_weight_does_not_start_or_poison_builder() -> None:
    async def scenario() -> None:
        builds: list[str] = []

        def preflight(key: str) -> None:
            if key == "missing":
                raise FileNotFoundError(key)

        def build(key: str) -> BuildArtifact[_Resource]:
            builds.append(key)
            return BuildArtifact(_Resource(key))

        pool = ManagedLruPool(1, build, str, lambda: None, preflight=preflight)
        with pytest.raises(FileNotFoundError):
            await pool.warmup("missing")
        snapshot = await pool.snapshot()
        assert snapshot["builders"] == 0
        assert snapshot["cleanup_failed"] is False
        assert snapshot["gpu_resident"] is False

        hit, _load_ms, _evicted = await pool.warmup("available")
        assert hit is False
        assert builds == ["available"]
        await pool.shutdown()

    _run(scenario())


def test_executor_thread_owner_is_not_a_daemon_assumption() -> None:
    """Document that cleanup callbacks may run on ordinary executor threads."""

    async def scenario() -> None:
        seen = threading.Event()
        pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(_Resource(key)),
            str,
            seen.set,
        )
        await pool.warmup("model")
        await pool.shutdown()
        assert seen.is_set()

    _run(scenario())


def test_shutdown_prestart_cancelled_builder_waits_for_retirement_without_busy_spin() -> None:
    async def scenario() -> None:
        retire_entered = threading.Event()
        release_retire = threading.Event()

        def cleanup_attachments(_items: tuple[object, ...]) -> None:
            retire_entered.set()
            assert release_retire.wait(timeout=5)

        pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(_Resource(key), (_Attachment(key),)),
            str,
            lambda: None,
            cleanup_attachments=cleanup_attachments,
        )
        await pool.warmup("old")

        prune_calls = 0
        original_prune = pool._prune_done_builders_locked  # noqa: SLF001

        def counted_prune() -> None:
            nonlocal prune_calls
            prune_calls += 1
            original_prune()

        pool._prune_done_builders_locked = counted_prune  # type: ignore[method-assign]  # noqa: SLF001

        async with pool._lock:  # noqa: SLF001
            builder = pool._get_or_start_builder_locked("new")  # noqa: SLF001
            builder.cancel()

        assert await asyncio.to_thread(retire_entered.wait, 5)
        prune_before = prune_calls
        shutdown_task = asyncio.create_task(pool.shutdown())
        await asyncio.sleep(0.05)
        assert not shutdown_task.done()
        assert pool.phase is PoolPhase.SHUTTING_DOWN
        # Waiting on _builder_retirements avoids spinning the event loop at 100% CPU.
        assert prune_calls - prune_before < 10

        release_retire.set()
        await asyncio.wait_for(shutdown_task, timeout=5)
        assert pool.phase is PoolPhase.CLOSED

    _run(scenario())


def test_cache_hit_rejects_uncertain_or_quarantined_entry() -> None:
    async def scenario() -> None:
        resource = _Resource("model")
        pool = ManagedLruPool(1, lambda _key: BuildArtifact(resource), str, lambda: None)
        async with pool.borrow("model") as lease:
            pass
        resource.cleanup_uncertain = True

        with pytest.raises(ManagedPoolBusyError):
            async with pool.borrow("model"):
                raise AssertionError("quarantined entry must not be borrowed")
        assert pool.phase is PoolPhase.QUARANTINED

        with pytest.raises(ManagedPoolBusyError):
            await pool.warmup("model")

        with pytest.raises(ManagedPoolBusyError):
            async with lease._borrow_entry():  # noqa: SLF001
                raise AssertionError("quarantined entry must not be exact-borrowed")

        await pool.unload_all(reason="manual", force_cleanup=True)
        assert pool.phase is PoolPhase.READY
        await pool.shutdown()

    _run(scenario())


def test_cancel_while_waiting_serial_lock_does_not_poison_pool() -> None:
    async def scenario() -> None:
        serial_lock = asyncio.Lock()
        builds: list[str] = []

        def build(key: str) -> BuildArtifact[_Resource]:
            builds.append(key)
            return BuildArtifact(_Resource(key))

        pool = ManagedLruPool(
            1,
            build,
            str,
            lambda: None,
            build_serial_lock=serial_lock,
        )
        await serial_lock.acquire()
        try:
            async with pool._lock:  # noqa: SLF001
                builder = pool._get_or_start_builder_locked("model")  # noqa: SLF001
            await asyncio.sleep(0)
            assert pool.build_stage("model") is BuildStage.WAITING_SERIAL_LOCK
            builder.cancel()
            with pytest.raises(asyncio.CancelledError):
                await builder
            while (await pool.snapshot())["builders"]:
                await asyncio.sleep(0)
        finally:
            serial_lock.release()

        snapshot = await pool.snapshot()
        assert snapshot["cleanup_failed"] is False
        assert snapshot["gpu_resident"] is False
        assert pool.phase is PoolPhase.READY
        assert builds == []

        hit, _load_ms, _evicted = await pool.warmup("model")
        assert hit is False
        assert builds == ["model"]
        await pool.shutdown()

    _run(scenario())


def test_cancel_during_successful_victim_eviction_does_not_poison_pool() -> None:
    async def scenario() -> None:
        entered = threading.Event()
        release = threading.Event()
        builds: list[str] = []

        def cleanup_attachments(_items: tuple[object, ...]) -> None:
            entered.set()
            assert release.wait(timeout=5)

        def build(key: str) -> BuildArtifact[_Resource]:
            builds.append(key)
            return BuildArtifact(_Resource(key), (_Attachment(key),))

        pool = ManagedLruPool(
            1,
            build,
            str,
            lambda: None,
            cleanup_attachments=cleanup_attachments,
        )
        await pool.warmup("old")
        async with pool._lock:  # noqa: SLF001
            builder = pool._get_or_start_builder_locked("new")  # noqa: SLF001
        assert await asyncio.to_thread(entered.wait, 5)
        assert pool.build_stage("new") is BuildStage.EVICTING_VICTIM
        builder.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await builder
        while (await pool.snapshot())["builders"]:
            await asyncio.sleep(0)

        snapshot = await pool.snapshot()
        assert snapshot["cleanup_failed"] is False
        assert pool.phase is PoolPhase.READY
        assert builds == ["old"]
        await pool.shutdown()

    _run(scenario())


def test_partial_multi_attachment_cleanup_never_double_closes_cleaned_item() -> None:
    async def scenario() -> None:
        closed: list[str] = []
        second_attempts = 0

        def cleanup_attachments(items: tuple[object, ...]) -> None:
            nonlocal second_attempts
            for item in items:
                assert isinstance(item, _Attachment)
                if item.key == "second":
                    second_attempts += 1
                    if second_attempts == 1:
                        raise RuntimeError("second attachment failed")
                closed.append(item.key)

        pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(
                _Resource(key), (_Attachment("first"), _Attachment("second"))
            ),
            str,
            lambda: None,
            cleanup_attachments=cleanup_attachments,
        )
        await pool.warmup("model")
        with pytest.raises(RuntimeError, match="second attachment failed"):
            await pool.unload_all(reason="manual", force_cleanup=True)
        assert pool.phase is PoolPhase.QUARANTINED
        assert closed == ["first"]

        await pool.unload_all(reason="manual", force_cleanup=True)
        assert pool.phase is PoolPhase.READY
        assert closed == ["first", "second"]
        await pool.shutdown()

    _run(scenario())


def test_shutdown_rejects_borrow_and_warmup_during_and_after_close() -> None:
    async def scenario() -> None:
        pool = ManagedLruPool(
            2,
            lambda key: BuildArtifact(_Resource(key)),
            str,
            lambda: None,
            provider_of=lambda _res: "CPUExecutionProvider",
        )
        await pool.warmup("cached")
        assert (await pool.snapshot())["provider"] == "CPUExecutionProvider"

        entered = asyncio.Event()
        release = asyncio.Event()

        async def hold_borrow() -> None:
            async with pool.borrow("cached"):
                entered.set()
                await release.wait()

        holder = asyncio.create_task(hold_borrow())
        await entered.wait()
        shutting_down = asyncio.create_task(pool.shutdown())
        while pool.phase is not PoolPhase.SHUTTING_DOWN:
            await asyncio.sleep(0)

        for action in (
            lambda: pool.warmup("cached"),
            lambda: pool.warmup("new"),
        ):
            with pytest.raises(ManagedPoolBusyError):
                await action()
        with pytest.raises(ManagedPoolBusyError):
            async with pool.borrow("cached"):
                pass
        with pytest.raises(ManagedPoolBusyError):
            async with pool.borrow("new"):
                pass

        release.set()
        await holder
        await shutting_down
        assert pool.phase is PoolPhase.CLOSED

        with pytest.raises(ManagedPoolBusyError):
            await pool.warmup("cached")
        with pytest.raises(ManagedPoolBusyError):
            async with pool.borrow("new"):
                pass
        with pytest.raises(ManagedPoolBusyError):
            await pool.unload_all(reason="manual", force_cleanup=True)
        # Idempotent second shutdown succeeds cleanly.
        await pool.shutdown()

    _run(scenario())


def test_pool_phase_transition_matrix_rejects_all_illegal_edges() -> None:
    async def scenario() -> None:
        for src in PoolPhase:
            for dst in PoolPhase:
                pool = ManagedLruPool(1, lambda k: BuildArtifact(_Resource(k)), str, lambda: None)
                pool._phase = src  # noqa: SLF001
                if dst in POOL_TRANSITIONS[src]:
                    pool._transition_phase_locked(dst)  # noqa: SLF001
                    assert pool.phase is dst
                else:
                    with pytest.raises(ManagedPoolBusyError):
                        pool._transition_phase_locked(dst)  # noqa: SLF001
                    assert pool.phase is src

    _run(scenario())


def test_run_blocking_until_complete_shields_cancellation_and_handles_inner_cancel() -> None:
    async def scenario() -> None:
        assert await run_blocking_until_complete(lambda x: x + 1, 41) == 42

        with pytest.raises(ValueError, match="boom"):
            await run_blocking_until_complete(lambda: (_ for _ in ()).throw(ValueError("boom")))

        started = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def blocking_work() -> str:
            started.set()
            assert release.wait(timeout=5)
            finished.set()
            return "done"

        task = asyncio.create_task(run_blocking_until_complete(blocking_work))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done()
        assert not finished.is_set()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()

        # Inner future cancellation exits immediately without spinning.
        loop = asyncio.get_running_loop()
        cancelled_future: asyncio.Future[int] = loop.create_future()
        cancelled_future.cancel()
        original = loop.run_in_executor
        loop.run_in_executor = lambda *_a, **_kw: cancelled_future  # type: ignore[method-assign]
        try:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(run_blocking_until_complete(lambda: 1), timeout=1)
        finally:
            loop.run_in_executor = original  # type: ignore[method-assign]

    _run(scenario())


def test_observer_callbacks_and_snapshot_extra_hook() -> None:
    async def scenario() -> None:
        events: list[tuple[object, ...]] = []
        sizes: list[int] = []

        pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(_Resource(key)),
            str,
            lambda: None,
            on_load=lambda key, load_ms, evicted: events.append(
                ("load", key, load_ms >= 0, evicted)
            ),
            on_evict=lambda key, reason: events.append(("evict", key, reason)),
            on_idle_unload=lambda count: events.append(("idle_unload", count)),
            on_size_change=lambda size: sizes.append(size),
            snapshot_extra=lambda entries: {
                "provider": "CUDAExecutionProvider" if entries else None,
                "ort_providers": [key for key, _res, _att in entries],
            },
        )
        await pool.warmup("m1")
        snap1 = await pool.snapshot()
        assert snap1["provider"] == "CUDAExecutionProvider"
        assert snap1["ort_providers"] == ["m1"]

        await pool.warmup("m2")
        assert ("evict", "m1", "lru") in events
        assert ("load", "m2", True, "m1") in events

        import time as _time

        unloaded = await pool.unload_idle(idle_before=_time.monotonic() + 10)
        assert unloaded == 1
        assert ("evict", "m2", "idle_timeout") in events
        assert ("idle_unload", 1) in events
        assert sizes == [1, 0, 1, 0]

        # Broken observer callback must never crash pool operations.
        bad_pool = ManagedLruPool(
            1,
            lambda key: BuildArtifact(_Resource(key)),
            str,
            lambda: None,
            on_load=lambda *_a: (_ for _ in ()).throw(RuntimeError("metrics down")),
            on_size_change=lambda *_a: (_ for _ in ()).throw(RuntimeError("metrics down")),
        )
        await bad_pool.warmup("ok")
        assert bad_pool.is_loaded("ok")
        await pool.shutdown()
        await bad_pool.shutdown()

    _run(scenario())


def test_unload_idle_with_include_sessions_false_skips_active_sessions() -> None:
    async def scenario() -> None:
        import time as _time

        @dataclass
        class _SessionResource(_Resource):
            active_sessions: int = 0

        res = _SessionResource("vid", active_sessions=1)
        pool = ManagedLruPool(1, lambda _k: BuildArtifact(res), str, lambda: None)
        await pool.warmup("vid")

        assert (
            await pool.unload_idle(
                idle_before=_time.monotonic() + 10, include_sessions=False
            )
            == 0
        )
        assert pool.is_loaded("vid")

        with pytest.raises(ManagedPoolBusyError):
            await pool.unload_all(reason="manual", include_sessions=False)

        res.active_sessions = 0
        assert (
            await pool.unload_idle(
                idle_before=_time.monotonic() + 10, include_sessions=False
            )
            == 1
        )
        assert not pool.loaded
        await pool.shutdown()

    _run(scenario())

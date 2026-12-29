"""Terminal installation drains retain real owners and cannot reopen admission."""

import asyncio
import gc
import threading
import time

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from yoao.contracts.protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao.contracts.protocol_v2.lifecycle import (
    AdmissionScope,
    AdmissionTokenClaims,
    LifecycleGate,
    LifecycleModeRequest,
    LifecycleResetRequest,
    LifecycleState,
    sign_admission_token,
)

from yoao_plugin_sdk.inference.runtime import (
    LIFECYCLE_TRANSITIONS,
    BuildArtifact,
    Closed,
    EnforceDraining,
    EnforceIdle,
    EnforceOpen,
    EnforceUnloading,
    LegacyCleaning,
    LegacyIdle,
    ManagedGpuLifecycle,
    ManagedLruPool,
    ShuttingDown,
    TerminalDraining,
    Terminated,
    TerminalFailed,
    TerminalUnloading,
    Unknown,
)
from yoao_plugin_sdk.inference.runtime.gpu_lifecycle import _DrainRecord
from yoao.contracts.protocol_v2.lifecycle import BoundLifecycleIdentity


def _pool(build=None, cleanup=None):
    return ManagedLruPool(
        1,
        build or (lambda key: BuildArtifact(key)),
        str,
        cleanup or (lambda: None),
        device_of=lambda _: "cpu",
        pool_name="models",
    )


def _cpu(pool):
    return ManagedGpuLifecycle(
        pool,
        verify_keyring={},
        boot_id="boot-1",
        expected_registry_id="registry-1",
        terminal_cpu_enabled=True,
    )


def _stop(lifecycle, **overrides):
    args = {"registry_id": "registry-1", "boot_id": "boot-1", "operation_id": "stop-1"}
    args.update(overrides)
    return lifecycle.terminal_drain(**args)


def test_cancelled_caller_waits_for_builder_borrower_and_native_future():
    async def scenario():
        entered = threading.Event()
        release = threading.Event()
        cleaned = []

        def build(key):
            entered.set()
            release.wait()
            return BuildArtifact(key)

        pool = _pool(build, lambda: cleaned.append(True))
        lifecycle = _cpu(pool)
        operation = await lifecycle.begin_workload(
            AdmissionScope.PREDICT, generation_header=None, token=None
        )
        native = asyncio.get_running_loop().create_future()
        operation.track_future(native)
        builder = asyncio.create_task(pool.warmup("model"))
        try:
            while not entered.is_set():
                await asyncio.sleep(0.001)
            caller = asyncio.create_task(_stop(lifecycle))
            while lifecycle._terminal_identity is None:
                await asyncio.sleep(0)
            caller.cancel()
            with pytest.raises(asyncio.CancelledError):
                await caller
            await operation.close()
            retry = asyncio.create_task(_stop(lifecycle))
            with pytest.raises(LifecycleHTTPError):
                await lifecycle.begin_workload(
                    AdmissionScope.PREDICT, generation_header=None, token=None
                )
            assert not retry.done() and not cleaned
            release.set()
            await builder
            async with pool.borrow("model"):
                native.set_result(None)
                await asyncio.sleep(0.03)
                assert not retry.done() and not cleaned
            proof = await asyncio.wait_for(retry, 2)
            assert proof == {
                "registry_id": "registry-1",
                "boot_id": "boot-1",
                "operation_id": "stop-1",
                "control_epoch": None,
                "generation": None,
                "pool_ids": ["models"],
                "unloaded": True,
            }
            assert cleaned
            assert await _stop(lifecycle) == proof
            assert (await pool.snapshot())["current_size"] == 0
            with pytest.raises(LifecycleHTTPError):
                await lifecycle.legacy_unload()
            assert (await lifecycle.residency()).draining
        finally:
            release.set()
            await lifecycle.shutdown()

    asyncio.run(scenario())


def test_identity_fences_cannot_be_retargeted_or_enable_gpu_bypass():
    async def scenario():
        pool = _pool()
        lifecycle = _cpu(pool)
        for kwargs in (
            {"registry_id": "other"},
            {"boot_id": "old"},
            {"operation_id": ""},
        ):
            with pytest.raises(LifecycleHTTPError):
                await _stop(lifecycle, **kwargs)
        op = await lifecycle.begin_workload(
            AdmissionScope.PREDICT, generation_header=None, token=None
        )
        await op.close()
        await _stop(lifecycle)
        for kwargs in (
            {"operation_id": "another"},
            {"registry_id": "other"},
            {"boot_id": "new"},
        ):
            with pytest.raises(LifecycleHTTPError):
                await _stop(lifecycle, **kwargs)
        gpu = ManagedGpuLifecycle(
            _pool(),
            verify_keyring={},
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
            terminal_cpu_enabled=True,
            boot_id="boot-1",
        )
        with pytest.raises(LifecycleHTTPError):
            await _stop(gpu)
        cold_unknown_device = ManagedGpuLifecycle(
            _pool(),
            verify_keyring={},
            boot_id="boot-1",
            expected_registry_id="registry-1",
        )
        with pytest.raises(LifecycleHTTPError):
            await _stop(cold_unknown_device)
        await lifecycle.shutdown()
        await gpu.shutdown()
        await cold_unknown_device.shutdown()

    asyncio.run(scenario())


def test_registry_only_configuration_never_authorizes_signed_gpu_mode():
    async def scenario():
        key = Ed25519PrivateKey.generate()
        lifecycle = ManagedGpuLifecycle(
            _pool(),
            verify_keyring={"k": key.public_key()},
            evictable_verified=True,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            terminal_cpu_enabled=True,
        )
        claims = AdmissionTokenClaims(
            backend_registry_id="registry-1",
            gpu_resource_id="node/GPU-1",
            boot_id="boot-1",
            control_epoch="1",
            scope=AdmissionScope.MODE,
            jti="mode",
            exp=int(time.time()) + 60,
            owner="owner",
            operation="mode",
        )
        signed = sign_admission_token(claims, private_key=key, kid="k")
        with pytest.raises(LifecycleHTTPError):
            await lifecycle.set_mode(
                LifecycleModeRequest(gate="enforce", control_epoch="1"), token=signed
            )
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_signed_gpu_terminal_fence_rejects_reactivation_and_wrong_identity():
    async def scenario():
        key = Ed25519PrivateKey.generate()
        lifecycle = ManagedGpuLifecycle(
            _pool(),
            verify_keyring={"k": key.public_key()},
            evictable_verified=True,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
        )

        def token(
            scope, jti, generation=None, operation="stop-1", registry="registry-1"
        ):
            claims = AdmissionTokenClaims(
                backend_registry_id=registry,
                gpu_resource_id="node/GPU-1",
                boot_id="boot-1",
                generation=generation,
                control_epoch="1",
                scope=scope,
                jti=jti,
                exp=int(time.time()) + 60,
                owner=None if scope == AdmissionScope.PREDICT else "owner",
                operation=None if scope == AdmissionScope.PREDICT else operation,
            )
            return sign_admission_token(claims, private_key=key, kid="k")

        await lifecycle.set_mode(
            LifecycleModeRequest(gate="enforce", control_epoch="1"),
            token=token(AdmissionScope.MODE, "mode"),
        )
        with pytest.raises(LifecycleHTTPError):
            await lifecycle.terminal_drain_signed(
                "1",
                generation_header="1",
                token=token(AdmissionScope.DRAIN, "wrong", "1", registry="other"),
            )
        active = await lifecycle.begin_workload(
            AdmissionScope.PREDICT,
            generation_header="1",
            token=token(AdmissionScope.PREDICT, "work", "1"),
        )
        signed = token(AdmissionScope.DRAIN, "terminal", "2")
        stopping = asyncio.create_task(
            lifecycle.terminal_drain_signed("2", generation_header="2", token=signed)
        )
        while lifecycle._terminal_identity is None:
            await asyncio.sleep(0)
        assert not stopping.done()
        with pytest.raises(LifecycleHTTPError):
            await lifecycle.cancel_drain(
                "3",
                generation_header="3",
                token=token(AdmissionScope.RESUME, "resume", "3"),
            )
        with pytest.raises(LifecycleHTTPError):
            await lifecycle.set_mode(
                LifecycleModeRequest(gate="legacy", control_epoch="1"),
                token=token(AdmissionScope.MODE, "reactivate"),
            )
        with pytest.raises(LifecycleHTTPError):
            await lifecycle.reset(
                LifecycleResetRequest(control_epoch="1"),
                token=token(AdmissionScope.RESET, "reset"),
            )
        await active.close()
        proof = await stopping
        assert proof["generation"] == "2" and proof["pool_ids"] == ["models"]
        assert (
            await lifecycle.terminal_drain_signed(
                "2", generation_header="2", token=signed
            )
            == proof
        )
        with pytest.raises(LifecycleHTTPError):
            await lifecycle.terminal_drain_signed(
                "2",
                generation_header="2",
                token=token(AdmissionScope.DRAIN, "other", "2", operation="other"),
            )
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_new_terminal_generation_fences_abandoned_drain_without_releasing_work():
    async def scenario():
        key = Ed25519PrivateKey.generate()
        lifecycle = ManagedGpuLifecycle(
            _pool(),
            verify_keyring={"k": key.public_key()},
            evictable_verified=True,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
        )

        def token(scope, jti, generation=None, owner="installation", operation="stop"):
            return sign_admission_token(
                AdmissionTokenClaims(
                    backend_registry_id="registry-1",
                    gpu_resource_id="node/GPU-1",
                    boot_id="boot-1",
                    generation=generation,
                    control_epoch="1",
                    scope=scope,
                    jti=jti,
                    exp=int(time.time()) + 60,
                    owner=None if scope == AdmissionScope.PREDICT else owner,
                    operation=None if scope == AdmissionScope.PREDICT else operation,
                ),
                private_key=key,
                kid="k",
            )

        await lifecycle.set_mode(
            LifecycleModeRequest(gate="enforce", control_epoch="1"),
            token=token(AdmissionScope.MODE, "mode"),
        )
        active = await lifecycle.begin_workload(
            AdmissionScope.PREDICT,
            generation_header="1",
            token=token(AdmissionScope.PREDICT, "work", "1"),
        )
        try:
            await lifecycle.drain(
                "2",
                generation_header="2",
                token=token(AdmissionScope.DRAIN, "evict", "2", "eviction", "evict"),
            )
            with pytest.raises(LifecycleHTTPError):
                await lifecycle.terminal_drain_signed(
                    "2",
                    generation_header="2",
                    token=token(AdmissionScope.DRAIN, "same", "2"),
                )
            stopping = asyncio.create_task(
                lifecycle.terminal_drain_signed(
                    "3",
                    generation_header="3",
                    token=token(AdmissionScope.DRAIN, "terminal", "3"),
                )
            )
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(stopping), timeout=0.02)
            with pytest.raises(LifecycleHTTPError):
                await lifecycle.begin_workload(
                    AdmissionScope.PREDICT,
                    generation_header="3",
                    token=token(AdmissionScope.PREDICT, "late", "3"),
                )
            await active.close()
            proof = await asyncio.wait_for(stopping, timeout=1)
            assert proof["unloaded"] is True and proof["generation"] == "3"
            with pytest.raises(LifecycleHTTPError):
                await lifecycle.cancel_drain(
                    "4",
                    generation_header="4",
                    token=token(
                        AdmissionScope.RESUME, "old-resume", "4", "eviction", "evict"
                    ),
                )
        finally:
            await active.close()
            await lifecycle.shutdown()

    asyncio.run(scenario())


def test_signed_terminal_first_claim_drains_legacy_resident_and_borrower():
    async def scenario():
        key = Ed25519PrivateKey.generate()
        pool = _pool()
        lifecycle = ManagedGpuLifecycle(
            pool,
            verify_keyring={"k": key.public_key()},
            evictable_verified=False,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
        )
        await pool.warmup("model")
        operation = await lifecycle.begin_workload(
            AdmissionScope.PREDICT, generation_header=None, token=None
        )

        def signed(registry):
            claims = AdmissionTokenClaims(
                backend_registry_id=registry,
                gpu_resource_id="node/GPU-1",
                boot_id="boot-1",
                generation="1",
                control_epoch="1",
                scope=AdmissionScope.DRAIN,
                jti="terminal",
                exp=int(time.time()) + 60,
                owner="owner",
                operation="stop-1",
            )
            return sign_admission_token(claims, private_key=key, kid="k")

        with pytest.raises(LifecycleHTTPError):
            await lifecycle.terminal_drain_signed(
                "1", generation_header="1", token=signed("other")
            )
        async with pool.borrow("model"):
            stopping = asyncio.create_task(
                lifecycle.terminal_drain_signed(
                    "1", generation_header="1", token=signed("registry-1")
                )
            )
            while lifecycle._terminal_identity is None:
                await asyncio.sleep(0)
            with pytest.raises(LifecycleHTTPError):
                await lifecycle.begin_workload(
                    AdmissionScope.PREDICT, generation_header=None, token=None
                )
            await operation.close()
            assert not stopping.done()
        proof = await stopping
        assert proof["unloaded"] and proof["control_epoch"] == "1"
        residency = await lifecycle.residency()
        assert residency.draining and not residency.gpu_loaded
        assert residency.identity.backend_registry_id == "registry-1"
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_failed_terminal_cleanup_never_authorizes_stop_or_reopens():
    async def scenario():
        def fail():
            raise RuntimeError("cleanup failed")

        lifecycle = _cpu(_pool(cleanup=fail))
        for _ in range(2):
            with pytest.raises(LifecycleHTTPError):
                await _stop(lifecycle)
        with pytest.raises(LifecycleHTTPError):
            await lifecycle.begin_workload(
                AdmissionScope.PREDICT, generation_header=None, token=None
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("qualified", [False, True])
def test_managed_startup_rejects_workloads_until_signed_enforcement(qualified):
    async def scenario():
        builds = []
        pool = _pool(lambda key: (builds.append(key), BuildArtifact(key))[1])
        key = Ed25519PrivateKey.generate()
        lifecycle = ManagedGpuLifecycle(
            pool,
            verify_keyring={"k": key.public_key()},
            evictable_verified=qualified,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
            allow_legacy_workloads=False,
        )

        def token(scope, jti, generation=None):
            control = scope in {AdmissionScope.RESET, AdmissionScope.MODE}
            claims = AdmissionTokenClaims(
                backend_registry_id="registry-1",
                gpu_resource_id="node/GPU-1",
                boot_id="boot-1",
                control_epoch="1" if scope == AdmissionScope.RESET else "2",
                generation=generation,
                scope=scope,
                jti=jti,
                exp=int(time.time()) + 60,
                owner="owner" if control else None,
                operation=jti if control else None,
            )
            return sign_admission_token(claims, private_key=key, kid="k")

        async def work(scope, generation, permit):
            operation = await lifecycle.begin_workload(
                scope,
                generation_header=generation,
                token=permit,
            )
            try:
                if scope == AdmissionScope.WARMUP:
                    await pool.warmup("model")
                else:
                    async with pool.borrow("model"):
                        pass
            finally:
                await operation.close()

        for scope in (AdmissionScope.WARMUP, AdmissionScope.PREDICT):
            for generation, permit in (
                (None, None),
                ("1", "invalid"),
                ("1", token(scope, f"early-{scope.value}", "1")),
            ):
                with pytest.raises(LifecycleHTTPError) as error:
                    await work(scope, generation, permit)
                assert error.value.detail["error_code"] == "gpu_admission_denied"
        assert not builds
        assert (await pool.snapshot())["current_size"] == 0
        assert (await lifecycle.residency()).active_requests == 0

        await lifecycle.reset(
            LifecycleResetRequest(control_epoch="1"),
            token=token(AdmissionScope.RESET, "reset"),
        )
        if not qualified:
            with pytest.raises(LifecycleHTTPError):
                await lifecycle.set_mode(
                    LifecycleModeRequest(gate="enforce", control_epoch="2"),
                    token=token(AdmissionScope.MODE, "mode"),
                )
            with pytest.raises(LifecycleHTTPError):
                await work(AdmissionScope.WARMUP, None, None)
            assert not builds
        else:
            await lifecycle.set_mode(
                LifecycleModeRequest(gate="enforce", control_epoch="2"),
                token=token(AdmissionScope.MODE, "mode"),
            )
            for generation, permit in ((None, None), ("1", "invalid")):
                with pytest.raises(LifecycleHTTPError):
                    await work(AdmissionScope.WARMUP, generation, permit)
            assert not builds
            await work(
                AdmissionScope.WARMUP, "1", token(AdmissionScope.WARMUP, "warm", "1")
            )
            await work(
                AdmissionScope.PREDICT,
                "1",
                token(AdmissionScope.PREDICT, "predict", "1"),
            )
            assert builds == ["model"]
        await lifecycle.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", [None, True])
def test_legacy_default_and_explicit_local_policy_still_allow_workloads(policy):
    async def scenario():
        builds = []
        pool = _pool(lambda key: (builds.append(key), BuildArtifact(key))[1])
        options = {} if policy is None else {"allow_legacy_workloads": policy}
        lifecycle = ManagedGpuLifecycle(pool, verify_keyring={}, **options)
        operation = await lifecycle.begin_workload(
            AdmissionScope.PREDICT,
            generation_header=None,
            token=None,
        )
        assert not operation.managed
        async with pool.borrow("model"):
            pass
        await operation.close()
        assert builds == ["model"]
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_reset_clears_last_unload_preventing_cross_generation_fake_unload():
    """SDK-ISM-01: re-adopting a generation after reset cannot forge unloaded=True during active work."""

    async def scenario():
        key = Ed25519PrivateKey.generate()
        pool = _pool()
        lifecycle = ManagedGpuLifecycle(
            pool,
            verify_keyring={"k": key.public_key()},
            evictable_verified=True,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
        )

        def token(
            scope,
            jti,
            *,
            epoch="1",
            generation=None,
            owner="owner",
            operation="op",
        ):
            is_work = scope in {AdmissionScope.PREDICT, AdmissionScope.WARMUP}
            claims = AdmissionTokenClaims(
                backend_registry_id="registry-1",
                gpu_resource_id="node/GPU-1",
                boot_id="boot-1",
                control_epoch=epoch,
                generation=generation,
                scope=scope,
                jti=jti,
                exp=int(time.time()) + 60,
                owner=None if is_work else owner,
                operation=None if is_work else operation,
            )
            return sign_admission_token(claims, private_key=key, kid="k")

        # Cycle 1: ENFORCE -> work gen=1 -> drain gen=2 -> unload gen=2 (owner='o', op='u')
        await lifecycle.set_mode(
            LifecycleModeRequest(gate="enforce", control_epoch="1"),
            token=token(AdmissionScope.MODE, "m1", epoch="1"),
        )
        op1 = await lifecycle.begin_workload(
            AdmissionScope.PREDICT,
            generation_header="1",
            token=token(AdmissionScope.PREDICT, "w1", epoch="1", generation="1"),
        )
        await op1.close()
        await lifecycle.drain(
            "2",
            generation_header="2",
            token=token(
                AdmissionScope.DRAIN,
                "d1",
                epoch="1",
                generation="2",
                owner="o",
                operation="u",
            ),
        )
        unload_resp = await lifecycle.managed_unload(
            "2",
            generation_header="2",
            token=token(
                AdmissionScope.UNLOAD,
                "u1",
                epoch="1",
                generation="2",
                owner="o",
                operation="u",
            ),
        )
        assert unload_resp.unloaded is True

        # Switch to LEGACY, reset (clearing generation + last_unload), switch back to ENFORCE
        await lifecycle.set_mode(
            LifecycleModeRequest(gate="legacy", control_epoch="2"),
            token=token(AdmissionScope.MODE, "m2", epoch="2"),
        )
        await lifecycle.reset(
            LifecycleResetRequest(control_epoch="3"),
            token=token(AdmissionScope.RESET, "r1", epoch="3"),
        )
        await lifecycle.set_mode(
            LifecycleModeRequest(gate="enforce", control_epoch="4"),
            token=token(AdmissionScope.MODE, "m3", epoch="4"),
        )

        # Re-adopt generation 2 with an active inference in flight
        active_op = await lifecycle.begin_workload(
            AdmissionScope.PREDICT,
            generation_header="2",
            token=token(AdmissionScope.PREDICT, "w2", epoch="4", generation="2"),
        )
        try:
            assert isinstance(lifecycle.state, EnforceOpen)
            with pytest.raises(LifecycleHTTPError) as err:
                await lifecycle.managed_unload(
                    "2",
                    generation_header="2",
                    token=token(
                        AdmissionScope.UNLOAD,
                        "u2-replay-cross-gen",
                        epoch="4",
                        generation="2",
                        owner="o",
                        operation="u",
                    ),
                )
            assert err.value.detail["error_code"] == LifecycleErrorCode.TRANSITION_CONFLICT.value
            assert (await lifecycle.residency()).active_requests == 1
        finally:
            await active_op.close()
            await lifecycle.shutdown()

    asyncio.run(scenario())


def test_shutdown_after_terminal_and_failed_terminal_preserves_state_and_calls_pool_shutdown():
    """SDK-ISM-01: shutdown never resets terminal/unknown to normal and always shuts down pool."""

    async def scenario():
        # Case 1: clean terminal drain followed by shutdown keeps draining/terminal state.
        pool1 = _pool()
        lc1 = _cpu(pool1)
        await _stop(lc1)
        assert isinstance(lc1.state, Terminated)
        await lc1.shutdown()
        assert isinstance(lc1.state, Closed)
        assert lc1.state.terminal is True
        assert lc1.state.unknown is False
        res1 = await lc1.residency()
        assert res1.draining is True
        assert res1.state is LifecycleState.DRAINING
        with pytest.raises(LifecycleHTTPError):
            await lc1.begin_workload(
                AdmissionScope.PREDICT, generation_header=None, token=None
            )

        # Case 2: failed terminal drain followed by shutdown still invokes pool.shutdown()
        # and keeps Closed(unknown=True) instead of resetting to normal.
        pool_shutdown_called = False
        fail_attempts = 0

        class SpyPool:
            async def snapshot(self):
                return {
                    "cap": 1,
                    "current_size": 0,
                    "builders": 0,
                    "borrowers": 0,
                    "waiters": 0,
                    "cleanup_in_progress": False,
                    "cleanup_failed": fail_attempts > 0,
                    "gpu_resident": None if fail_attempts > 0 else False,
                    "device": None,
                    "active_sessions": 0,
                }

            async def unload_all(self, *, reason: str, force_cleanup: bool) -> int:
                nonlocal fail_attempts
                fail_attempts += 1
                raise RuntimeError("boom unload")

            async def unload_idle(self, *, idle_before: float) -> int:
                return 0

            async def shutdown(self) -> None:
                nonlocal pool_shutdown_called
                pool_shutdown_called = True

        lc2 = _cpu(SpyPool())
        with pytest.raises(LifecycleHTTPError):
            await _stop(lc2)
        assert isinstance(lc2.state, TerminalFailed)
        with pytest.raises(LifecycleHTTPError):
            await lc2.shutdown()
        assert pool_shutdown_called is True
        assert isinstance(lc2.state, Closed)
        assert lc2.state.unknown is True
        res2 = await lc2.residency()
        assert res2.state is LifecycleState.UNKNOWN

    asyncio.run(scenario())


def test_try_idle_unload_outer_cancel_never_strands_unloading_or_marks_unknown():
    """SDK-ISM-01: cancelling caller of try_idle_unload lets detached task finish cleanly."""

    async def scenario():
        entered = threading.Event()
        release = threading.Event()

        def slow_cleanup():
            entered.set()
            assert release.wait(timeout=5)

        pool = _pool(cleanup=slow_cleanup)
        await pool.warmup("model")
        lifecycle = _cpu(pool)

        idle_task = asyncio.create_task(
            lifecycle.try_idle_unload(idle_before=time.monotonic() + 10)
        )
        assert await asyncio.to_thread(entered.wait, 5)
        assert isinstance(lifecycle.state, LegacyCleaning)
        idle_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await idle_task
        release.set()

        # Wait briefly for detached background idle-unload task to commit cleanly.
        for _ in range(100):
            if isinstance(lifecycle.state, LegacyIdle):
                break
            await asyncio.sleep(0.01)
        assert isinstance(lifecycle.state, LegacyIdle)
        assert (await pool.snapshot())["current_size"] == 0
        # Terminal drain succeeds immediately instead of hanging on stuck unloading state.
        proof = await asyncio.wait_for(_stop(lifecycle), timeout=2)
        assert proof["unloaded"] is True
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_reap_task_strong_reference_survives_forced_gc():
    """SDK-ISM-04: forced gc.collect() cannot collect _future_finished before lock acquisition."""

    async def scenario():
        pool = _pool()
        lifecycle = _cpu(pool)
        op = await lifecycle.begin_workload(
            AdmissionScope.PREDICT, generation_header=None, token=None
        )
        future = asyncio.get_running_loop().create_future()
        op.track_future(future)
        await op.close()
        assert len(op._pending_futures) == 0  # noqa: SLF001

        # Hold lifecycle lock so _future_finished cannot run yet, then resolve future & GC.
        async with lifecycle._lock:  # noqa: SLF001
            future.set_result(None)
            await asyncio.sleep(0)
            assert len(lifecycle._reap_tasks) == 1  # noqa: SLF001
            for _ in range(3):
                gc.collect()
            assert len(lifecycle._reap_tasks) == 1  # noqa: SLF001

        for _ in range(50):
            if (await lifecycle.residency()).active_requests == 0:
                break
            await asyncio.sleep(0.005)
        assert (await lifecycle.residency()).active_requests == 0
        assert len(lifecycle._reap_tasks) == 0  # noqa: SLF001
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_begin_workload_checks_generation_before_consuming_jti():
    async def scenario():
        key = Ed25519PrivateKey.generate()
        pool = _pool()
        lifecycle = ManagedGpuLifecycle(
            pool,
            verify_keyring={"k": key.public_key()},
            evictable_verified=True,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
        )

        def token(scope, jti, generation=None):
            is_ctrl = scope is AdmissionScope.MODE
            return sign_admission_token(
                AdmissionTokenClaims(
                    backend_registry_id="registry-1",
                    gpu_resource_id="node/GPU-1",
                    boot_id="boot-1",
                    control_epoch="1",
                    generation=generation,
                    scope=scope,
                    jti=jti,
                    exp=int(time.time()) + 60,
                    owner="owner" if is_ctrl else None,
                    operation="mode" if is_ctrl else None,
                ),
                private_key=key,
                kid="k",
            )

        await lifecycle.set_mode(
            LifecycleModeRequest(gate="enforce", control_epoch="1"),
            token=token(AdmissionScope.MODE, "m1"),
        )
        op = await lifecycle.begin_workload(
            AdmissionScope.PREDICT,
            generation_header="2",
            token=token(AdmissionScope.PREDICT, "w2", generation="2"),
        )
        await op.close()

        # Stale generation must fail BEFORE recording JTI.
        with pytest.raises(LifecycleHTTPError) as err:
            await lifecycle.begin_workload(
                AdmissionScope.PREDICT,
                generation_header="1",
                token=token(AdmissionScope.PREDICT, "stale-jti", generation="1"),
            )
        assert err.value.detail["error_code"] == LifecycleErrorCode.GENERATION_CONFLICT.value
        assert "stale-jti" not in lifecycle._jti_records  # noqa: SLF001
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_multi_pool_aggregation_and_retire_sessions_order():
    async def scenario():
        events: list[str] = []
        det_pool = ManagedLruPool(
            1,
            lambda k: BuildArtifact(k),
            str,
            lambda: events.append("unload_detector"),
            device_of=lambda _: "cpu",
            provider_of=lambda _: "CPUExecutionProvider",
            pool_name="detector",
        )
        trk_pool = ManagedLruPool(
            1,
            lambda k: BuildArtifact(k),
            str,
            lambda: events.append("unload_tracker"),
            device_of=lambda _: "cpu",
            provider_of=lambda _: "CUDAExecutionProvider",
            pool_name="tracker",
        )

        async def retire_sessions() -> None:
            events.append("retire_sessions")

        lifecycle = ManagedGpuLifecycle(
            {"detector": det_pool, "tracker": trk_pool},
            verify_keyring={},
            boot_id="boot-1",
            expected_registry_id="registry-1",
            terminal_cpu_enabled=True,
            retire_sessions=retire_sessions,
        )
        assert lifecycle.pool_ids == ("detector", "tracker")

        op = await lifecycle.begin_workload(
            AdmissionScope.PREDICT, generation_header=None, token=None
        )
        await det_pool.warmup("det-v1")
        await trk_pool.warmup("trk-v1")

        snapshot, residency = await lifecycle.snapshot_and_residency()
        assert snapshot["current_size"] == 2
        assert set(snapshot["pools"].keys()) == {"detector", "tracker"}
        assert set(residency.pools.keys()) == {"detector", "tracker"}
        assert residency.pools["detector"].provider == "CPUExecutionProvider"
        assert residency.pools["tracker"].provider == "CUDAExecutionProvider"

        stop_task = asyncio.create_task(_stop(lifecycle))
        await asyncio.sleep(0.02)
        assert not stop_task.done()
        assert events == []

        events.append("workload_closed")
        await op.close()
        proof = await asyncio.wait_for(stop_task, timeout=2)
        assert proof["pool_ids"] == ["detector", "tracker"]
        assert events == [
            "workload_closed",
            "retire_sessions",
            "unload_detector",
            "unload_tracker",
        ]
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_lifecycle_transition_matrix_rejects_all_illegal_edges():
    async def scenario():
        dummy_task: asyncio.Task[dict] = asyncio.create_task(asyncio.sleep(0, result={}))
        await dummy_task
        bound = BoundLifecycleIdentity(
            backend_registry_id="registry-1",
            gpu_resource_id="node/GPU-1",
        )
        drain_rec = _DrainRecord("2", "owner", "op")
        samples = {
            LegacyIdle: LegacyIdle(),
            LegacyCleaning: LegacyCleaning(),
            EnforceIdle: EnforceIdle(identity=bound, control_epoch="1"),
            EnforceOpen: EnforceOpen(identity=bound, control_epoch="1", generation="1"),
            EnforceDraining: EnforceDraining(
                identity=bound, control_epoch="1", generation="2", drain=drain_rec
            ),
            EnforceUnloading: EnforceUnloading(
                identity=bound, control_epoch="1", generation="2", drain=drain_rec
            ),
            Unknown: Unknown(gate=LifecycleGate.LEGACY),
            TerminalDraining: TerminalDraining(
                gate=LifecycleGate.LEGACY,
                terminal_identity=("cpu",),
                terminal_task=dummy_task,
            ),
            TerminalUnloading: TerminalUnloading(
                gate=LifecycleGate.LEGACY,
                terminal_identity=("cpu",),
                terminal_task=dummy_task,
            ),
            Terminated: Terminated(
                gate=LifecycleGate.LEGACY,
                terminal_identity=("cpu",),
                terminal_task=dummy_task,
            ),
            TerminalFailed: TerminalFailed(
                gate=LifecycleGate.LEGACY,
                terminal_identity=("cpu",),
                terminal_task=dummy_task,
                error="err",
            ),
            ShuttingDown: ShuttingDown(previous_gate=LifecycleGate.LEGACY),
            Closed: Closed(gate=LifecycleGate.LEGACY),
        }
        assert set(samples.keys()) == set(LIFECYCLE_TRANSITIONS.keys())

        for src_cls, src_inst in samples.items():
            for dst_cls, dst_inst in samples.items():
                lc = _cpu(_pool())
                lc._state = src_inst  # noqa: SLF001
                if dst_cls in LIFECYCLE_TRANSITIONS[src_cls]:
                    lc._transition_locked(dst_inst)  # noqa: SLF001
                    assert type(lc.state) is dst_cls
                else:
                    with pytest.raises(LifecycleHTTPError) as err:
                        lc._transition_locked(dst_inst)  # noqa: SLF001
                    assert (
                        err.value.detail["error_code"]
                        == LifecycleErrorCode.TRANSITION_CONFLICT.value
                    )
                    assert type(lc.state) is src_cls

    asyncio.run(scenario())


def test_per_pool_idle_unload_session_owned_pool_and_enforce_generation_open():
    """Per-pool idle unload respects session_owned_pool_ids and keeps ENFORCE open until all pools empty."""
    from contextlib import asynccontextmanager
    from yoao_plugin_sdk.inference.runtime import TrackerSessionManager

    async def scenario():
        key = Ed25519PrivateKey.generate()
        img_pool = ManagedLruPool(
            1,
            lambda k: BuildArtifact(k),
            str,
            lambda: None,
            device_of=lambda _: "cpu",
            pool_name="image",
        )
        vid_pool = ManagedLruPool(
            1,
            lambda k: BuildArtifact(k),
            str,
            lambda: None,
            device_of=lambda _: "cpu",
            pool_name="video",
        )
        sessions = TrackerSessionManager()
        lifecycle = ManagedGpuLifecycle(
            pools={"image": img_pool, "video": vid_pool},
            session_owned_pool_ids=("video",),
            retire_sessions=sessions.shutdown,
            verify_keyring={"k": key.public_key()},
            evictable_verified=True,
            boot_id="boot-1",
            expected_registry_id="registry-1",
            expected_gpu_resource_id="node/GPU-1",
        )

        def token(scope, jti, generation=None):
            is_ctrl = scope is AdmissionScope.MODE
            return sign_admission_token(
                AdmissionTokenClaims(
                    backend_registry_id="registry-1",
                    gpu_resource_id="node/GPU-1",
                    boot_id="boot-1",
                    control_epoch="1",
                    generation=generation,
                    scope=scope,
                    jti=jti,
                    exp=int(time.time()) + 60,
                    owner="owner" if is_ctrl else None,
                    operation="mode" if is_ctrl else None,
                ),
                private_key=key,
                kid="k",
            )

        await lifecycle.set_mode(
            LifecycleModeRequest(gate="enforce", control_epoch="1"),
            token=token(AdmissionScope.MODE, "m1"),
        )
        op = await lifecycle.begin_workload(
            AdmissionScope.WARMUP,
            generation_header="1",
            token=token(AdmissionScope.WARMUP, "w1", generation="1"),
        )
        await img_pool.warmup("img-model")

        @asynccontextmanager
        async def borrow_vid():
            async with vid_pool.borrow("vid-model") as lease:
                yield lease, lease.resource

        async def open_s(_r):
            return {"active": True}

        async def close_s(_r, _s):
            return None

        sess_token = await sessions.start(
            binding=("vid",),
            borrow=borrow_vid,
            open_session=open_s,
            close_session=close_s,
        )
        await op.close()
        assert isinstance(lifecycle.state, EnforceOpen)

        with pytest.raises(ValueError, match="unknown pool_id"):
            await lifecycle.try_idle_unload("nope", idle_before=time.monotonic() + 10)

        # Video pool is session-owned: idle unload passes include_sessions=False and skips.
        assert (
            await lifecycle.try_idle_unload("video", idle_before=time.monotonic() + 10)
            == 0
        )
        assert vid_pool.is_loaded("vid-model")
        assert isinstance(lifecycle.state, EnforceOpen)

        # Image pool unloads, but aggregate is NOT empty (video still resident) -> stays EnforceOpen.
        assert (
            await lifecycle.try_idle_unload("image", idle_before=time.monotonic() + 10)
            == 1
        )
        assert not img_pool.loaded
        assert isinstance(lifecycle.state, EnforceOpen)

        # Once video session closes, unloading video empties all pools -> transitions to EnforceIdle.
        await sessions.close(sess_token, ("vid",))
        assert (
            await lifecycle.try_idle_unload("video", idle_before=time.monotonic() + 10)
            == 1
        )
        assert not vid_pool.loaded
        assert isinstance(lifecycle.state, EnforceIdle)
        await lifecycle.shutdown()

    asyncio.run(scenario())


def test_custom_legacy_unload_fn_and_custom_pool_ids_with_composite_adapter():
    async def scenario():
        # 1) Custom legacy_unload_fn (e.g. grounded-sam2 / sam3) delegates legacy_unload
        # without retiring sessions or unloading unrelated pools.
        img_pool = ManagedLruPool(
            1, lambda k: BuildArtifact(k), str, lambda: None, device_of=lambda _: "cpu"
        )
        vid_pool = ManagedLruPool(
            1, lambda k: BuildArtifact(k), str, lambda: None, device_of=lambda _: "cpu"
        )
        retire_calls = 0

        async def retire_sessions() -> None:
            nonlocal retire_calls
            retire_calls += 1

        async def unload_image_only() -> dict:
            count = await img_pool.unload_all(reason="manual", force_cleanup=True)
            return {
                "ok": True,
                "unloaded": bool(count),
                "loaded": img_pool.loaded,
                "video_loaded": vid_pool.loaded,
            }

        lc = ManagedGpuLifecycle(
            pools={"image": img_pool, "video": vid_pool},
            verify_keyring={},
            boot_id="boot-1",
            expected_registry_id="registry-1",
            terminal_cpu_enabled=True,
            retire_sessions=retire_sessions,
            legacy_unload_fn=unload_image_only,
        )
        await img_pool.warmup("img")
        await vid_pool.warmup("vid")
        res = await lc.legacy_unload()
        assert res == {
            "ok": True,
            "unloaded": True,
            "loaded": False,
            "video_loaded": True,
        }
        assert retire_calls == 0
        assert vid_pool.is_loaded("vid")

        # Terminal drain still retires sessions and unloads ALL pools.
        proof = await _stop(lc)
        assert proof["pool_ids"] == ["image", "video"]
        assert retire_calls == 1
        assert not vid_pool.loaded
        await lc.shutdown()

        # 2) Single pool custom pool_id="engines" (rapidocr).
        eng_pool = ManagedLruPool(
            1,
            lambda k: BuildArtifact(k),
            str,
            lambda: None,
            device_of=lambda _: "cpu",
            provider_of=lambda _: "CPUExecutionProvider",
        )
        lc_eng = ManagedGpuLifecycle(
            eng_pool,
            pool_id="engines",
            verify_keyring={},
            boot_id="boot-1",
            expected_registry_id="registry-1",
            terminal_cpu_enabled=True,
        )
        await eng_pool.warmup("ocr")
        eng_res = await lc_eng.residency()
        assert list(eng_res.pools.keys()) == ["engines"]
        assert eng_res.pools["engines"].provider == "CPUExecutionProvider"
        await lc_eng.shutdown()

        # 3) Single composite pool adapter with pool_ids + snapshot_for (onnxtools).
        idle_calls: list[tuple[str | None, float]] = []

        class CompositeAdapter:
            def __init__(self) -> None:
                self.loaded = {"pipeline": 1, "detector": 0, "va": 0}

            async def snapshot_for(self, pid: str) -> dict:
                return {
                    "cap": 1,
                    "current_size": self.loaded[pid],
                    "builders": 0,
                    "borrowers": 0,
                    "waiters": 0,
                    "cleanup_in_progress": False,
                    "cleanup_failed": False,
                    "gpu_resident": False,
                    "device": "cpu" if self.loaded[pid] else None,
                    "provider": "CPUExecutionProvider" if self.loaded[pid] else None,
                    "active_sessions": 0,
                }

            async def snapshot(self) -> dict:
                return await self.snapshot_for("pipeline")

            async def unload_all(self, *, reason: str, force_cleanup: bool) -> int:
                total = sum(self.loaded.values())
                for k in self.loaded:
                    self.loaded[k] = 0
                return total

            async def unload_idle(
                self, *, idle_before: float, pool_id: str | None = None
            ) -> int:
                idle_calls.append((pool_id, idle_before))
                if pool_id is not None and self.loaded[pool_id]:
                    self.loaded[pool_id] = 0
                    return 1
                return 0

            async def shutdown(self) -> None:
                await self.unload_all(reason="shutdown", force_cleanup=True)

        lc_comp = ManagedGpuLifecycle(
            CompositeAdapter(),
            pool_ids=("pipeline", "detector", "va"),
            verify_keyring={},
            boot_id="boot-1",
            expected_registry_id="registry-1",
            terminal_cpu_enabled=True,
        )
        comp_res = await lc_comp.residency()
        assert list(comp_res.pools.keys()) == ["pipeline", "detector", "va"]
        assert comp_res.pools["pipeline"].provider == "CPUExecutionProvider"
        assert (
            await lc_comp.try_idle_unload("pipeline", idle_before=time.monotonic() + 10)
            == 1
        )
        assert idle_calls[0][0] == "pipeline"
        await lc_comp.shutdown()

    asyncio.run(scenario())

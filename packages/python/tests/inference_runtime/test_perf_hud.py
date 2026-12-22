"""Unit tests for shared NvmlPerfHudCollector (SDK-ISM-05)."""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from yoao_plugin_sdk.inference.runtime import (
    CollectorState,
    NvmlPerfHudCollector,
    PerfHudSample,
)
from yoao_plugin_sdk.inference.runtime import _cgroup


class _FakeNvml:
    NVML_TEMPERATURE_GPU = 0

    def __init__(
        self,
        *,
        fail_init: bool = False,
        fail_handle: bool = False,
        require_bytes_uuid: bool = False,
        device_name: str | bytes = b"NVIDIA RTX 4090",
        uuid: str = "GPU-11111111-2222-3333-4444-555555555555",
        sample_started: threading.Event | None = None,
        allow_sample_finish: threading.Event | None = None,
    ) -> None:
        self.fail_init = fail_init
        self.fail_handle = fail_handle
        self.require_bytes_uuid = require_bytes_uuid
        self.device_name = device_name
        self.uuid = uuid
        self.sample_started = sample_started
        self.allow_sample_finish = allow_sample_finish

        self.init_calls = 0
        self.shutdown_calls = 0
        self.bound_by: tuple[str, object] | None = None
        self.in_sample = False
        self.shutdown_during_sample = False
        self.sample_after_shutdown = False

    def nvmlInit(self) -> None:
        self.init_calls += 1
        if self.fail_init:
            raise RuntimeError("nvml init failed")

    def nvmlShutdown(self) -> None:
        if self.in_sample:
            self.shutdown_during_sample = True
        self.shutdown_calls += 1

    def nvmlDeviceGetHandleByIndex(self, index: int) -> str:
        self.bound_by = ("index", index)
        if self.fail_handle:
            raise RuntimeError("bad gpu index")
        return f"handle-idx-{index}"

    def nvmlDeviceGetHandleByUUID(self, uuid_arg: str | bytes) -> str:
        if self.require_bytes_uuid and isinstance(uuid_arg, str):
            raise TypeError("bytes required")
        self.bound_by = ("uuid", uuid_arg)
        if self.fail_handle:
            raise RuntimeError("bad gpu uuid")
        return f"handle-uuid-{uuid_arg}"

    def nvmlDeviceGetName(self, _handle: object) -> str | bytes:
        return self.device_name

    def nvmlDeviceGetUUID(self, _handle: object) -> bytes:
        return self.uuid.encode("utf-8")

    def nvmlDeviceGetIndex(self, _handle: object) -> int:
        return 0

    def nvmlDeviceGetUtilizationRates(self, _handle: object) -> SimpleNamespace:
        if self.shutdown_calls > 0:
            self.sample_after_shutdown = True
        self.in_sample = True
        try:
            if self.sample_started is not None:
                self.sample_started.set()
            if self.allow_sample_finish is not None:
                assert self.allow_sample_finish.wait(timeout=3.0)
            return SimpleNamespace(gpu=72)
        finally:
            self.in_sample = False

    def nvmlDeviceGetMemoryInfo(self, _handle: object) -> SimpleNamespace:
        mb = 1024 * 1024
        return SimpleNamespace(used=4096 * mb, total=24576 * mb, free=20480 * mb)

    def nvmlDeviceGetTemperature(self, _handle: object, _sensor: int) -> int:
        return 61

    def nvmlDeviceGetPowerUsage(self, _handle: object) -> int:
        return 185_500


class _FakePsutil:
    def cpu_percent(self, interval=None) -> float:
        assert interval is None
        return 34.5

    def virtual_memory(self) -> SimpleNamespace:
        mb = 1024 * 1024
        return SimpleNamespace(used=2048 * mb, total=16384 * mb, percent=12.5)

    def Process(self) -> SimpleNamespace:
        mb = 1024 * 1024
        return SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=512 * mb))


def test_perf_hud_samples_gpu_name_uuid_and_optional_psutil() -> None:
    nvml = _FakeNvml(require_bytes_uuid=True)
    selector = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    collector = NvmlPerfHudCollector(
        environ={"YOAO_PLUGIN_GPU_UUID": selector},
        nvml_module=nvml,
        psutil_module=_FakePsutil(),
    )
    assert collector.target_gpu_uuid == selector
    assert (
        NvmlPerfHudCollector(
            environ={"AAP_PLUGIN_GPU_UUID": selector},
            nvml_module=nvml,
            include_system=False,
        ).target_gpu_uuid
        is None
    )
    assert collector.state is CollectorState.UNINITIALIZED

    data = collector.sample()
    assert collector.state is CollectorState.READY
    assert nvml.bound_by == ("uuid", selector.encode("utf-8"))
    assert data["gpu_device_name"] == "NVIDIA RTX 4090"
    assert data["gpu_uuid"] == nvml.uuid
    assert data["observed_device_uuid"] == nvml.uuid
    assert "observed_mig_uuid" not in data
    assert data["gpu_util_pct"] == 72.0
    assert data["gpu_mem_used_mb"] == 4096
    assert data["gpu_mem_total_mb"] == 24576
    assert data["gpu_mem_free_mb"] == 20480
    assert data["gpu_temp_c"] == 61
    assert data["gpu_power_w"] == 185.5
    assert data["cpu_percent"] == 34.5
    assert data["ram_used_mb"] == 2048
    assert data["ram_total_mb"] == 16384
    assert data["ram_percent"] == 12.5
    assert data["process_rss_mb"] == 512

    snap = collector.sample_snapshot()
    assert isinstance(snap, PerfHudSample)
    assert snap.gpu_device_name == "NVIDIA RTX 4090"

    collector.close()
    assert collector.state is CollectorState.CLOSED
    assert nvml.shutdown_calls == 1
    # Closing twice is idempotent and never calls nvmlShutdown again.
    collector.close()
    assert nvml.shutdown_calls == 1
    assert collector.sample() == {}


@pytest.mark.parametrize("readable_parent", [True, False])
@pytest.mark.parametrize(
    "slice_uuid",
    [
        "MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        "MIG-GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee/1/2",
    ],
)
def test_mig_identity_never_reports_board_sensors(
    readable_parent: bool, slice_uuid: str
) -> None:
    class MigNvml(_FakeNvml):
        def nvmlDeviceGetUUID(self, handle: object) -> bytes:
            return (self.uuid if handle == "parent" else slice_uuid).encode()

        def nvmlDeviceGetDeviceHandleFromMigDeviceHandle(self, _handle: object) -> str:
            if not readable_parent:
                raise RuntimeError("parent not accessible")
            return "parent"

    nvml = MigNvml()
    with NvmlPerfHudCollector(
        gpu_uuid=slice_uuid, nvml_module=nvml, include_system=False
    ) as collector:
        sample = collector.sample_snapshot()
    assert sample.gpu_uuid == sample.observed_mig_uuid == slice_uuid
    assert sample.observed_device_uuid == (nvml.uuid if readable_parent else None)
    assert sample.gpu_mem_used_mb == 4096
    assert sample.gpu_temp_c is None
    assert sample.gpu_power_w is None


@pytest.mark.parametrize("result", [None, b"N/A"])
def test_unreadable_uuid_does_not_echo_the_requested_selector(result: bytes | None) -> None:
    class NoUuidNvml(_FakeNvml):
        def nvmlDeviceGetUUID(self, _handle: object) -> bytes:
            if result is None:
                raise RuntimeError("UUID unavailable")
            return result

    with NvmlPerfHudCollector(
        gpu_uuid="GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        nvml_module=NoUuidNvml(),
        include_system=False,
    ) as collector:
        sample = collector.sample_snapshot()
    assert sample.gpu_uuid is None
    assert sample.observed_device_uuid is None
    assert sample.observed_mig_uuid is None
    assert "gpu_uuid" not in sample.to_dict()
    assert sample.to_dict(include_none=True)["observed_device_uuid"] is None


def test_perf_hud_handle_failure_rolls_back_nvml_shutdown() -> None:
    nvml = _FakeNvml(fail_handle=True)
    collector = NvmlPerfHudCollector(
        gpu_index=2,
        include_system=False,
        environ={},
        nvml_module=nvml,
    )
    assert collector.sample() == {}
    assert collector.state is CollectorState.UNAVAILABLE
    assert nvml.init_calls == 1
    assert nvml.shutdown_calls == 1
    assert nvml.bound_by == ("index", 2)

    # Subsequent samples do not retry init; close() does not double-shutdown.
    assert collector.sample() == {}
    assert nvml.init_calls == 1
    collector.close()
    assert collector.state is CollectorState.CLOSED
    assert nvml.shutdown_calls == 1


def test_perf_hud_sample_and_close_are_mutually_exclusive() -> None:
    started = threading.Event()
    allow_finish = threading.Event()
    nvml = _FakeNvml(sample_started=started, allow_sample_finish=allow_finish)
    collector = NvmlPerfHudCollector(
        include_system=False,
        environ={},
        nvml_module=nvml,
    )

    sample_results: list[dict] = []
    close_done = threading.Event()

    t_sample = threading.Thread(target=lambda: sample_results.append(collector.sample()))
    t_sample.start()
    assert started.wait(timeout=2.0)

    def _close() -> None:
        collector.close()
        close_done.set()

    t_close = threading.Thread(target=_close)
    t_close.start()
    # close() must block until the in-flight sample() releases the mutex.
    assert not close_done.wait(timeout=0.05)

    allow_finish.set()
    t_sample.join(timeout=2.0)
    t_close.join(timeout=2.0)

    assert not t_sample.is_alive()
    assert not t_close.is_alive()
    assert close_done.is_set()
    assert nvml.shutdown_during_sample is False
    assert nvml.sample_after_shutdown is False
    assert nvml.shutdown_calls == 1
    assert sample_results[0]["gpu_device_name"] == "NVIDIA RTX 4090"
    assert collector.sample() == {}


def test_perf_hud_degrades_gracefully_without_cgroups_pynvml_or_psutil(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import builtins

    real_import = builtins.__import__

    def _block(name, *args, **kwargs):
        if name in {"pynvml", "psutil"}:
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block)
    monkeypatch.setattr(_cgroup, "_PROC_SELF", tmp_path)
    with NvmlPerfHudCollector(environ={}) as collector:
        assert collector.sample() == {}
        assert collector.state is CollectorState.UNAVAILABLE
    assert collector.state is CollectorState.CLOSED


def test_perf_hud_nvidia_smi_fallback_samples_gpu_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins
    import shutil
    import subprocess

    real_import = builtins.__import__

    def _block(name, *args, **kwargs):
        if name == "pynvml":
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    gpu_uuid = "GPU-58863733-f399-e302-3980-de3a0ead6df1"
    monkeypatch.setattr(builtins, "__import__", _block)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=f"0, {gpu_uuid}, NVIDIA GeForce RTX 4060 Laptop GPU, 37, 191, 8188, 7615, 56, 3.62\n",
            stderr="",
        ),
    )

    with NvmlPerfHudCollector(
        gpu_uuid=gpu_uuid,
        include_system=False,
        allow_nvidia_smi_fallback=True,
        environ={"NVIDIA_VISIBLE_DEVICES": "void"},
    ) as collector:
        snap = collector.sample_snapshot()
        assert collector.state is CollectorState.READY
    assert snap.gpu_device_name == "NVIDIA GeForce RTX 4060 Laptop GPU"
    assert snap.observed_device_uuid == gpu_uuid
    assert snap.gpu_util_pct == 37.0
    assert snap.gpu_mem_used_mb == 191
    assert snap.gpu_mem_total_mb == 8188
    assert snap.gpu_mem_free_mb == 7615
    assert snap.gpu_temp_c == 56
    assert snap.gpu_power_w == 3.62

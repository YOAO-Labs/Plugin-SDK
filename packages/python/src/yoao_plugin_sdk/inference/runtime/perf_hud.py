"""Optional thread-safe NVML, host and Linux cgroup telemetry."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ._cgroup import CgroupUsage

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


class CollectorState(StrEnum):
    """Explicit lifecycle state of an NVML PerfHud collector."""

    UNINITIALIZED = "uninitialized"
    READY = "ready"
    UNAVAILABLE = "unavailable"
    CLOSED = "closed"


COLLECTOR_TRANSITIONS: dict[CollectorState, frozenset[CollectorState]] = {
    CollectorState.UNINITIALIZED: frozenset(
        {CollectorState.READY, CollectorState.UNAVAILABLE, CollectorState.CLOSED}
    ),
    CollectorState.READY: frozenset({CollectorState.CLOSED}),
    CollectorState.UNAVAILABLE: frozenset({CollectorState.CLOSED}),
    CollectorState.CLOSED: frozenset(),
}


def _decode_nvml_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        decoded = value.decode("utf-8", errors="replace").strip()
        return decoded or None
    text = str(value).strip()
    return text or None


_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
_NVML_UUID = re.compile(rf"(?:GPU-{_UUID}|MIG-(?:{_UUID}|GPU-{_UUID}/[0-9]+/[0-9]+))")


def _read_nvml_uuid(nvml: Any, handle: Any) -> str | None:
    try:
        value = _decode_nvml_str(nvml.nvmlDeviceGetUUID(handle))
    except Exception:  # noqa: BLE001
        return None
    return value if value and _NVML_UUID.fullmatch(value) else None


@dataclass(frozen=True, slots=True)
class PerfHudSample:
    """Single point-in-time GPU and optional host/container resource snapshot."""

    gpu_device_name: str | None = None
    gpu_uuid: str | None = None
    gpu_index: int | None = None
    gpu_util_pct: float | None = None
    gpu_mem_used_mb: int | None = None
    gpu_mem_total_mb: int | None = None
    gpu_mem_free_mb: int | None = None
    gpu_temp_c: int | None = None
    gpu_power_w: float | None = None
    cpu_percent: float | None = None
    ram_used_mb: int | None = None
    ram_total_mb: int | None = None
    ram_percent: float | None = None
    process_rss_mb: int | None = None
    observed_device_uuid: str | None = None
    observed_mig_uuid: str | None = None
    container_cpu_percent: float | None = None
    container_memory_percent: float | None = None

    def to_dict(self, *, include_none: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "gpu_device_name": self.gpu_device_name,
            "gpu_uuid": self.gpu_uuid,
            "gpu_index": self.gpu_index,
            "gpu_util_pct": self.gpu_util_pct,
            "gpu_mem_used_mb": self.gpu_mem_used_mb,
            "gpu_mem_total_mb": self.gpu_mem_total_mb,
            "gpu_mem_free_mb": self.gpu_mem_free_mb,
            "gpu_temp_c": self.gpu_temp_c,
            "gpu_power_w": self.gpu_power_w,
            "cpu_percent": self.cpu_percent,
            "ram_used_mb": self.ram_used_mb,
            "ram_total_mb": self.ram_total_mb,
            "ram_percent": self.ram_percent,
            "process_rss_mb": self.process_rss_mb,
            "observed_device_uuid": self.observed_device_uuid,
            "observed_mig_uuid": self.observed_mig_uuid,
            "container_cpu_percent": self.container_cpu_percent,
            "container_memory_percent": self.container_memory_percent,
        }
        if include_none:
            return payload
        return {key: value for key, value in payload.items() if value is not None}


class NvmlPerfHudCollector:
    """Thread-safe NVML + optional psutil collector with explicit rollback on init failure.

    Guarantees:
    - ``sample()`` and ``close()`` are mutually exclusive via an internal lock.
    - If ``nvmlInit()`` succeeds but handle acquisition fails, ``nvmlShutdown()``
      is rolled back immediately inside ``except`` and state transitions to
      ``CollectorState.UNAVAILABLE``.
    - Device binding resolves explicit ``gpu_uuid``, then ``YOAO_PLUGIN_GPU_UUID``,
      then ``AAP_PLUGIN_GPU_UUID``, falling back to ``gpu_index``.
    """

    def __init__(
        self,
        *,
        gpu_index: int = 0,
        gpu_uuid: str | None = None,
        include_system: bool = True,
        allow_nvidia_smi_fallback: bool = False,
        environ: Mapping[str, str] | None = None,
        nvml_module: Any | None = None,
        psutil_module: Any | None = None,
    ) -> None:
        if type(gpu_index) is not int or gpu_index < 0:
            raise ValueError("gpu_index must be a non-negative integer")
        env = os.environ if environ is None else environ
        resolved_uuid = (
            gpu_uuid
            if gpu_uuid is not None
            else (env.get("YOAO_PLUGIN_GPU_UUID") or env.get("AAP_PLUGIN_GPU_UUID"))
        )
        cleaned_uuid = resolved_uuid.strip() if isinstance(resolved_uuid, str) else ""
        self._gpu_index = gpu_index
        self._gpu_uuid: str | None = cleaned_uuid or None
        self._cgroup = CgroupUsage() if include_system else None
        self._allow_nvidia_smi_fallback = bool(allow_nvidia_smi_fallback)
        self._explicit_environ = environ is not None
        self._environ = dict(env)
        self._injected_nvml = nvml_module
        self._injected_psutil = psutil_module

        self._lock = threading.Lock()
        self._state: CollectorState = CollectorState.UNINITIALIZED
        self._nvml: Any | None = None
        self._handle: Any | None = None
        self._nvml_initialized: bool = False
        self._nvidia_smi_bin: str | None = None
        self._gpu_device_name: str | None = None

    @property
    def state(self) -> CollectorState:
        with self._lock:
            return self._state

    @property
    def target_gpu_uuid(self) -> str | None:
        return self._gpu_uuid

    @property
    def target_gpu_index(self) -> int:
        return self._gpu_index

    def _transition_locked(self, target: CollectorState) -> None:
        if target is self._state:
            return
        allowed = COLLECTOR_TRANSITIONS[self._state]
        if target not in allowed:
            raise RuntimeError(
                f"Illegal collector state transition {self._state.value!r} -> {target.value!r}"
            )
        self._state = target

    def _load_nvml_module(self) -> Any | None:
        if self._injected_nvml is not None:
            return self._injected_nvml
        try:
            import pynvml  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return None
        return pynvml

    def _load_psutil_module(self) -> Any | None:
        if self._injected_psutil is not None:
            return self._injected_psutil
        try:
            import psutil  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            return None
        return psutil

    @staticmethod
    def _acquire_handle(nvml: Any, *, gpu_uuid: str | None, gpu_index: int) -> Any:
        if gpu_uuid is not None:
            try:
                return nvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
            except (TypeError, ctypes.ArgumentError):
                return nvml.nvmlDeviceGetHandleByUUID(gpu_uuid.encode("utf-8"))
        return nvml.nvmlDeviceGetHandleByIndex(gpu_index)

    def _visible_devices_disabled(self) -> bool:
        if self._gpu_uuid is not None:
            return False
        env = self._environ if self._explicit_environ else os.environ
        visible = env.get("NVIDIA_VISIBLE_DEVICES")
        return visible is not None and visible.strip().lower() in {"", "none", "void"}

    def _nvidia_smi_path(self) -> str | None:
        if not self._allow_nvidia_smi_fallback or self._injected_nvml is not None:
            return None
        if self._visible_devices_disabled():
            return None
        return shutil.which("nvidia-smi")

    def _ensure_initialized_locked(self) -> None:
        if self._state is not CollectorState.UNINITIALIZED:
            return
        nvml = self._load_nvml_module()
        if nvml is None:
            smi = self._nvidia_smi_path()
            if smi is not None:
                self._nvidia_smi_bin = smi
                self._transition_locked(CollectorState.READY)
                return
            self._transition_locked(CollectorState.UNAVAILABLE)
            return
        try:
            nvml.nvmlInit()
        except Exception:  # noqa: BLE001
            self._transition_locked(CollectorState.UNAVAILABLE)
            return

        try:
            handle = self._acquire_handle(
                nvml, gpu_uuid=self._gpu_uuid, gpu_index=self._gpu_index
            )
        except Exception:  # noqa: BLE001
            try:
                nvml.nvmlShutdown()
            except Exception:  # noqa: BLE001
                pass
            self._nvml = None
            self._handle = None
            self._nvml_initialized = False
            self._transition_locked(CollectorState.UNAVAILABLE)
            return

        self._nvml = nvml
        self._handle = handle
        self._nvml_initialized = True
        try:
            self._gpu_device_name = _decode_nvml_str(nvml.nvmlDeviceGetName(handle))
        except Exception:  # noqa: BLE001
            self._gpu_device_name = None
        self._transition_locked(CollectorState.READY)

    @staticmethod
    def _parse_smi_int(raw: str) -> int | None:
        cleaned = raw.strip()
        if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
            return None
        try:
            return int(round(float(cleaned)))
        except ValueError:
            return None

    @staticmethod
    def _parse_smi_float(raw: str) -> float | None:
        cleaned = raw.strip()
        if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "[NOT SUPPORTED]"}:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None

    def _sample_nvidia_smi_locked(self) -> dict[str, Any]:
        smi = self._nvidia_smi_bin
        if not smi or self._visible_devices_disabled():
            return {}
        cmd = [
            smi,
            "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total,memory.free,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        if self._gpu_uuid is not None:
            cmd.extend(["-i", self._gpu_uuid])
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return {}
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}

        chosen: list[str] | None = None
        for line in proc.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 9:
                continue
            if self._gpu_uuid is not None:
                if parts[1].lower() == self._gpu_uuid.lower():
                    chosen = parts
                    break
                if chosen is None:
                    chosen = parts
            else:
                idx = self._parse_smi_int(parts[0])
                if idx == self._gpu_index:
                    chosen = parts
                    break
        if chosen is None:
            return {}

        out: dict[str, Any] = {}
        idx = self._parse_smi_int(chosen[0])
        if idx is not None:
            out["gpu_index"] = idx
        uuid = chosen[1] if _NVML_UUID.fullmatch(chosen[1]) else None
        if uuid is not None:
            out["gpu_uuid"] = uuid
            if uuid.startswith("GPU-"):
                out["observed_device_uuid"] = uuid
            else:
                out["observed_mig_uuid"] = uuid
        if chosen[2] and chosen[2].upper() not in {"N/A", "[N/A]"}:
            out["gpu_device_name"] = chosen[2]
        util = self._parse_smi_float(chosen[3])
        if util is not None:
            out["gpu_util_pct"] = util
        mem_used = self._parse_smi_int(chosen[4])
        if mem_used is not None:
            out["gpu_mem_used_mb"] = mem_used
        mem_total = self._parse_smi_int(chosen[5])
        if mem_total is not None:
            out["gpu_mem_total_mb"] = mem_total
        mem_free = self._parse_smi_int(chosen[6])
        if mem_free is not None:
            out["gpu_mem_free_mb"] = mem_free

        if (
            "observed_mig_uuid" in out
            or (self._gpu_uuid or "").startswith("MIG-")
            or (uuid is None and self._gpu_uuid is not None)
        ):
            return out

        temp = self._parse_smi_int(chosen[7])
        if temp is not None:
            out["gpu_temp_c"] = temp
        power = self._parse_smi_float(chosen[8])
        if power is not None:
            out["gpu_power_w"] = round(power, 2)
        return out

    def _sample_gpu_locked(self) -> dict[str, Any]:
        if self._state is not CollectorState.READY:
            return {}
        if self._nvml is None or self._handle is None:
            if self._nvidia_smi_bin is not None:
                return self._sample_nvidia_smi_locked()
            return {}
        nvml = self._nvml
        handle = self._handle
        out: dict[str, Any] = {}

        name = self._gpu_device_name
        if name is None:
            try:
                name = _decode_nvml_str(nvml.nvmlDeviceGetName(handle))
                self._gpu_device_name = name
            except Exception:  # noqa: BLE001
                name = None
        if name is not None:
            out["gpu_device_name"] = name

        uuid = _read_nvml_uuid(nvml, handle)
        if uuid is not None:
            out["gpu_uuid"] = uuid
            if uuid.startswith("GPU-"):
                out["observed_device_uuid"] = uuid
            else:
                out["observed_mig_uuid"] = uuid
                try:
                    parent = nvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(handle)
                except Exception:  # noqa: BLE001
                    pass
                else:
                    parent_uuid = _read_nvml_uuid(nvml, parent)
                    if parent_uuid is not None and parent_uuid.startswith("GPU-"):
                        out["observed_device_uuid"] = parent_uuid

        try:
            out["gpu_index"] = int(nvml.nvmlDeviceGetIndex(handle))
        except Exception:  # noqa: BLE001
            if self._gpu_uuid is None:
                out["gpu_index"] = self._gpu_index

        try:
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            out["gpu_util_pct"] = float(util.gpu)
        except Exception:  # noqa: BLE001
            pass

        try:
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            out["gpu_mem_used_mb"] = int(mem.used // (1024 * 1024))
            out["gpu_mem_total_mb"] = int(mem.total // (1024 * 1024))
            out["gpu_mem_free_mb"] = int(mem.free // (1024 * 1024))
        except Exception:  # noqa: BLE001
            pass

        # An index identifies a physical NVML handle. With a UUID selector we
        # need a successful physical UUID read before reporting board sensors.
        if "observed_mig_uuid" in out or (uuid is None and self._gpu_uuid is not None):
            return out

        try:
            temp_sensor = getattr(nvml, "NVML_TEMPERATURE_GPU", 0)
            out["gpu_temp_c"] = int(nvml.nvmlDeviceGetTemperature(handle, temp_sensor))
        except Exception:  # noqa: BLE001
            pass

        try:
            mw = nvml.nvmlDeviceGetPowerUsage(handle)
            out["gpu_power_w"] = round(float(mw) / 1000.0, 2)
        except Exception:  # noqa: BLE001
            pass

        return out

    def _sample_system(self) -> dict[str, Any]:
        if self._cgroup is None:
            return {}
        cpu, memory = self._cgroup.sample()
        out: dict[str, Any] = {
            "container_cpu_percent": cpu,
            "container_memory_percent": memory,
        }
        psutil = self._load_psutil_module()
        if psutil is None:
            return out
        try:
            out["cpu_percent"] = float(psutil.cpu_percent(interval=None))
        except Exception:  # noqa: BLE001
            pass
        try:
            vm = psutil.virtual_memory()
            out["ram_used_mb"] = int(vm.used // (1024 * 1024))
            out["ram_total_mb"] = int(vm.total // (1024 * 1024))
            out["ram_percent"] = float(vm.percent)
        except Exception:  # noqa: BLE001
            pass
        try:
            rss = psutil.Process().memory_info().rss
            out["process_rss_mb"] = int(rss // (1024 * 1024))
        except Exception:  # noqa: BLE001
            pass
        return out

    def sample_snapshot(self) -> PerfHudSample:
        """Capture a typed GPU + optional system snapshot under mutual exclusion."""
        with self._lock:
            if self._state is CollectorState.CLOSED:
                return PerfHudSample()
            self._ensure_initialized_locked()
            data = self._sample_gpu_locked()
            data.update(self._sample_system())
            return PerfHudSample(**data)

    def sample(self) -> dict[str, Any]:
        """Capture a dictionary snapshot suitable for /health or PerfHud headers."""
        return self.sample_snapshot().to_dict()

    def close(self) -> None:
        """Idempotently shut down NVML under the same lock used by ``sample()``."""
        with self._lock:
            if self._state is CollectorState.CLOSED:
                return
            nvml = self._nvml
            initialized = self._nvml_initialized
            self._nvml = None
            self._handle = None
            self._nvml_initialized = False
            self._nvidia_smi_bin = None
            self._transition_locked(CollectorState.CLOSED)
            if initialized and nvml is not None:
                try:
                    nvml.nvmlShutdown()
                except Exception:  # noqa: BLE001
                    pass

    def __enter__(self) -> NvmlPerfHudCollector:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "COLLECTOR_TRANSITIONS",
    "CollectorState",
    "NvmlPerfHudCollector",
    "PerfHudSample",
]

"""真实设备探测 + 失败 latch CPU (pytorch backend 共性叶子函数)。

``torch.cuda.is_available()`` 只查驱动可见性, GPU 上下文损坏 (如笔记本挂起/恢复后的
``CUDA error: unknown error``) 时它仍返回 True, 但任何 CUDA 算子会抛错。这里用一次
**真实显存分配**探测, 探测失败即进入显式 ``DeviceState``:
- ``effective_device`` 允许回退时进入 ``CPU_FALLBACK`` (``effective == "cpu"``)
- ``require_gpu_device`` 不允许回退时进入 ``GPU_UNAVAILABLE`` (``effective is None``),
  绝不锁存 ``"cpu"`` 误导 ``/health``。

torch 故意惰性 import 在 try 内: onnx / 纯 CPU 环境无 torch 时 ``effective_device``
对非 ``"cpu"`` 配置一律回退 ``"cpu"`` (与 ``gpu.py`` 的 ``free_gpu_memory`` 一致——
torch 刻意不在本包依赖里, 避免 editable 安装覆盖 base image 预装 torch)。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging
import sys
import threading

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


logger = logging.getLogger("yoao_plugin_sdk.inference.runtime.device")


class DeviceStatus(StrEnum):
    """Explicit process-level compute device probe status."""

    UNPROBED = "unprobed"
    GPU_READY = "gpu_ready"
    CPU_FALLBACK = "cpu_fallback"
    GPU_UNAVAILABLE = "gpu_unavailable"


@dataclass(frozen=True, slots=True)
class DeviceState:
    """Immutable process-level device state replacing nullable string caches."""

    status: DeviceStatus = DeviceStatus.UNPROBED
    configured: str | None = None
    effective: str | None = None
    reason: str | None = None


_device_state: DeviceState = DeviceState()
_state_lock = threading.Lock()
_probe_lock = threading.Lock()


class DeviceUnavailableError(RuntimeError):
    """配置的 GPU 不可用，且当前 backend 不支持 CPU fallback。"""


def _normalize_configured(configured: str) -> str:
    if not isinstance(configured, str):
        raise ValueError("configured device must be a non-empty string")
    normalized = configured.strip().lower()
    if not normalized:
        raise ValueError("configured device must be a non-empty string")
    return normalized


def _check_configured_conflict(state: DeviceState, normalized: str) -> None:
    if state.configured is not None and state.configured != normalized:
        raise ValueError(
            f"conflicting configured device {normalized!r}; "
            f"process already bound to {state.configured!r}"
        )


def device_state() -> DeviceState:
    """返回当前不可变进程级设备状态快照。"""
    with _state_lock:
        return _device_state


def reset_device_state() -> None:
    """重置进程级设备状态为 UNPROBED（仅供测试隔离使用）。"""
    global _device_state
    with _state_lock:
        _device_state = DeviceState()


def is_device_error(exc: BaseException) -> bool:
    """判断异常是否表明 CUDA / 驱动 / 运行时不可用。

    OOM 是容量问题，不能用永久 CPU latch 掩盖；文件、配置、权重等错误
    也不应污染进程级设备状态。检查 cause/context 链，兼容上层 wrapper 重包装异常。
    """
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        parts.append(f"{type(current).__name__}: {current}".lower())
        current = current.__cause__ or current.__context__
    message = " ".join(parts)
    if "outofmemory" in message or "out of memory" in message:
        return False
    # 这些错误通常由输入、索引或算子参数触发；即使 CUDA context 随后被污染，也不能
    # 把业务 bug 永久伪装成“设备不可用”并切到 CPU。
    non_device_markers = (
        "device-side assert",
        "illegal memory access",
        "misaligned address",
        "cudnn_status_bad_param",
        "cublas_status_invalid_value",
        "cusolver_status_invalid_value",
    )
    if any(marker in message for marker in non_device_markers):
        return False
    markers = (
        "cuda error: unknown error",
        "cuda unknown error",
        "no cuda gpus are available",
        "cuda error: initialization error",
        "cuda error: system not yet initialized",
        "cuda is not available",
        "cuda driver",
        "cuda runtime",
        "cuda initialization",
        "cuda-capable device",
        "invalid device ordinal",
        "driver shutting down",
        "found no nvidia driver",
        "not compiled with cuda",
        "no kernel image is available",
        "cudnn_status_not_initialized",
        "cudnn_status_internal_error",
        "cudnn_status_execution_failed",
        "cublas_status_not_initialized",
        "cublas_status_arch_mismatch",
        "cublas_status_execution_failed",
        "cusolver_status_not_initialized",
    )
    return any(marker in message for marker in markers)


def _probe_cuda(normalized: str) -> tuple[bool, str | None]:
    if normalized == "cpu":
        return False, "configured cpu"
    try:
        import torch  # noqa: PLC0415
    except Exception:  # noqa: BLE001
        logger.warning("torch 不可用; GPU 不可用 (%s)", normalized)
        return False, "torch unavailable"
    try:
        available = torch.cuda.is_available()
    except Exception as exc:  # noqa: BLE001
        if not is_device_error(exc):
            raise
        logger.warning("CUDA 可用性检查失败 (%s): %s", normalized, exc)
        return False, str(exc)
    if not available:
        return False, "cuda is not available"
    try:
        # .item() 强制同步，避免异步 CUDA 错误在 probe 返回后才暴露。
        torch.zeros(1, device=normalized).item()
    except Exception as exc:  # noqa: BLE001
        if not is_device_error(exc):
            raise
        logger.warning("CUDA 探测失败 (%s): %s", normalized, exc)
        return False, str(exc)
    return True, None


def _resolve_device(
    configured: str, *, allow_cpu_fallback: bool
) -> DeviceState:
    global _device_state
    normalized = _normalize_configured(configured)

    with _state_lock:
        _check_configured_conflict(_device_state, normalized)
        if _device_state.status is not DeviceStatus.UNPROBED:
            if (
                allow_cpu_fallback
                and _device_state.status is DeviceStatus.GPU_UNAVAILABLE
            ):
                _device_state = DeviceState(
                    status=DeviceStatus.CPU_FALLBACK,
                    configured=_device_state.configured,
                    effective="cpu",
                    reason=_device_state.reason,
                )
            return _device_state

    # 真实 CUDA 操作不占 _state_lock：即使驱动调用卡住，health/latch
    # 仍能读写状态。_probe_lock 只保证首次探测最多执行一次。
    with _probe_lock:
        with _state_lock:
            _check_configured_conflict(_device_state, normalized)
            if _device_state.status is not DeviceStatus.UNPROBED:
                if (
                    allow_cpu_fallback
                    and _device_state.status is DeviceStatus.GPU_UNAVAILABLE
                ):
                    _device_state = DeviceState(
                        status=DeviceStatus.CPU_FALLBACK,
                        configured=_device_state.configured,
                        effective="cpu",
                        reason=_device_state.reason,
                    )
                return _device_state

        cuda_ready, reason = _probe_cuda(normalized)
        if cuda_ready and normalized.startswith("cuda"):
            candidate = DeviceState(
                status=DeviceStatus.GPU_READY,
                configured=normalized,
                effective=normalized,
            )
        elif allow_cpu_fallback:
            candidate = DeviceState(
                status=DeviceStatus.CPU_FALLBACK,
                configured=normalized,
                effective="cpu",
                reason=reason,
            )
        else:
            candidate = DeviceState(
                status=DeviceStatus.GPU_UNAVAILABLE,
                configured=normalized,
                effective=None,
                reason=reason,
            )

        with _state_lock:
            # CAS 式提交：探测期间若并发 latch 了 CPU，绝不用旧 CUDA
            # 探测结果覆盖。
            if _device_state.status is DeviceStatus.UNPROBED:
                _device_state = candidate
            else:
                _check_configured_conflict(_device_state, normalized)
                if (
                    allow_cpu_fallback
                    and _device_state.status is DeviceStatus.GPU_UNAVAILABLE
                ):
                    _device_state = DeviceState(
                        status=DeviceStatus.CPU_FALLBACK,
                        configured=_device_state.configured,
                        effective="cpu",
                        reason=_device_state.reason,
                    )
            return _device_state


def effective_device(configured: str) -> str:
    """真实可用的推理设备, 缓存 (latch)。

    首次调用: 若 configured 非 cpu 且 torch.cuda 可用, 用 ``torch.zeros(1, device=)``
    真分配一块显存探测; 探测失败即进入 ``CPU_FALLBACK``。后续调用直接返回缓存值，
    并校验规范化后的 ``configured`` 不与已绑定设备冲突。
    """
    state = _resolve_device(configured, allow_cpu_fallback=True)
    assert state.effective is not None
    return state.effective


def latch_cpu(reason: str) -> bool:
    """把有效设备单调 latch 到 CPU，返回本次是否发生状态迁移。"""
    global _device_state
    with _state_lock:
        changed = _device_state.status is not DeviceStatus.CPU_FALLBACK
        _device_state = DeviceState(
            status=DeviceStatus.CPU_FALLBACK,
            configured=_device_state.configured,
            effective="cpu",
            reason=reason,
        )
    if changed:
        logger.warning("推理设备退回 CPU: %s", reason)
    return changed


def effective_device_value() -> str | None:
    """读当前缓存的有效设备原值, 供 ``/health`` 暴露。

    ``UNPROBED`` 与 ``GPU_UNAVAILABLE`` 均返回 ``None``，绝不以 ``"cpu"`` 误导。
    """
    with _state_lock:
        return _device_state.effective


def require_gpu_device(configured: str = "cuda") -> str:
    """返回可用 CUDA 设备；探测失败时进入 GPU_UNAVAILABLE 并明确拒绝 GPU-only backend。"""
    state = _resolve_device(configured, allow_cpu_fallback=False)
    if (
        state.status is not DeviceStatus.GPU_READY
        or state.effective is None
        or not state.effective.startswith("cuda")
    ):
        raise DeviceUnavailableError(
            f"configured GPU device {configured!r} is unavailable; CPU fallback is not supported"
        )
    return state.effective


__all__ = [
    "DeviceState",
    "DeviceStatus",
    "DeviceUnavailableError",
    "device_state",
    "effective_device",
    "effective_device_value",
    "is_device_error",
    "latch_cpu",
    "require_gpu_device",
    "reset_device_state",
]

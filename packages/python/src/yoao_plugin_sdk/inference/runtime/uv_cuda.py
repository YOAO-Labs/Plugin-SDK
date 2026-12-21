"""Synchronous CUDA qualification for one admitted physical GPU, without Torch."""

from __future__ import annotations

import ctypes
import os
import threading
from ctypes import POINTER, byref, c_int, c_size_t, c_uint, c_ulonglong, c_void_p
from typing import Any, Literal
from uuid import UUID

_CUuuid = ctypes.c_char * 16
_WORKING_SET_BYTES = 32 * 1024**2


def _check_status(status: int, function: Any, _arguments: tuple[object, ...]) -> None:
    if status != 0:
        raise RuntimeError(f"{function.__name__} failed with CUDA status {status}")


def _load(name: str, **signatures: tuple[type, ...]) -> ctypes.CDLL:
    try:
        library = ctypes.CDLL(name)
        for symbol, arguments in signatures.items():
            function = getattr(library, symbol)
            function.argtypes = arguments
            function.restype = c_int
            function.errcheck = _check_status
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load required CUDA API from {name}") from exc
    return library


class CudaMemoryProbe:
    """Bind measurements and allocations to this process and CUDA context."""

    def __init__(self, expected_uuid: str, library_name: str) -> None:
        if not library_name:
            raise RuntimeError("A CUDA runtime library is required")
        raw_uuid = expected_uuid.removeprefix("GPU-")
        try:
            uuid = UUID(raw_uuid)
        except ValueError as exc:
            raise RuntimeError("A physical NVIDIA GPU UUID is required") from exc
        if raw_uuid == expected_uuid or not uuid.int or raw_uuid.lower() != str(uuid):
            raise RuntimeError("A physical NVIDIA GPU UUID is required")
        self._uuid = uuid.bytes
        self._pid = os.getpid()
        self._runtime = _load(
            library_name,
            cudaGetDeviceCount=(POINTER(c_int),),
            cudaGetDevice=(POINTER(c_int),),
            cudaSetDevice=(c_int,),
            cudaDeviceSynchronize=(),
            cudaMemGetInfo=(POINTER(c_size_t), POINTER(c_size_t)),
            cudaMalloc=(POINTER(c_void_p), c_size_t),
            cudaMemset=(c_void_p, c_int, c_size_t),
            cudaFree=(c_void_p,),
        )
        # The driver v2 UUID identifies a MIG slice separately from its parent.
        self._driver = _load(
            "libcuda.so.1",
            cuInit=(c_uint,),
            cuDeviceGet=(POINTER(c_int), c_int),
            cuDeviceGetUuid_v2=(POINTER(_CUuuid), c_int),
            cuCtxGetCurrent=(POINTER(c_void_p),),
            cuCtxGetId=(c_void_p, POINTER(c_ulonglong)),
        )
        self._driver.cuInit(0)
        self._context_id = self._current_context()

    def _current_context(self) -> int:
        if os.getpid() != self._pid:
            raise RuntimeError("Cannot reuse a CUDA probe after fork")
        count = c_int()
        self._runtime.cudaGetDeviceCount(byref(count))
        if count.value != 1:
            raise RuntimeError("Exactly one visible CUDA device is required")
        ordinal = c_int(-1)
        self._runtime.cudaGetDevice(byref(ordinal))
        if ordinal.value != 0:
            raise RuntimeError("The active CUDA device must be logical device 0")
        device = c_int()
        uuid = _CUuuid()
        self._driver.cuDeviceGet(byref(device), 0)
        self._driver.cuDeviceGetUuid_v2(byref(uuid), device)
        if uuid.raw != self._uuid:
            raise RuntimeError("CUDA device 0 does not match the allocated GPU UUID")

        # Pool workers can start without a current context. Never switch away
        # from an existing one or mistake a recycled context handle for its owner.
        context = c_void_p()
        self._driver.cuCtxGetCurrent(byref(context))
        if not context:
            self._runtime.cudaSetDevice(0)
        context_id = c_ulonglong()
        self._driver.cuCtxGetId(None, byref(context_id))
        return context_id.value

    def _require_context(self) -> None:
        if self._current_context() != self._context_id:
            raise RuntimeError("CUDA context changed during qualification")

    def used_bytes(self) -> int:
        """Return device-wide used bytes after completing pending CUDA work."""
        self._require_context()
        free, total = c_size_t(-1), c_size_t()
        self._runtime.cudaDeviceSynchronize()
        self._runtime.cudaMemGetInfo(byref(free), byref(total))
        if total.value == 0 or free.value > total.value:
            raise RuntimeError("cudaMemGetInfo returned inconsistent memory sizes")
        return total.value - free.value

    def probe_working_set(self) -> CudaWorkingSet:
        """Allocate and touch device memory for the managed unload cycle."""
        return CudaWorkingSet(self)


class CudaWorkingSet:
    """One device allocation owned until the pool calls close()."""

    def __init__(self, probe: CudaMemoryProbe) -> None:
        self._probe = probe
        self._lock = threading.Lock()
        probe._require_context()
        runtime = probe._runtime
        pointer = c_void_p()
        runtime.cudaMalloc(byref(pointer), _WORKING_SET_BYTES)
        if not pointer:
            raise RuntimeError("cudaMalloc returned a null device pointer")
        try:
            runtime.cudaMemset(pointer, 1, _WORKING_SET_BYTES)
            runtime.cudaDeviceSynchronize()
        except BaseException:
            runtime.cudaFree(pointer)
            raise
        self._allocation: c_void_p | Literal["uncertain", "closed"] = pointer

    def close(self) -> None:
        self._probe._require_context()
        with self._lock:
            if self._allocation == "closed":
                return
            if self._allocation == "uncertain":
                raise RuntimeError("Previous cudaFree did not confirm release")
            pointer = self._allocation
            # cudaFree can also report earlier asynchronous errors. Retrying an
            # ambiguous free could release a different allocation at this address.
            self._allocation = "uncertain"
            self._probe._runtime.cudaFree(pointer)
            self._allocation = "closed"

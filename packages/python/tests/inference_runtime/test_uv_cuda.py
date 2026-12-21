"""Exercise the CUDA C boundary without loading a host driver or using a GPU."""

from __future__ import annotations

import asyncio
import ctypes
import hashlib
from ctypes import POINTER, c_int, c_size_t, c_uint, c_ulonglong, c_void_p
from types import SimpleNamespace
from uuid import UUID

import pytest

from yoao_plugin_sdk.inference.runtime.uv_cuda import CudaMemoryProbe
from yoao_plugin_sdk.inference.runtime.uv_qualification import qualify_uv_gpu

_GPU = "GPU-1200abcd-3000-4234-8efe-456789abcdef"
_POINTER = 0x7F0000001234


@pytest.fixture
def cuda(monkeypatch):
    state = SimpleNamespace(
        count=1,
        ordinal=0,
        uuid=UUID(_GPU[4:]).bytes,
        context=123,
        context_id=2**33 + 1,
        total=24 * 1024**3,
        free=13 * 1024**3,
        pointer=_POINTER,
        calls=[],
        failure=None,
    )
    runtime = SimpleNamespace()
    driver = SimpleNamespace()
    libraries = {
        "libcuda.so.1": driver,
        "libcudart.so.12": runtime,
        "libcudart.so.13": runtime,
    }

    def load(name):
        if name not in libraries:
            raise OSError(name)
        return libraries[name]

    monkeypatch.setattr(ctypes, "CDLL", load)

    def export(library, name, *types):
        def register(implementation):
            def call(*args):
                state.calls.append((name, *args))
                if state.failure == name:
                    return 700
                return implementation(*args) or 0

            native = ctypes.CFUNCTYPE(c_int, *types)(call)
            native.__name__ = name
            setattr(library, name, native)

        return register

    @export(driver, "cuInit", c_uint)
    def init(flags):
        return flags

    @export(runtime, "cudaGetDeviceCount", POINTER(c_int))
    def count(output):
        output[0] = state.count

    @export(runtime, "cudaGetDevice", POINTER(c_int))
    def current(output):
        output[0] = state.ordinal

    @export(driver, "cuDeviceGet", POINTER(c_int), c_int)
    def device(output, ordinal):
        output[0] = 17
        return ordinal

    @export(driver, "cuDeviceGetUuid_v2", c_void_p, c_int)
    def uuid(output, handle):
        ctypes.memmove(output, state.uuid, 16)
        return int(handle != 17)

    @export(driver, "cuCtxGetCurrent", POINTER(c_void_p))
    def context(output):
        output[0] = state.context

    @export(runtime, "cudaSetDevice", c_int)
    def activate(ordinal):
        state.context = 123
        return ordinal

    @export(driver, "cuCtxGetId", c_void_p, POINTER(c_ulonglong))
    def context_id(context, output):
        output[0] = state.context_id
        return int(not state.context)

    @export(runtime, "cudaDeviceSynchronize")
    def synchronize():
        return 0

    @export(runtime, "cudaMemGetInfo", POINTER(c_size_t), POINTER(c_size_t))
    def memory(free, total):
        free[0] = state.free
        total[0] = state.total

    @export(runtime, "cudaMalloc", POINTER(c_void_p), c_size_t)
    def allocate(output, size):
        output[0] = state.pointer
        state.free -= size

    @export(runtime, "cudaMemset", c_void_p, c_int, c_size_t)
    def fill(pointer, value, size):
        return int(pointer != _POINTER or size != 32 * 1024**2)

    @export(runtime, "cudaFree", c_void_p)
    def release(pointer):
        state.free += 32 * 1024**2
        return int(pointer != _POINTER)

    return state


@pytest.fixture
def uv_package(cuda, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name, value in {
        "YOAO_PLUGIN_GPU_UUID": _GPU,
        "YOAO_PLUGIN_EXECUTION_MODE": "uv_venv",
        "YOAO_PLUGIN_DEVICE": "cuda:0",
        "CUDA_VISIBLE_DEVICES": _GPU,
        "YOAO_PLUGIN_GPU_KEYRING_FILE": "keyring.json",
        "YOAO_PLUGIN_INSTALLATION_ID": "installation",
        "YOAO_PLUGIN_REGISTRY_ID": "registry",
        "YOAO_PLUGIN_GPU_RESOURCE_ID": "resource",
        "YOAO_PLUGIN_ASSET_MANIFEST_SHA256": "a" * 64,
    }.items():
        monkeypatch.setenv(name, value)
    for name in (
        "YOAO_PLUGIN_LOCKFILE",
        "YOAO_PLUGIN_OCI_ARTIFACT",
        "YOAO_PLUGIN_IMAGE_ID",
        "YOAO_PLUGIN_QUALIFICATION_FILE",
        "YOAO_PLUGIN_QUALIFICATION_SHA256",
    ):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "requirements.lock").write_bytes(b"decoy")
    return tmp_path


def _qualify():
    return asyncio.run(
        qualify_uv_gpu(
            library_name="libcudart.so.12",
            gpu_facts={"device_uuid": _GPU, "driver_version": "555.42"},
        )
    )


@pytest.mark.parametrize("selected", ["uv.lock", "locks/cuda/dependencies.txt"])
def test_qualification_hashes_selected_lockfile(uv_package, monkeypatch, selected):
    lockfile = uv_package / selected
    lockfile.parent.mkdir(parents=True, exist_ok=True)
    lockfile.write_bytes(b"selected\r\n")
    monkeypatch.setenv("YOAO_PLUGIN_LOCKFILE", selected)

    report = _qualify().report

    assert report["lockfile_sha256"] == hashlib.sha256(b"selected\r\n").hexdigest()


@pytest.mark.parametrize(
    "selected",
    [
        None,
        "",
        "missing.lock",
        "locks",
        "locks/../requirements.lock",
        "link.lock",
        "linked/cuda.lock",
        "{root}/requirements.lock",
    ],
)
def test_qualification_rejects_invalid_lockfile(uv_package, monkeypatch, selected):
    locks = uv_package / "locks"
    locks.mkdir()
    (locks / "cuda.lock").write_bytes(b"cuda")
    (uv_package / "link.lock").symlink_to(locks / "cuda.lock")
    (uv_package / "linked").symlink_to(locks)
    if selected is not None:
        monkeypatch.setenv("YOAO_PLUGIN_LOCKFILE", selected.format(root=uv_package))

    with pytest.raises(RuntimeError, match="YOAO_PLUGIN_LOCKFILE"):
        _qualify()


@pytest.mark.parametrize(
    "library,uuid", [("libcudart.so.12", _GPU), ("libcudart.so.13", _GPU.upper())]
)
def test_measures_touched_working_set_and_releases_exactly_once(cuda, library, uuid):
    probe = CudaMemoryProbe(uuid, library)
    assert probe.used_bytes() == 11 * 1024**3
    names = [name for name, *_ in cuda.calls]
    assert names.index("cudaDeviceSynchronize") < names.index("cudaMemGetInfo")

    cuda.context = None  # A new pool worker without a current context.
    owned = probe.probe_working_set()
    assert probe.used_bytes() == 11 * 1024**3 + 32 * 1024**2
    assert any(name == "cudaMemset" for name, *_ in cuda.calls)
    owned.close()
    owned.close()
    assert cuda.calls.count(("cudaFree", _POINTER)) == 1
    assert probe.used_bytes() == 11 * 1024**3


@pytest.mark.parametrize(
    ("field", "value"),
    [("count", 0), ("count", 2), ("ordinal", 1), ("uuid", b"\xff" * 16)],
)
def test_refuses_wrong_visible_device_before_binding_context(cuda, field, value):
    cuda.context = None
    setattr(cuda, field, value)
    with pytest.raises(RuntimeError):
        CudaMemoryProbe(_GPU, "libcudart.so.12")
    assert not any(name == "cudaSetDevice" for name, *_ in cuda.calls)


def test_requires_requested_runtime_and_full_physical_uuid(cuda):
    with pytest.raises(RuntimeError):
        CudaMemoryProbe(_GPU, "libcudart.so.11")
    with pytest.raises(RuntimeError):
        CudaMemoryProbe(_GPU.replace("GPU-", "MIG-"), "libcudart.so.12")
    assert not cuda.calls


def test_foreign_context_cannot_measure_build_or_release(cuda):
    probe = CudaMemoryProbe(_GPU, "libcudart.so.13")
    owned = probe.probe_working_set()
    cuda.calls.clear()
    cuda.context_id += 2**32  # Same handle, new context.
    for operation in (probe.used_bytes, probe.probe_working_set, owned.close):
        with pytest.raises(RuntimeError):
            operation()
    forbidden = {"cudaSetDevice", "cudaMemGetInfo", "cudaMalloc", "cudaFree"}
    assert forbidden.isdisjoint(name for name, *_ in cuda.calls)
    cuda.context_id -= 2**32
    owned.close()
    assert cuda.free == 13 * 1024**3


def test_forked_child_never_enters_cuda(cuda, monkeypatch):
    probe = CudaMemoryProbe(_GPU, "libcudart.so.12")
    owned = probe.probe_working_set()
    cuda.calls.clear()
    with monkeypatch.context() as child:
        child.setattr(
            "yoao_plugin_sdk.inference.runtime.uv_cuda.os",
            SimpleNamespace(getpid=lambda: -1),
        )
        for operation in (probe.used_bytes, probe.probe_working_set, owned.close):
            with pytest.raises(RuntimeError):
                operation()
    assert not cuda.calls
    owned.close()


@pytest.mark.parametrize("free,total", [(0, 0), (11, 10)])
def test_inconsistent_counters_are_not_measurements(cuda, free, total):
    probe = CudaMemoryProbe(_GPU, "libcudart.so.12")
    cuda.free, cuda.total = free, total
    with pytest.raises(RuntimeError):
        probe.used_bytes()


@pytest.mark.parametrize(
    "failure",
    [
        "cuInit",
        "cuDeviceGetUuid_v2",
        "cudaGetDevice",
        "cudaDeviceSynchronize",
        "cudaMemGetInfo",
    ],
)
def test_failed_native_calls_never_produce_a_measurement(cuda, failure):
    cuda.failure = failure
    with pytest.raises(RuntimeError, match=f"{failure}.*700"):
        CudaMemoryProbe(_GPU, "libcudart.so.12").used_bytes()


@pytest.mark.parametrize(
    "failure", ["cudaMalloc", "cudaMemset", "cudaDeviceSynchronize"]
)
def test_failed_build_releases_only_acquired_memory(cuda, failure):
    probe = CudaMemoryProbe(_GPU, "libcudart.so.12")
    cuda.failure = failure
    with pytest.raises(RuntimeError, match=f"{failure}.*700"):
        probe.probe_working_set()
    assert cuda.free == 13 * 1024**3


def test_null_allocation_is_not_a_working_set(cuda):
    probe = CudaMemoryProbe(_GPU, "libcudart.so.12")
    cuda.pointer = None
    with pytest.raises(RuntimeError):
        probe.probe_working_set()
    assert not any(name in {"cudaMemset", "cudaFree"} for name, *_ in cuda.calls)


def test_failed_free_neither_claims_success_nor_reuses_address(cuda):
    owned = CudaMemoryProbe(_GPU, "libcudart.so.13").probe_working_set()
    cuda.failure = "cudaFree"
    with pytest.raises(RuntimeError, match="cudaFree.*700"):
        owned.close()
    cuda.failure = None
    with pytest.raises(RuntimeError):
        owned.close()
    assert cuda.calls.count(("cudaFree", _POINTER)) == 1

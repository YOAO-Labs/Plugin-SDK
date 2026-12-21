"""Measure CUDA release in the serving uv process, without an OCI image or bundled weights."""

from __future__ import annotations

import gc
import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from yoao_lifecycle_contract import (
    MAX_UNLOADED_SPREAD_MB,
    MIN_WORKING_SET_RECOVERY_RATIO,
)

from .managed_pool import BuildArtifact, ManagedLruPool, ManagedPoolBusyError
from .uv_cuda import CudaMemoryProbe


def _cycle(before: int, loaded: int, after: int) -> list[int]:
    working_set = loaded - before
    if (
        working_set <= 0
        or loaded - after < working_set * MIN_WORKING_SET_RECOVERY_RATIO
    ):
        raise RuntimeError("CUDA working set was not loaded and released")
    return [before, loaded, after]


def _check_spread(cycles: list[list[int]]) -> None:
    cold = [value for before, _, after in cycles for value in (before, after)]
    if max(cold) - min(cold) > MAX_UNLOADED_SPREAD_MB * 1024**2:
        raise RuntimeError("CUDA unloaded memory is unstable")


@dataclass
class UvGpuQualification:
    probe: CudaMemoryProbe
    report: dict[str, Any]
    model_cycles: dict[str, list[list[int]]] = field(default_factory=dict, init=False)

    def verify_model(
        self,
        key: str,
        build: Callable[[], Any],
        cleanup: Callable[[], None] | None = None,
    ) -> None:
        """Run inside the admitted, serialized native builder before publishing a model."""
        if key in self.model_cycles:
            return

        def release() -> None:
            gc.collect()
            if cleanup is not None:
                cleanup()

        # Initialize persistent framework contexts before measuring the model working set.
        try:
            build()
        finally:
            release()
        cycles = []
        for _ in range(2):
            before = self.probe.used_bytes()
            try:
                model = build()
                try:
                    loaded = self.probe.used_bytes()
                finally:
                    del model
            finally:
                release()
            cycles.append(_cycle(before, loaded, self.probe.used_bytes()))
        _check_spread(cycles)
        self.model_cycles[key] = cycles


async def qualify_uv_gpu(
    *, library_name: str, gpu_facts: dict[str, Any]
) -> UvGpuQualification:
    """Exercise real GPU pool ownership before enforce, even on a weight-free install."""
    env = os.environ
    uuid = env["YOAO_PLUGIN_GPU_UUID"]
    if (
        env.get("YOAO_PLUGIN_EXECUTION_MODE") != "uv_venv"
        or env.get("YOAO_PLUGIN_DEVICE") != "cuda:0"
        or env.get("CUDA_VISIBLE_DEVICES") != uuid
        or gpu_facts["device_uuid"] != uuid
        or not env.get("YOAO_PLUGIN_GPU_KEYRING_FILE")
        or env.get("YOAO_PLUGIN_OCI_ARTIFACT")
        or env.get("YOAO_PLUGIN_IMAGE_ID")
        or env.get("YOAO_PLUGIN_QUALIFICATION_FILE")
        or env.get("YOAO_PLUGIN_QUALIFICATION_SHA256")
    ):
        raise RuntimeError("Invalid uv CUDA qualification binding")
    lock_sha = hashlib.sha256(Path("requirements.lock").read_bytes()).hexdigest()
    report = {
        "boot_id": str(uuid4()),
        "pid": os.getpid(),
        "installation_id": env["YOAO_PLUGIN_INSTALLATION_ID"],
        "registry_id": env["YOAO_PLUGIN_REGISTRY_ID"],
        "resource_id": env["YOAO_PLUGIN_GPU_RESOURCE_ID"],
        "gpu_uuid": uuid,
        "driver_version": gpu_facts["driver_version"],
        "lockfile_sha256": lock_sha,
        "asset_manifest_sha256": env["YOAO_PLUGIN_ASSET_MANIFEST_SHA256"],
    }
    probe = CudaMemoryProbe(uuid, library_name)

    def allocate(_: str) -> BuildArtifact:
        allocation = probe.probe_working_set()
        return BuildArtifact(allocation, attachments=(allocation,))

    pool = ManagedLruPool(
        1,
        allocate,
        str,
        probe.used_bytes,
        device_of=lambda _: "cuda:0",
        cleanup_attachments=lambda items: items[0].close(),
    )
    cycles = []
    try:
        for _ in range(2):
            before = probe.used_bytes()
            async with pool.borrow("uv-cuda"):
                loaded = probe.used_bytes()
                try:
                    await pool.unload_all(reason="manual")
                except ManagedPoolBusyError:
                    pass
                else:
                    raise RuntimeError("CUDA pool allowed unloading an active borrower")
            count = await pool.unload_all(reason="manual")
            if count != 1 or (await pool.snapshot())["gpu_resident"] is not False:
                raise RuntimeError("CUDA probe pool was not fully unloaded")
            cycles.append(_cycle(before, loaded, probe.used_bytes()))
        _check_spread(cycles)
    finally:
        await pool.shutdown()
    report["cycles"] = cycles
    return UvGpuQualification(probe, report)

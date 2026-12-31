"""Small, framework-independent model author contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Protocol, TypeAlias

from PIL.Image import Image


@dataclass(frozen=True, slots=True)
class CpuStandaloneMode:
    """Explicit CPU standalone deployment mode (bearer-only terminal drain when bound)."""

    device: Literal["cpu"] = "cpu"
    expected_registry_id: str | None = None


@dataclass(frozen=True, slots=True)
class GpuManagedMode:
    """Explicit CUDA managed deployment mode with signed GPU admission keyring."""

    device: str
    physical_gpu_uuid: str
    expected_registry_id: str
    expected_gpu_resource_id: str
    evictable_verified: bool = False
    allow_legacy_workloads: bool = False


@dataclass(frozen=True, slots=True)
class GpuLocalDevMode:
    """Explicit CUDA local development mode admitting legacy workloads without a keyring."""

    device: str
    physical_gpu_uuid: str
    expected_registry_id: str | None = None
    expected_gpu_resource_id: str | None = None


DeploymentMode: TypeAlias = CpuStandaloneMode | GpuManagedMode | GpuLocalDevMode


@dataclass(frozen=True, slots=True)
class Detection:
    """A box in pixels relative to the image passed to ``predict``."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_index: int
    score: float


class DetectionModel(Protocol):
    classes: Sequence[str]

    def predict(
        self, image: Image, parameters: Mapping[str, Any]
    ) -> Sequence[Detection]: ...
    def close(self) -> None: ...


class DetectionProvider(Protocol):
    def load(
        self, model_id: str, device: str, config: Mapping[str, Any]
    ) -> DetectionModel: ...


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    device: str
    catalog: Mapping[str, Mapping[str, Any]]
    default_model: str
    versions: Mapping[str, str] = field(default_factory=dict)
    series: str = "detection"
    physical_gpu_uuid: str | None = None
    plugin_identity: Mapping[str, str] = field(default_factory=dict)
    runtime_info: Mapping[str, Any] | Callable[[], Mapping[str, Any]] = field(
        default_factory=dict
    )
    managed_store: Any | None = None
    runtime_receipt: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    install_request_model: type | None = None
    managed_model_compatibility: Sequence[Mapping[str, str]] = ()
    verify_keyring: Mapping[str, Any] = field(default_factory=dict)
    expected_registry_id: str | None = None
    expected_gpu_resource_id: str | None = None
    allowed_image_hosts: Sequence[str] = ()
    evictable_verified: bool = False
    allow_legacy_workloads: bool = False
    pool_capacity: int = 1
    display_name: str = "Detection"

    def __post_init__(self) -> None:
        if self.device != "cpu" and not (
            self.device.startswith("cuda:") and self.device[5:].isdigit()
        ):
            raise ValueError("device must be cpu or cuda:<ordinal>")
        if self.device == "cpu" and self.physical_gpu_uuid is not None:
            raise ValueError("CPU device cannot have a physical GPU UUID")
        if self.device.startswith("cuda:") and (
            not self.physical_gpu_uuid or not self.physical_gpu_uuid.startswith("GPU-")
        ):
            raise ValueError("CUDA device requires an observed physical GPU UUID")
        if not self.catalog or self.default_model not in self.catalog:
            raise ValueError("default model must be present in a nonempty catalog")
        if any(
            not isinstance(k, str) or not k or not isinstance(v, Mapping)
            for k, v in self.catalog.items()
        ):
            raise ValueError(
                "catalog entries must map nonempty names to configurations"
            )
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("display_name must be nonempty")
        if not isinstance(self.series, str) or not self.series:
            raise ValueError("series must be nonempty")
        for entry in self.managed_model_compatibility:
            if set(entry) != {"framework", "format", "runtime_device"} or any(
                not isinstance(v, str) or not v for v in entry.values()
            ):
                raise ValueError(
                    "managed compatibility requires framework, format and runtime_device"
                )
            if entry["runtime_device"] != (
                "cuda" if self.device.startswith("cuda:") else "cpu"
            ):
                raise ValueError(
                    "managed compatibility device differs from configured device"
                )
        if self.managed_model_compatibility and self.managed_store is None:
            raise ValueError("managed compatibility requires managed model support")
        if self.pool_capacity < 1:
            raise ValueError("pool capacity must be positive")
        managed = (
            self.managed_store is not None,
            self.runtime_receipt is not None,
            self.install_request_model is not None,
        )
        if any(managed) and not all(managed):
            raise ValueError(
                "managed store, runtime receipt callback and install request model must be configured together"
            )
        if self.verify_keyring and not (
            self.expected_registry_id and self.expected_gpu_resource_id
        ):
            raise ValueError(
                "managed GPU admission requires fixed registry and resource identities"
            )
        if self.evictable_verified and not self.verify_keyring:
            raise ValueError("verified lifecycle requires an admission keyring")
        self._resolve_deployment_mode()

    def _resolve_deployment_mode(self) -> DeploymentMode:
        if self.device == "cpu":
            if self.expected_gpu_resource_id is not None:
                raise ValueError(
                    "CPU deployment cannot bind an expected GPU resource identity"
                )
            if self.verify_keyring:
                raise ValueError(
                    "CPU deployment cannot configure a managed GPU admission keyring"
                )
            return CpuStandaloneMode(
                device="cpu",
                expected_registry_id=self.expected_registry_id,
            )

        assert self.physical_gpu_uuid is not None
        if self.expected_gpu_resource_id and not self.expected_registry_id:
            raise ValueError(
                "GPU resource binding requires expected_registry_id"
            )
        if self.verify_keyring:
            assert self.expected_registry_id is not None
            assert self.expected_gpu_resource_id is not None
            return GpuManagedMode(
                device=self.device,
                physical_gpu_uuid=self.physical_gpu_uuid,
                expected_registry_id=self.expected_registry_id,
                expected_gpu_resource_id=self.expected_gpu_resource_id,
                evictable_verified=self.evictable_verified,
                allow_legacy_workloads=self.allow_legacy_workloads,
            )
        if self.allow_legacy_workloads:
            return GpuLocalDevMode(
                device=self.device,
                physical_gpu_uuid=self.physical_gpu_uuid,
                expected_registry_id=self.expected_registry_id,
                expected_gpu_resource_id=self.expected_gpu_resource_id,
            )
        raise ValueError(
            "CUDA deployment without verify_keyring must enable allow_legacy_workloads=True "
            "or provide managed GPU admission credentials"
        )

    @property
    def deployment_mode(self) -> DeploymentMode:
        """Discriminated deployment mode derived from the validated configuration."""
        return self._resolve_deployment_mode()

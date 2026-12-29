from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path, PurePosixPath
from typing import Any, Literal, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from yoao_plugin_sdk._validators import (
    _validate_printable_text,
    validate_homepage,
)
from yoao_plugin_sdk.format_adapter import (
    FORMAT_ADAPTER_PROTOCOL_STDIO_V1,
    FormatAdapterExportSpec,
    FormatAdapterImportSpec,
    _validate_format_id,
    _validate_group_id,
)
from yoao_plugin_sdk.ui_view import PluginUiManifestV1

EXTENSION_MANIFEST_SCHEMA = "yoao-extension-manifest/v1"
EXTENSION_POINTS = (
    "inference",
    "format_adapter",
    "trainer",
    "theme",
)

INFERENCE_PROTOCOL_VERSION = "yoao-inference/v2"
INFERENCE_WIRE_PROTOCOL_VERSION = "2.0"
INFERENCE_EXECUTION_MODES = ("container", "direct", "uv_venv")
TARGET_OS_VALUES = ("linux", "darwin", "windows")
TARGET_ARCH_VALUES = ("amd64", "arm64")
TARGET_DEVICE_VALUES = ("cpu", "cuda", "mps", "rocm")
TARGET_EXECUTION_MODES = ("container", "uv_venv")
_NON_REDISTRIBUTABLE_LICENSES = frozenset({"unverified", "restricted", "proprietary"})
INFERENCE_TASK_VALUES = (
    "detect",
    "segment",
    "classify",
    "pose",
    "obb",
    "ocr",
    "doc_layout",
    "tracker",
    "interactive_seg",
)
InferenceCapability = Literal[
    "inference",
    "detection",
    "segmentation",
    "interactive",
    "video_tracking",
    "ocr",
    "classification",
    "obb",
    "pose",
    "doc_layout",
    "managed_models",
    "managed_evaluation",
]
INFERENCE_CAPABILITIES = get_args(InferenceCapability)

PLUGIN_ID_PATTERN = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
OCI_DIGEST_PATTERN = re.compile(
    r"^[a-z0-9]+(?:[._-][a-z0-9]+)*(?::[0-9]+)?"
    r"(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*"
    r"(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?@sha256:[0-9a-f]{64}$"
)
SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")
ENTRYPOINT_HEAD_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$")
_SHELL_EXECUTABLES = frozenset({"sh", "bash", "dash", "ash", "zsh", "ksh", "fish"})
_LEGACY_FLAT_INFERENCE_KEYS = frozenset(
    {
        "models",
        "pools",
        "compute",
        "sdk_compatibility",
        "asset_manifest_sha256",
        "allowed_asset_sources",
        "managed_model_compatibility",
        "execution_mode",
    }
)
_MAX_MANIFEST_BYTES = 65536
ALLOWED_ICON_EXTENSIONS = (".png", ".webp", ".svg")
_ALLOWED_ICON_EXTENSION_SET = frozenset(ALLOWED_ICON_EXTENSIONS)
MAX_ICON_BYTES = 65536

_PROTOCOLS_BY_POINT: dict[str, tuple[str, ...]] = {
    "inference": (INFERENCE_PROTOCOL_VERSION,),
    "format_adapter": (FORMAT_ADAPTER_PROTOCOL_STDIO_V1,),
    "trainer": ("yoao-trainer/v1",),
    "theme": ("yoao-theme/v1",),
}

_CAPABILITIES_BY_POINT: dict[str, frozenset[str]] = {
    "inference": frozenset(INFERENCE_CAPABILITIES),
    "format_adapter": frozenset({"import", "export"}),
    "trainer": frozenset({"train", "evaluate", "preview", "export_weights"}),
    "theme": frozenset({"light", "dark", "theme.light", "theme.dark", "wcag-aa"}),
}


def validate_safe_relative_path(value: str, *, label: str = "path", max_length: int = 255) -> str:
    cleaned = _validate_printable_text(value, max_length=max_length, label=label)
    if (
        cleaned != value
        or "\\" in cleaned
        or cleaned.startswith("/")
        or cleaned.startswith("~")
        or PurePosixPath(cleaned).is_absolute()
        or any(part in {"", ".", ".."} for part in cleaned.split("/"))
    ):
        raise ValueError(f"{label} must be a canonical relative POSIX path without traversal")
    return cleaned


def validate_safe_icon_path(
    value: str, *, label: str = "icon", max_length: int = 128
) -> str:
    cleaned = _validate_printable_text(value, max_length=max_length, label=label)
    if (
        cleaned != value
        or "\\" in cleaned
        or ":" in cleaned
        or "?" in cleaned
        or "#" in cleaned
        or cleaned.startswith("/")
        or cleaned.startswith("~")
        or cleaned.endswith("/")
        or PurePosixPath(cleaned).is_absolute()
    ):
        raise ValueError(
            f"{label} must be a canonical relative POSIX path without scheme, query, fragment, or traversal"
        )
    parts = cleaned.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(
            f"{label} must be a canonical relative POSIX path without traversal"
        )
    filename = parts[-1]
    dot_index = filename.rfind(".")
    if dot_index <= 0:
        raise ValueError(
            f"{label} must have a non-empty filename stem and .png, .webp, or .svg extension"
        )
    stem = filename[:dot_index]
    suffix = filename[dot_index:].lower()
    if not stem.strip() or suffix not in _ALLOWED_ICON_EXTENSION_SET:
        raise ValueError(
            f"{label} must have a non-empty filename stem and .png, .webp, or .svg extension"
        )
    return cleaned


def validate_package_icon_file(
    package_dir: str | Path,
    icon_path: str,
    *,
    max_bytes: int = MAX_ICON_BYTES,
) -> Path:
    rel = validate_safe_icon_path(icon_path, label="icon")
    root_resolved = Path(package_dir).resolve()
    if not root_resolved.is_dir():
        raise ValueError(f"package directory is not a directory: {package_dir}")

    current = root_resolved
    parts = rel.split("/")
    final_stat: os.stat_result | None = None
    for idx, part in enumerate(parts):
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError as exc:
            raise ValueError(f"icon file not found: {rel!r}") from exc
        except OSError as exc:
            raise ValueError(f"cannot inspect icon path {rel!r}: {exc}") from exc
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"icon path must not traverse or reference a symlink: {rel!r}")
        if idx < len(parts) - 1:
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError(f"icon path parent component is not a directory: {rel!r}")
        else:
            final_stat = st

    assert final_stat is not None
    if not stat.S_ISREG(final_stat.st_mode):
        raise ValueError(f"icon path must reference a regular file: {rel!r}")

    resolved_target = current.resolve(strict=True)
    if resolved_target == root_resolved or not resolved_target.is_relative_to(root_resolved):
        raise ValueError(f"icon path escapes package directory: {rel!r}")

    if final_stat.st_size < 1 or final_stat.st_size > max_bytes:
        raise ValueError(
            f"icon file {rel!r} size must be 1..{max_bytes} bytes, got {final_stat.st_size}"
        )
    return resolved_target


def validate_entrypoint(entrypoint: list[str]) -> list[str]:
    if not entrypoint or len(entrypoint) > 64:
        raise ValueError("entrypoint must contain 1..64 arguments")
    if any(
        not arg or not arg.strip() or any(c in arg for c in "\x00\r\n")
        for arg in entrypoint
    ):
        raise ValueError("entrypoint arguments must be non-empty single-line strings")
    head = entrypoint[0]
    if not ENTRYPOINT_HEAD_PATTERN.fullmatch(head) or head.lower() in _SHELL_EXECUTABLES:
        raise ValueError("entrypoint must not invoke a shell")
    if head.lower().startswith("python") and any(
        arg == "-c" or (arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:])
        for arg in entrypoint[1:]
    ):
        raise ValueError("entrypoint must not invoke python -c")
    return entrypoint


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON numbers must be finite")
    return number


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def _loads_strict_json(raw: str) -> Any:
    encoded = raw.encode("utf-8")
    if len(encoded) > _MAX_MANIFEST_BYTES:
        raise ValueError(f"manifest exceeds {_MAX_MANIFEST_BYTES} bytes")
    if not raw.strip():
        raise ValueError("manifest must be a nonempty JSON string")
    return json.loads(
        raw,
        object_pairs_hook=_no_duplicate_keys,
        parse_float=_finite_json_float,
        parse_constant=_reject_json_constant,
    )


class ExtensionResourceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_mb: StrictInt = Field(ge=16, le=65536)


class InferenceComputeV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    device: Literal["cpu", "cuda", "mps"]
    gpu_memory_mb: StrictInt = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_compute(self) -> InferenceComputeV1:
        if self.device == "cpu" and self.gpu_memory_mb != 0:
            raise ValueError("CPU compute must have gpu_memory_mb == 0")
        if self.device == "mps" and self.gpu_memory_mb != 0:
            raise ValueError(
                "MPS compute uses unified memory and must have gpu_memory_mb == 0"
            )
        return self


class InferenceModelCapabilityV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: StrictStr = Field(min_length=1, max_length=128)
    task: Literal[
        "detect",
        "segment",
        "classify",
        "pose",
        "obb",
        "ocr",
        "doc_layout",
        "tracker",
        "interactive_seg",
    ]
    is_interactive: StrictBool
    supported_prompts: list[StrictStr] = Field(min_length=1)
    supported_inputs: list[StrictStr] = Field(min_length=1)
    supported_geometric_outputs: list[StrictStr]

    @model_validator(mode="after")
    def _validate_model_capabilities(self) -> InferenceModelCapabilityV1:
        if self.id.strip() != self.id:
            raise ValueError("model id must be canonical")
        for values in (
            self.supported_prompts,
            self.supported_inputs,
            self.supported_geometric_outputs,
        ):
            if any(not value or value.strip() != value for value in values):
                raise ValueError("capabilities must be nonempty canonical strings")
            if len(values) != len(set(values)):
                raise ValueError("capabilities must be unique")
        return self


class InferencePoolTopologyV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cap: StrictInt = Field(gt=0)


class InferenceManagedModelCompatibilityV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    framework: StrictStr = Field(min_length=1, max_length=64)
    format: StrictStr | None = Field(min_length=1, max_length=64)
    runtime_device: Literal["cpu", "cuda", "mps"]

    @model_validator(mode="after")
    def _validate_canonical(self) -> InferenceManagedModelCompatibilityV1:
        if self.framework.strip() != self.framework:
            raise ValueError("framework must be canonical")
        if self.format is not None and self.format.strip() != self.format:
            raise ValueError("format must be canonical")
        return self


class CatalogWeightAssetV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: StrictStr = Field(min_length=1, max_length=255)
    path: StrictStr = Field(min_length=1, max_length=255)
    size_bytes: StrictInt | None = Field(default=None, ge=0)
    sha256: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    license: StrictStr = Field(default="Apache-2.0", min_length=1, max_length=255)
    redistributable: StrictBool = True
    auth_scope: StrictStr | None = Field(default=None, min_length=1, max_length=128)
    license_terms: StrictStr | None = Field(default=None, min_length=1, max_length=512)
    source_url: StrictStr | None = Field(default=None, min_length=1, max_length=512)
    acquisition_instructions: StrictStr | None = Field(default=None, min_length=1, max_length=1024)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=255, label="weight.id")

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return validate_safe_relative_path(value, label="weight.path")

    @field_validator("license")
    @classmethod
    def _validate_license(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=255, label="weight.license")

    @field_validator("auth_scope")
    @classmethod
    def _validate_auth_scope(cls, value: str | None) -> str | None:
        return None if value is None else _validate_printable_text(value, max_length=128, label="weight.auth_scope")

    @field_validator("license_terms")
    @classmethod
    def _validate_license_terms(cls, value: str | None) -> str | None:
        return None if value is None else _validate_printable_text(value, max_length=512, label="weight.license_terms")

    @field_validator("source_url")
    @classmethod
    def _validate_source_url(cls, value: str | None) -> str | None:
        return None if value is None else _validate_printable_text(value, max_length=512, label="weight.source_url")

    @field_validator("acquisition_instructions")
    @classmethod
    def _validate_acquisition_instructions(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=1024, label="weight.acquisition_instructions")
        )

    @model_validator(mode="after")
    def _validate_license_redistribution(self) -> CatalogWeightAssetV1:
        if self.license.lower() in _NON_REDISTRIBUTABLE_LICENSES and self.redistributable:
            raise ValueError(
                f"weight {self.id!r} with license {self.license!r} must set redistributable=False"
            )
        return self


class CatalogTargetArtifactV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    os: Literal["linux", "darwin", "windows"] = "linux"
    arch: Literal["amd64", "arm64"]
    device: Literal["cpu", "cuda", "mps", "rocm"] = "cpu"
    execution_mode: Literal["container", "uv_venv"] = "container"
    python_version: StrictStr | None = Field(default=None, min_length=1, max_length=64)
    artifact: StrictStr | None = Field(default=None, min_length=1, max_length=512)
    lockfile: StrictStr | None = Field(default=None, min_length=1, max_length=255)
    lockfile_sha256: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    entrypoint: list[StrictStr] | None = None
    weights: list[CatalogWeightAssetV1] = Field(default_factory=list)

    @field_validator("python_version")
    @classmethod
    def _validate_python_version(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=64, label="target.python_version")
        )

    @field_validator("artifact")
    @classmethod
    def _validate_artifact_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _validate_printable_text(value, max_length=512, label="target.artifact")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("target.artifact must not contain whitespace")
        return cleaned

    @field_validator("lockfile")
    @classmethod
    def _validate_lockfile(cls, value: str | None) -> str | None:
        return None if value is None else validate_safe_relative_path(value, label="target.lockfile")

    @field_validator("entrypoint")
    @classmethod
    def _validate_target_entrypoint(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else validate_entrypoint(value)

    @model_validator(mode="after")
    def _validate_target_consistency(self) -> CatalogTargetArtifactV1:
        if self.lockfile_sha256 is not None and self.lockfile is None:
            raise ValueError("target.lockfile_sha256 requires target.lockfile")
        if len({w.path for w in self.weights}) != len(self.weights):
            raise ValueError("target.weights paths must be unique")
        return self


class CatalogArtifactsManifestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    python_version: StrictStr | None = Field(default=None, min_length=1, max_length=64)
    lockfile: StrictStr | None = Field(default=None, min_length=1, max_length=255)
    lockfile_sha256: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    artifact: StrictStr | None = Field(default=None, min_length=1, max_length=512)
    entrypoint: list[StrictStr] | None = None
    models: list[StrictStr] = Field(default_factory=list, max_length=128)
    weights: list[CatalogWeightAssetV1] = Field(default_factory=list)
    target_artifacts: list[CatalogTargetArtifactV1] = Field(min_length=1, max_length=64)

    @field_validator("python_version")
    @classmethod
    def _validate_python_version(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=64, label="python_version")
        )

    @field_validator("artifact")
    @classmethod
    def _validate_artifact_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = _validate_printable_text(value, max_length=512, label="artifact")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("artifact must not contain whitespace")
        return cleaned

    @field_validator("lockfile")
    @classmethod
    def _validate_lockfile(cls, value: str | None) -> str | None:
        return None if value is None else validate_safe_relative_path(value, label="lockfile")

    @field_validator("entrypoint")
    @classmethod
    def _validate_entrypoint(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else validate_entrypoint(value)

    @field_validator("models")
    @classmethod
    def _validate_models(cls, value: list[str]) -> list[str]:
        if any(not item or item.strip() != item for item in value):
            raise ValueError("models must contain nonempty canonical strings")
        if len(value) != len(set(value)):
            raise ValueError("models must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _validate_matrix(self) -> CatalogArtifactsManifestV1:
        if self.lockfile_sha256 is not None and self.lockfile is None:
            raise ValueError("lockfile_sha256 requires lockfile")
        if len({w.path for w in self.weights}) != len(self.weights):
            raise ValueError("weights paths must be unique")
        seen_targets: set[tuple[str, str, str, str, str | None]] = set()
        for target in self.target_artifacts:
            key = (
                target.os,
                target.arch,
                target.device,
                target.execution_mode,
                target.python_version or self.python_version,
            )
            if key in seen_targets:
                raise ValueError(f"duplicate target_artifacts entry: {key}")
            seen_targets.add(key)
            eff_entry = target.entrypoint or self.entrypoint
            eff_lock = target.lockfile or self.lockfile
            eff_lock_sha = target.lockfile_sha256 or self.lockfile_sha256
            eff_artifact = target.artifact or self.artifact
            if target.execution_mode == "uv_venv":
                if not eff_entry:
                    raise ValueError("uv_venv target requires entrypoint")
                if not eff_lock or not eff_lock_sha:
                    raise ValueError("uv_venv target requires lockfile and lockfile_sha256")
            elif target.execution_mode == "container":
                if not eff_artifact:
                    raise ValueError("container target requires artifact")
        return self


class InferenceRuntimeTargetV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_mode: Literal["container", "uv_venv"]
    os: Literal["linux", "darwin", "windows"] = "linux"
    arch: Literal["amd64", "arm64"]
    device: Literal["cpu", "cuda", "mps"]
    entrypoint: list[StrictStr]
    resource: ExtensionResourceV1 | None = None
    gpu_memory_mb: StrictInt = Field(default=0, ge=0)
    extras: list[StrictStr] = Field(default_factory=list, max_length=16)
    system_dependencies: list[StrictStr] = Field(default_factory=list, max_length=64)
    capabilities: list[InferenceCapability] | None = None
    models: list[InferenceModelCapabilityV1] | None = None
    managed_model_compatibility: list[InferenceManagedModelCompatibilityV1] | None = None
    asset_manifest_sha256: StrictStr | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    weight_plan: _WeightPlanV1 | None = None

    @field_validator("entrypoint")
    @classmethod
    def _validate_target_entrypoint(cls, value: list[str]) -> list[str]:
        return validate_entrypoint(value)

    @field_validator("extras")
    @classmethod
    def _validate_extras(cls, value: list[str]) -> list[str]:
        if any(not item or item.strip() != item for item in value):
            raise ValueError("runtime target extras must be nonempty canonical strings")
        if len(value) != len(set(value)):
            raise ValueError("runtime target extras must not contain duplicates")
        return value

    @field_validator("system_dependencies")
    @classmethod
    def _validate_system_dependencies(cls, value: list[str]) -> list[str]:
        if any(not item or item.strip() != item for item in value):
            raise ValueError("runtime target system_dependencies must be nonempty canonical strings")
        if len(value) != len(set(value)):
            raise ValueError("runtime target system_dependencies must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _validate_target(self) -> InferenceRuntimeTargetV1:
        if self.device in {"cpu", "mps"} and self.gpu_memory_mb != 0:
            raise ValueError(f"{self.device.upper()} runtime target must have gpu_memory_mb == 0")
        if self.device == "cuda" and self.gpu_memory_mb <= 0:
            raise ValueError("CUDA runtime target requires gpu_memory_mb > 0")
        if self.execution_mode == "container":
            if self.device == "mps":
                raise ValueError("container runtime target does not support Apple Silicon MPS")
            if self.extras:
                raise ValueError("container runtime target must not declare uv extras")
            if self.weight_plan is not None:
                raise ValueError("weight_plan is only supported for uv_venv runtime targets")
        if self.capabilities is not None:
            if not (1 <= len(self.capabilities) <= 16):
                raise ValueError("runtime target capabilities must contain 1..16 items")
            if len(set(self.capabilities)) != len(self.capabilities):
                raise ValueError("runtime target capabilities must not contain duplicates")
            if "inference" not in self.capabilities:
                raise ValueError("runtime target capabilities must include 'inference'")
            if "managed_evaluation" in self.capabilities and "managed_models" not in self.capabilities:
                raise ValueError("managed_evaluation requires managed_models capability")
        if self.models is not None:
            if not (1 <= len(self.models) <= 128):
                raise ValueError("runtime target models must contain 1..128 entries")
            if len({m.id for m in self.models}) != len(self.models):
                raise ValueError("runtime target model ids must be unique")
        if self.managed_model_compatibility is not None:
            if any(item.runtime_device != self.device for item in self.managed_model_compatibility):
                raise ValueError("runtime target managed_model_compatibility runtime_device must match device")
        return self


class InferenceExtensionV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_mode: Literal["container", "direct", "uv_venv"]
    models: list[InferenceModelCapabilityV1] = Field(min_length=1, max_length=128)
    pools: dict[str, InferencePoolTopologyV1] = Field(min_length=1, max_length=128)
    compute: InferenceComputeV1
    sdk_compatibility: StrictStr | None = Field(default=None, min_length=1, max_length=255)
    asset_manifest_sha256: StrictStr | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    allowed_asset_sources: list[StrictStr] = Field(default_factory=list)
    managed_model_compatibility: list[InferenceManagedModelCompatibilityV1] = Field(
        default_factory=list
    )
    python_version: StrictStr | None = Field(default=None, min_length=1, max_length=64)
    lockfile: StrictStr | None = Field(default=None, min_length=1, max_length=255)
    lockfile_sha256: StrictStr | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    target_artifacts: list[CatalogTargetArtifactV1] = Field(default_factory=list)
    runtime_targets: list[InferenceRuntimeTargetV1] = Field(default_factory=list, max_length=64)
    weights: list[CatalogWeightAssetV1] = Field(default_factory=list)

    @field_validator("lockfile")
    @classmethod
    def _validate_lockfile(cls, value: str | None) -> str | None:
        return None if value is None else validate_safe_relative_path(value, label="extension.lockfile")

    @model_validator(mode="after")
    def _validate_inference_extension(self) -> InferenceExtensionV1:
        if len({model.id for model in self.models}) != len(self.models):
            raise ValueError("model ids must be unique")
        if any(
            not pool or len(pool) > 128 or pool.strip() != pool for pool in self.pools
        ):
            raise ValueError("pool ids must be nonempty and canonical")
        if self.sdk_compatibility is not None and not self.sdk_compatibility.strip():
            raise ValueError("sdk_compatibility must not be blank")
        if any(not item or not item.strip() for item in self.allowed_asset_sources):
            raise ValueError("allowed_asset_sources must not contain blank entries")
        if any(
            item.runtime_device != self.compute.device
            for item in self.managed_model_compatibility
        ):
            raise ValueError("managed_model_compatibility runtime_device must match compute.device")
        seen_runtime_targets: set[tuple[str, str, str, str]] = set()
        for rt in self.runtime_targets:
            rt_key = (rt.execution_mode, rt.os, rt.arch, rt.device)
            if rt_key in seen_runtime_targets:
                raise ValueError(f"duplicate runtime_targets entry: {rt_key}")
            seen_runtime_targets.add(rt_key)
        return self


class FormatAdapterExtensionStdioV1(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    format_id: StrictStr
    adapter_version: StrictStr = Field(min_length=1, max_length=64)
    manifest_version: StrictStr = Field(default="1", min_length=1, max_length=32)
    group: StrictStr | None = None
    group_label: StrictStr | None = None
    group_description: StrictStr | None = None
    media_types: list[Literal["image", "video", "lidar"]] = Field(min_length=1, max_length=3)
    import_spec: FormatAdapterImportSpec | None = Field(default=None, alias="import")
    export_spec: FormatAdapterExportSpec | None = Field(default=None, alias="export")

    @field_validator("format_id")
    @classmethod
    def _validate_format_id_field(cls, value: str) -> str:
        return _validate_format_id(value)

    @field_validator("adapter_version")
    @classmethod
    def _validate_adapter_version(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=64, label="adapter_version")

    @field_validator("manifest_version")
    @classmethod
    def _validate_manifest_version(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=32, label="manifest_version")

    @field_validator("group")
    @classmethod
    def _validate_group(cls, value: str | None) -> str | None:
        return None if value is None else _validate_group_id(value)

    @field_validator("group_label")
    @classmethod
    def _validate_group_label(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=64, label="group_label")
        )

    @field_validator("group_description")
    @classmethod
    def _validate_group_description(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=280, label="group_description")
        )

    @field_validator("media_types")
    @classmethod
    def _validate_media_types(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("media_types must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _validate_group_fields(self) -> FormatAdapterExtensionStdioV1:
        if self.group is None and (
            self.group_label is not None or self.group_description is not None
        ):
            raise ValueError("group_label and group_description require group")
        return self


class _WeightPlanAssetV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0, strict=True)
    path: StrictStr = Field(min_length=1, max_length=1024)

    @model_validator(mode="after")
    def _canonical_path(self) -> _WeightPlanAssetV1:
        path = PurePosixPath(self.path)
        if (
            "\\" in self.path
            or "\x00" in self.path
            or path.is_absolute()
            or any(part in {"", ".", ".."} for part in self.path.split("/"))
            or str(path) != self.path
        ):
            raise ValueError("asset path must be canonical and data-directory relative")
        return self


class _WeightPlanEntryV1(_WeightPlanAssetV1):
    id: StrictStr = Field(min_length=1, max_length=256)
    license: StrictStr = Field(min_length=1, max_length=128)
    auth_scope: StrictStr = Field(min_length=1, max_length=128)
    redistributable: StrictBool
    license_terms: StrictStr | None = Field(default=None, max_length=2048)
    source_url: StrictStr = Field(min_length=1, max_length=2048)
    acquisition_instructions: StrictStr | None = Field(default=None, max_length=2048)

    def as_asset(self) -> _WeightPlanAssetV1:
        return _WeightPlanAssetV1(
            path=self.path, size_bytes=self.size_bytes, sha256=self.sha256
        )


class _WeightPlanSelectionV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: StrictStr = Field(min_length=1, max_length=128)
    variants: dict[StrictStr, StrictStr]
    asset_free: StrictBool
    assets: list[_WeightPlanAssetV1]

    @model_validator(mode="after")
    def _validate_selection(self) -> _WeightPlanSelectionV1:
        strings = [self.model_id, *self.variants.keys(), *self.variants.values()]
        if any(not item or item.strip() != item for item in strings):
            raise ValueError("model and variant strings must be canonical")
        if self.asset_free != (not self.assets):
            raise ValueError(
                "asset-free selection must contain no assets and vice versa"
            )
        if len({item.path for item in self.assets}) != len(self.assets):
            raise ValueError("duplicate asset path")
        return self


class _WeightPlanV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    weights: list[_WeightPlanEntryV1] = Field(min_length=1, max_length=512)
    selections: list[_WeightPlanSelectionV1] = Field(min_length=1, max_length=1024)

    @model_validator(mode="after")
    def _validate_inventory(self) -> _WeightPlanV1:
        inventory = {w.path: w.as_asset() for w in self.weights}
        if len(inventory) != len(self.weights) or len(
            {w.id for w in self.weights}
        ) != len(self.weights):
            raise ValueError("duplicate weight path or id")
        for weight in self.weights:
            if not weight.path.startswith("models/"):
                raise ValueError("weights must reside under models/")
        keys = [
            (item.model_id, tuple(sorted(item.variants.items())))
            for item in self.selections
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate model selection")
        referenced: set[str] = set()
        for selection in self.selections:
            if selection.asset_free:
                raise ValueError("weight plan selections must reference weights")
            for asset in selection.assets:
                if inventory.get(asset.path) != asset:
                    raise ValueError("selection does not match pinned weight")
                referenced.add(asset.path)
        if referenced != inventory.keys():
            raise ValueError("unreferenced weight")
        return self

    def asset_manifest_sha256(self) -> str:
        canonical = json.dumps(
            self.model_dump(mode="json", exclude_none=True),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(canonical).hexdigest()


class ExtensionManifestV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_legacy_flat_manifest(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if _LEGACY_FLAT_INFERENCE_KEYS & set(data):
                raise ValueError(
                    "legacy flat inference manifest is unsupported; use layered yoao-extension-manifest/v1 (manifest.json)"
                )
            if data.get("manifest_schema") != EXTENSION_MANIFEST_SCHEMA:
                raise ValueError(
                    f"manifest_schema must be {EXTENSION_MANIFEST_SCHEMA!r}"
                )
        return data

    manifest_schema: Literal["yoao-extension-manifest/v1"]
    extension_point: Literal[
        "inference", "format_adapter", "trainer", "theme"
    ]
    plugin_id: StrictStr = Field(min_length=1, max_length=128)
    version: StrictStr = Field(min_length=1, max_length=128)
    display_name: StrictStr | None = None
    description: StrictStr | None = None
    homepage: StrictStr | None = None
    publisher: StrictStr = Field(min_length=1, max_length=255)
    license: StrictStr = Field(min_length=1, max_length=255)
    protocol_version: StrictStr = Field(min_length=1, max_length=64)
    entrypoint: list[StrictStr] | None = None
    capabilities: list[StrictStr] = Field(min_length=1, max_length=16)
    resource: ExtensionResourceV1 | None = None
    extension: dict[str, Any] = Field(default_factory=dict)
    ui: PluginUiManifestV1 | None = None
    artifact: StrictStr | None = None
    icon: StrictStr | None = None

    @field_validator("plugin_id")
    @classmethod
    def _validate_plugin_id(cls, value: str) -> str:
        if not PLUGIN_ID_PATTERN.fullmatch(value):
            raise ValueError("plugin_id must match ^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
        return value

    @field_validator("version")
    @classmethod
    def _validate_version(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=128, label="version")

    @field_validator("publisher")
    @classmethod
    def _validate_publisher(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=255, label="publisher")

    @field_validator("license")
    @classmethod
    def _validate_license(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=255, label="license")

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str | None) -> str | None:
        return None if value is None else _validate_printable_text(value, max_length=64, label="display_name")

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        return None if value is None else _validate_printable_text(value, max_length=280, label="description")

    @field_validator("homepage")
    @classmethod
    def _validate_homepage(cls, value: str | None) -> str | None:
        return validate_homepage(value)

    @field_validator("entrypoint")
    @classmethod
    def _validate_entrypoint(cls, value: list[str] | None) -> list[str] | None:
        return None if value is None else validate_entrypoint(value)

    @field_validator("artifact")
    @classmethod
    def _validate_artifact(cls, value: str | None) -> str | None:
        if value is not None and not OCI_DIGEST_PATTERN.fullmatch(value):
            raise ValueError("artifact must be a digest-pinned OCI reference (@sha256:...)")
        return value

    @field_validator("icon")
    @classmethod
    def _validate_icon(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else validate_safe_icon_path(value, label="icon", max_length=128)
        )

    @model_validator(mode="after")
    def _validate_extension_point_rules(self) -> ExtensionManifestV1:
        if "source_tier" in self.extension:
            raise ValueError("manifest must not self-declare source_tier")
        allowed_protocols = _PROTOCOLS_BY_POINT[self.extension_point]
        if self.protocol_version not in allowed_protocols:
            if len(allowed_protocols) == 1:
                raise ValueError(
                    f"extension_point {self.extension_point!r} requires protocol_version {allowed_protocols[0]!r}"
                )
            raise ValueError(
                f"extension_point {self.extension_point!r} requires protocol_version in {list(allowed_protocols)!r}"
            )
        allowed_caps = _CAPABILITIES_BY_POINT[self.extension_point]
        if len(set(self.capabilities)) != len(self.capabilities):
            raise ValueError("capabilities must not contain duplicates")
        invalid = set(self.capabilities) - allowed_caps
        if invalid:
            raise ValueError(f"unsupported capabilities for {self.extension_point}: {sorted(invalid)}")
        if self.ui is not None and self.extension_point != "inference":
            raise ValueError(
                f"ui declaration is only supported for extension_point='inference', not {self.extension_point!r}"
            )
        if self.extension_point == "inference":
            if "inference" not in self.capabilities:
                raise ValueError("inference manifest must include 'inference' capability")
            plan: _WeightPlanV1 | None = None
            if "weight_plan" in self.extension:
                extension = dict(self.extension)
                plan = _WeightPlanV1.model_validate(extension.pop("weight_plan"))
                parsed_ext = InferenceExtensionV1.model_validate(extension)
                has_uv_runtime_target = any(
                    rt.execution_mode == "uv_venv" for rt in parsed_ext.runtime_targets
                )
                if parsed_ext.execution_mode != "uv_venv" and not has_uv_runtime_target:
                    raise ValueError("weight plan requires a matching uv asset manifest digest")
                if "weights" in extension:
                    raise ValueError("weight_plan and weights cannot both be declared")
                if parsed_ext.execution_mode == "uv_venv":
                    if parsed_ext.asset_manifest_sha256 != plan.asset_manifest_sha256():
                        raise ValueError("weight plan requires a matching uv asset manifest digest")
                    if {selection.model_id for selection in plan.selections} != {
                        model.id for model in parsed_ext.models
                    }:
                        raise ValueError("weight plan does not cover the declared models")
                elif parsed_ext.asset_manifest_sha256 is not None and (
                    parsed_ext.asset_manifest_sha256 != plan.asset_manifest_sha256()
                ):
                    # When top-level execution_mode is container, container asset_manifest_sha256
                    # may differ from uv_venv weight_plan digest only if uv targets declare their own.
                    if not any(
                        rt.execution_mode == "uv_venv" and rt.asset_manifest_sha256 == plan.asset_manifest_sha256()
                        for rt in parsed_ext.runtime_targets
                    ):
                        raise ValueError("weight plan requires a matching uv asset manifest digest")
            else:
                parsed_ext = InferenceExtensionV1.model_validate(self.extension)
            for rt in parsed_ext.runtime_targets:
                eff_caps = rt.capabilities if rt.capabilities is not None else self.capabilities
                eff_models = rt.models if rt.models is not None else parsed_ext.models
                eff_compat = (
                    rt.managed_model_compatibility
                    if rt.managed_model_compatibility is not None
                    else (
                        parsed_ext.managed_model_compatibility
                        if rt.device == parsed_ext.compute.device
                        else []
                    )
                )
                if ("managed_models" in eff_caps) != bool(eff_compat):
                    raise ValueError(
                        "runtime target managed_models capability and managed_model_compatibility must agree"
                    )
                if rt.weight_plan is not None:
                    expected_digest = rt.weight_plan.asset_manifest_sha256()
                    if rt.asset_manifest_sha256 is not None and rt.asset_manifest_sha256 != expected_digest:
                        raise ValueError("runtime target weight_plan digest mismatch")
                    if {s.model_id for s in rt.weight_plan.selections} != {m.id for m in eff_models}:
                        raise ValueError("runtime target weight_plan does not cover its declared models")
                elif rt.execution_mode == "uv_venv" and plan is not None:
                    if rt.asset_manifest_sha256 is not None and rt.asset_manifest_sha256 != plan.asset_manifest_sha256():
                        raise ValueError("runtime target asset_manifest_sha256 does not match extension weight_plan")
                    if {s.model_id for s in plan.selections} != {m.id for m in eff_models}:
                        raise ValueError("weight plan does not cover the runtime target declared models")
            if ("managed_models" in self.capabilities) != bool(
                parsed_ext.managed_model_compatibility
            ):
                raise ValueError(
                    "managed_models capability and managed_model_compatibility declarations must agree"
                )
            if (
                "managed_evaluation" in self.capabilities
                and "managed_models" not in self.capabilities
            ):
                raise ValueError(
                    "managed_evaluation capability requires managed_models capability"
                )
            if parsed_ext.execution_mode == "container":
                if not self.entrypoint:
                    raise ValueError("container inference manifest requires entrypoint")
                if self.resource is None:
                    raise ValueError("container inference manifest requires resource.memory_mb")
                if parsed_ext.asset_manifest_sha256 is None:
                    raise ValueError(
                        "container inference manifest requires extension.asset_manifest_sha256"
                    )
                if (
                    parsed_ext.compute.device == "cuda"
                    and parsed_ext.compute.gpu_memory_mb <= 0
                ):
                    raise ValueError(
                        "container CUDA inference manifest requires extension.compute.gpu_memory_mb > 0"
                    )
            elif parsed_ext.execution_mode == "uv_venv":
                if not self.entrypoint:
                    raise ValueError("uv_venv inference manifest requires entrypoint")
                if parsed_ext.lockfile_sha256 is None:
                    raise ValueError(
                        "uv_venv inference manifest requires extension.lockfile_sha256"
                    )
                if (
                    parsed_ext.compute.device == "cuda"
                    and parsed_ext.compute.gpu_memory_mb <= 0
                ):
                    raise ValueError(
                        "uv_venv CUDA inference manifest requires extension.compute.gpu_memory_mb > 0"
                    )
                if self.artifact is not None:
                    raise ValueError("uv_venv inference manifest must not carry an OCI artifact")
            elif self.artifact is not None:
                raise ValueError("direct inference manifest must not carry an OCI artifact")
            if parsed_ext.execution_mode == "direct" and self.ui is not None:
                raise ValueError(
                    "direct inference manifest must not declare ui panels or RPC methods"
                )
        elif self.extension_point == "format_adapter":
            if not self.entrypoint:
                raise ValueError("format_adapter manifest requires entrypoint")
            if self.artifact is not None:
                raise ValueError("format_adapter manifest must not carry an OCI artifact")
            parsed_format_ext = FormatAdapterExtensionStdioV1.model_validate(self.extension)
            if parsed_format_ext.import_spec is not None and "import" not in self.capabilities:
                raise ValueError("format_adapter extension.import requires 'import' capability")
            if parsed_format_ext.export_spec is not None and "export" not in self.capabilities:
                raise ValueError("format_adapter extension.export requires 'export' capability")
        elif self.extension_point == "theme":
            if self.artifact is not None:
                raise ValueError("theme manifest must not carry an OCI artifact")
        else:
            if not self.entrypoint:
                raise ValueError(f"{self.extension_point} manifest requires entrypoint")
            if self.resource is None:
                raise ValueError(f"{self.extension_point} manifest requires resource.memory_mb")
        return self

    def bind_artifact(self, digest_ref: str) -> ExtensionManifestV1:
        if self.artifact is not None:
            raise ValueError("image manifest must not embed artifact before installation")
        if self.extension_point in {"format_adapter", "theme"}:
            raise ValueError(f"{self.extension_point} manifest cannot bind an OCI artifact")
        if (
            self.extension_point == "inference"
            and self.extension.get("execution_mode") in {"direct", "uv_venv"}
        ):
            mode = self.extension.get("execution_mode")
            raise ValueError(f"{mode} inference manifest cannot bind an OCI artifact")
        if not OCI_DIGEST_PATTERN.fullmatch(digest_ref):
            raise ValueError("artifact must be a digest-pinned OCI reference (@sha256:...)")
        return self.model_copy(update={"artifact": digest_ref})


def validate_manifest_dict(payload: dict[str, Any]) -> ExtensionManifestV1:
    return ExtensionManifestV1.model_validate(payload)


def load_manifest_file(path: str | Path) -> ExtensionManifestV1:
    target = Path(path)
    if target.name == "yoao-plugin.json":
        raise ValueError(
            "legacy yoao-plugin.json is unsupported; use manifest.json with yoao-extension-manifest/v1"
        )
    raw = _loads_strict_json(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("manifest must be a JSON object")
    return validate_manifest_dict(raw)


def validate_catalog_artifacts_dict(payload: dict[str, Any]) -> CatalogArtifactsManifestV1:
    return CatalogArtifactsManifestV1.model_validate(payload)


def load_catalog_artifacts_file(path: str | Path) -> CatalogArtifactsManifestV1:
    raw = _loads_strict_json(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("catalog artifacts manifest must be a JSON object")
    return validate_catalog_artifacts_dict(raw)

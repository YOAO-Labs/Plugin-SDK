"""Compose native backend services with the managed plugin HTTP boundary."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from yoao_lifecycle_contract import validate_managed_lifecycle_evidence
from yoao_plugin_sdk.auth import verify_bearer_token
from yoao_protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao_protocol_v2.lifecycle import (
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    GenerationTransitionRequest,
    TerminalDrainRequest,
    parse_gpu_admission_header_values,
)
from yoao_protocol_v2.routing import ROUTE_CONTROL_PATH, ROUTE_STATUS_PATH
from yoao_protocol_v2.routing_runtime import BackendRoutingController, install_backend_routing_controller
from yoao_protocol_v2.scope_retirement import SCOPE_RETIREMENT_PATH

_TOKEN_FILE_ENV = "YOAO_PLUGIN_TOKEN_FILE"
_HOST_ENV = "YOAO_PLUGIN_HOST"
_MAX_TOKEN_BYTES = 8192


def _env(name: str, environ: Mapping[str, str] | None = None) -> str | None:
    source = os.environ if environ is None else environ
    return source.get(name)


def is_loopback_host(host: str | None) -> bool:
    if not isinstance(host, str):
        return False
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if not cleaned:
        return False
    if cleaned in {"127.0.0.1", "::1", "localhost"}:
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def load_plugin_token(
    *,
    bind_host: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    source = os.environ if environ is None else environ
    if _TOKEN_FILE_ENV in source:
        raw_path = source[_TOKEN_FILE_ENV].strip()
        if not raw_path:
            raise RuntimeError("YOAO_PLUGIN_TOKEN_FILE is set but empty")
        path = Path(raw_path)
        try:
            if not path.is_file():
                raise RuntimeError("YOAO_PLUGIN_TOKEN_FILE does not exist or is not a file")
            raw = path.read_bytes()
        except OSError as exc:
            raise RuntimeError("YOAO_PLUGIN_TOKEN_FILE is unreadable") from exc
        if len(raw) > _MAX_TOKEN_BYTES:
            raise RuntimeError("YOAO_PLUGIN_TOKEN_FILE exceeds maximum token size")
        try:
            token = raw.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise RuntimeError("YOAO_PLUGIN_TOKEN_FILE is not valid UTF-8") from exc
        if not token or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in token):
            raise RuntimeError("YOAO_PLUGIN_TOKEN_FILE is empty or invalid")
        return token
    if (
        source.get("YOAO_PLUGIN_EXECUTION_MODE") == "uv_venv"
        and (source.get("YOAO_PLUGIN_INSTALLATION_ID") or "").strip()
        and is_loopback_host(source.get(_HOST_ENV))
        and (bind_host is None or is_loopback_host(bind_host))
    ):
        return None
    raise RuntimeError(
        "YOAO_PLUGIN_TOKEN_FILE is required outside supervised loopback execution"
    )


def require_plugin_bearer(request: Request, expected_token: str) -> None:
    supplied = request.headers.getlist("authorization")
    if len(supplied) != 1 or not verify_bearer_token(supplied[0], expected_token):
        raise HTTPException(status_code=403, detail="Plugin authentication failed")


def plugin_lifecycle_options(
    *, environ: Mapping[str, str] | None = None
) -> dict[str, Any]:
    """Return native lifecycle options only for an explicitly configured plugin."""
    registry = _env("YOAO_PLUGIN_REGISTRY_ID", environ) or ""
    route_registry = _env("ROUTE_REGISTRY_ID", environ) or ""
    resource = _env("YOAO_PLUGIN_GPU_RESOURCE_ID", environ) or None
    if not registry and not route_registry and not resource:
        return {}
    device = _env("YOAO_PLUGIN_DEVICE", environ) or ""
    gpu_uuid = _env("YOAO_PLUGIN_GPU_UUID", environ) or None
    if not registry or device not in {"cpu", "cuda:0"}:
        raise RuntimeError("Invalid plugin registry or device configuration")
    if (device == "cpu" and (resource or gpu_uuid)) or (
        device == "cuda:0" and not (resource and gpu_uuid)
    ):
        raise RuntimeError("Plugin device and GPU identity differ")
    if route_registry != registry:
        raise RuntimeError("Plugin registry and route identity differ")
    return {
        "expected_registry_id": registry,
        "expected_gpu_resource_id": resource,
        "terminal_cpu_enabled": device == "cpu",
        "allow_legacy_workloads": device == "cpu",
    }


def plugin_setup_fields(
    pool_topology: Mapping[str, Mapping[str, int]],
    runtime_versions: Mapping[str, str],
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return plugin-only identity and measured runtime facts for /setup."""
    options = plugin_lifecycle_options(environ=environ)
    if not options:
        return {}
    plugin_id = _env("YOAO_PLUGIN_ID", environ) or ""
    version = _env("YOAO_PLUGIN_VERSION", environ) or ""
    if not plugin_id or not version:
        raise RuntimeError("Plugin identity is unavailable")
    compatibility = json.loads(
        _env("YOAO_PLUGIN_MANAGED_MODEL_COMPATIBILITY", environ) or "[]"
    )
    device = _env("YOAO_PLUGIN_DEVICE", environ) or ""
    terminal = (
        {"terminal_drain_endpoint": "/lifecycle/terminal-drain"}
        if device == "cpu"
        else {"terminal_drain_signed_endpoint": "/lifecycle/terminal-drain-signed"}
    )
    return {
        "plugin_identity": {"plugin_id": plugin_id, "version": version},
        "registry_id": options["expected_registry_id"],
        "gpu_resource_id": options["expected_gpu_resource_id"],
        "physical_gpu_uuid": _env("YOAO_PLUGIN_GPU_UUID", environ) or None,
        "managed_model_compatibility": compatibility,
        "pool_topology": dict(pool_topology),
        "runtime_info": {
            "device": "cpu" if device == "cpu" else "cuda",
            "runtime_versions": dict(runtime_versions),
        },
        "terminal_lifecycle": terminal,
    }


def plugin_verified_lifecycle(
    *,
    pool_topology: Mapping[str, Mapping[str, int]],
    runtime_versions: Mapping[str, str],
    gpu_facts: Mapping[str, Any],
    expected_weights: Sequence[Mapping[str, Any]],
    session_counts: Mapping[str, int],
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Bind approved GPU lifecycle evidence to the measured native deployment."""
    options = plugin_lifecycle_options(environ=environ)
    if not options:
        return False
    path = _env("YOAO_PLUGIN_QUALIFICATION_FILE", environ)
    digest = _env("YOAO_PLUGIN_QUALIFICATION_SHA256", environ)
    if bool(path) != bool(digest):
        raise ValueError(
            "Lifecycle report and approved digest must be supplied together"
        )
    if options["terminal_cpu_enabled"]:
        if path:
            raise ValueError("CPU plugins cannot use GPU lifecycle evidence")
        return False
    if not path:
        return False
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("An approved lifecycle report digest is required")
    with Path(path).open("rb") as source:
        raw = source.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Lifecycle report differs from the approved digest")
    report = json.loads(raw)
    canonical = json.dumps(
        report,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode()
    if raw != canonical:
        raise ValueError("Lifecycle report must use canonical JSON")
    report = validate_managed_lifecycle_evidence(report)
    artifact = _env("YOAO_PLUGIN_OCI_ARTIFACT", environ) or ""
    image_id = _env("YOAO_PLUGIN_IMAGE_ID", environ) or ""
    asset_digest = _env("YOAO_PLUGIN_ASSET_MANIFEST_SHA256", environ) or ""
    plugin_id = _env("YOAO_PLUGIN_ID", environ) or ""
    plugin_version = _env("YOAO_PLUGIN_VERSION", environ) or ""
    if (
        not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", artifact)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id)
        or not re.fullmatch(r"[0-9a-f]{64}", asset_digest)
        or not plugin_id
        or not plugin_version
    ):
        raise ValueError("Lifecycle report requires a complete installation binding")
    registry = options["expected_registry_id"]
    resource = options["expected_gpu_resource_id"]
    uuid = _env("YOAO_PLUGIN_GPU_UUID", environ) or ""
    versions = {
        **runtime_versions,
        "plugin_id": plugin_id,
        "plugin_version": plugin_version,
        "artifact": artifact,
        "asset_manifest_sha256": asset_digest,
        "registry_id": registry,
        "gpu_resource_id": resource,
        "driver_version": gpu_facts.get("driver_version"),
    }
    topology = {
        "registry_id": registry,
        "gpu_resource_id": resource,
        "pools": dict(pool_topology),
    }
    if session_counts:
        topology["session_counts"] = dict(session_counts)
    weight_set = {
        (item.get("sha256"), item.get("size_bytes")) for item in expected_weights
    }
    report_weights = {
        (item["sha256"], item["size_bytes"])
        for item in report["artifacts"]
        if item["kind"] == "weight"
    }
    gpu = report["gpu"]
    final_identity = (report["final_residency"] or {}).get("identity") or {}
    if (
        not report["passed"]
        or report["backend_name"] != plugin_id
        or report["deployment"]["image_id"] != image_id
        or report["deployment"]["pool_topology"] != topology
        or any(
            report["deployment"]["runtime_versions"].get(k) != v
            for k, v in versions.items()
        )
        or gpu_facts.get("device_uuid") != uuid
        or gpu["uuid"] != uuid
        or gpu["driver_version"] != gpu_facts.get("driver_version")
        or gpu["total_memory_mb"] != gpu_facts.get("total_memory_mb")
        or gpu["runtime_version"] != runtime_versions.get("cuda")
        or not weight_set
        or weight_set != report_weights
        or final_identity.get("backend_registry_id") != registry
        or final_identity.get("gpu_resource_id") != resource
    ):
        raise ValueError("Lifecycle report differs from the measured plugin deployment")
    return True


def install_plugin_boundary(
    app: FastAPI,
    registry_id: str | None,
    *,
    bind_host: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> BackendRoutingController:
    token = load_plugin_token(bind_host=bind_host, environ=environ)
    route_registry = _env("ROUTE_REGISTRY_ID", environ)
    if route_registry is not None and route_registry != registry_id:
        raise RuntimeError("Plugin registry and route identity differ")
    controller = install_backend_routing_controller(
        app,
        registry_id=registry_id,
        control_token=token if route_registry else None,
        environ={},
    )
    if token is not None:
        delegated_paths = (
            {ROUTE_CONTROL_PATH, ROUTE_STATUS_PATH, SCOPE_RETIREMENT_PATH}
            if controller.management_available
            else set()
        )

        @app.middleware("http")
        async def authentication(request: Request, call_next):
            if request.url.path != "/health" and request.url.path not in delegated_paths:
                try:
                    require_plugin_bearer(request, token)
                except HTTPException as exc:
                    return JSONResponse(
                        status_code=exc.status_code, content={"detail": exc.detail}
                    )
            return await call_next(request)

    return controller


def install_plugin_service(
    app: FastAPI,
    lifecycle_getter: Callable[[], Any],
    *,
    bind_host: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Install plugin authentication, routing control, and terminal lifecycle routes."""
    options = plugin_lifecycle_options(environ=environ)
    install_plugin_boundary(
        app, options.get("expected_registry_id"), bind_host=bind_host, environ=environ
    )

    if options:
        def lifecycle():
            current = lifecycle_getter()
            if current is None:
                raise HTTPException(status_code=503, detail="backend not ready")
            return current

        if options["terminal_cpu_enabled"]:

            @app.post("/lifecycle/terminal-drain")
            async def terminal_drain(body: TerminalDrainRequest):
                return await lifecycle().terminal_drain(
                    registry_id=body.registry_id,
                    boot_id=body.boot_id,
                    operation_id=body.operation_id,
                )
        else:

            @app.post("/lifecycle/terminal-drain-signed")
            async def terminal_drain_signed(
                body: GenerationTransitionRequest, request: Request
            ):
                try:
                    values = parse_gpu_admission_header_values(
                        request.headers.getlist(GPU_GENERATION_HEADER),
                        request.headers.getlist(GPU_ADMISSION_TOKEN_HEADER),
                    )
                except ValueError as exc:
                    raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED) from exc
                generation, admission_token = values or (None, None)
                return await lifecycle().terminal_drain_signed(
                    body.generation, generation_header=generation, token=admission_token
                )

    return True

"""Compose native backend services with the plugin HTTP boundary."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import time
from contextvars import copy_context
from importlib.metadata import Distribution
from inspect import isawaitable, iscoroutinefunction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from yoao.contracts.lifecycle import validate_managed_lifecycle_evidence
from yoao.contracts.plugin.ui import validate_plugin_proposal_bundle
from yoao_plugin_sdk.auth import verify_bearer_token
from yoao_plugin_sdk.inference.runtime.managed_pool import (
    ManagedBuildTimeout,
    run_blocking_until_complete,
)
from yoao_plugin_sdk.ui_view import (
    PLUGIN_UI_MAX_PAYLOAD_BYTES,
    UiViewValidationError,
    validate_plugin_ui_identifier,
    validate_ui_view,
)
from yoao_plugin_sdk.manifest import load_manifest_file
from yoao.contracts.protocol_v2.errors import LifecycleErrorCode, LifecycleHTTPError
from yoao.contracts.protocol_v2.lifecycle import (
    DIRECT_BOOT_ID_HEADER,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    AdmissionScope,
    GenerationTransitionRequest,
    TerminalDrainRequest,
    parse_gpu_admission_header_values,
)
from yoao.contracts.protocol_v2.routing import ROUTE_CONTROL_PATH, ROUTE_STATUS_PATH
from yoao.contracts.protocol_v2.routing_runtime import BackendRoutingController, install_backend_routing_controller
from yoao.contracts.protocol_v2.scope_retirement import SCOPE_RETIREMENT_PATH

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
    registry = _env("YOAO_PLUGIN_REGISTRY_ID", environ)
    route_registry = _env("ROUTE_REGISTRY_ID", environ)
    resource = _env("YOAO_PLUGIN_GPU_RESOURCE_ID", environ) or None
    if registry is None and route_registry is None and resource is None:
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


def plugin_manifest_identity(distribution_name: str, *, source_root: Path) -> dict[str, str]:
    """Read the inference manifest belonging to the running flat-layout plugin."""
    dist = next(
        Distribution.discover(name=distribution_name, path=[str(source_root)]), None
    )
    if (source_root / "pyproject.toml").is_file() and (
        dist is None or dist.read_text("PKG-INFO") is not None
    ):
        path = source_root / "manifest.json"
    else:
        suffix = ("share", distribution_name, "manifest.json")
        files = dist.files if dist is not None else None
        matches = [file for file in files or () if file.parts[-3:] == suffix]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one packaged manifest for {distribution_name}"
            )
        path = matches[0].locate()
    manifest = load_manifest_file(path)
    if manifest.extension_point != "inference":
        raise ValueError("Expected an inference plugin manifest")
    return {"plugin_id": manifest.plugin_id, "version": manifest.version}


def direct_plugin_setup_fields(
    plugin_id: str,
    version: str,
    pool_topology: Mapping[str, Mapping[str, int]],
    runtime_versions: Mapping[str, str],
    *,
    device: str,
) -> dict[str, Any]:
    """Report artifact identity and runtime facts without claiming a registry binding."""
    if not plugin_id.strip() or not version.strip():
        raise RuntimeError("Plugin identity is unavailable")
    if device not in {"cpu", "cuda"}:
        raise ValueError("Runtime device must be cpu or cuda")
    return {
        "plugin_identity": {"plugin_id": plugin_id, "version": version},
        "pool_topology": dict(pool_topology),
        "runtime_info": {"device": device, "runtime_versions": dict(runtime_versions)},
    }


def plugin_setup_fields(
    pool_topology: Mapping[str, Mapping[str, int]],
    runtime_versions: Mapping[str, str],
    *,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return managed /setup fields, or no fields for an unregistered plugin."""
    options = plugin_lifecycle_options(environ=environ)
    if not options:
        return {}
    cpu = options["terminal_cpu_enabled"]
    fields = direct_plugin_setup_fields(
        _env("YOAO_PLUGIN_ID", environ) or "",
        _env("YOAO_PLUGIN_VERSION", environ) or "",
        pool_topology,
        runtime_versions,
        device="cpu" if cpu else "cuda",
    )
    fields.update(
        registry_id=options["expected_registry_id"],
        gpu_resource_id=options["expected_gpu_resource_id"],
        physical_gpu_uuid=_env("YOAO_PLUGIN_GPU_UUID", environ) or None,
        managed_model_compatibility=json.loads(
            _env("YOAO_PLUGIN_MANAGED_MODEL_COMPATIBILITY", environ) or "[]"
        ),
        terminal_lifecycle=(
            {"terminal_drain_endpoint": "/lifecycle/terminal-drain"}
            if cpu
            else {"terminal_drain_signed_endpoint": "/lifecycle/terminal-drain-signed"}
        ),
    )
    return fields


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
    lifecycle_getter: Callable[[], Any],
    bind_host: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> BackendRoutingController:
    token = load_plugin_token(bind_host=bind_host, environ=environ)
    registry = _env("YOAO_PLUGIN_REGISTRY_ID", environ)
    if registry_id == "" or (registry is not None and registry != registry_id):
        raise RuntimeError("Plugin registry differs from the configured binding")
    route_registry = _env("ROUTE_REGISTRY_ID", environ)
    if route_registry is not None and route_registry != registry_id:
        raise RuntimeError("Plugin registry and route identity differ")
    controller = install_backend_routing_controller(
        app,
        registry_id=registry_id,
        control_token=token if route_registry else None,
        environ={},
    )
    delegated_paths = {"/health"}
    if controller.management_available:
        delegated_paths.update((ROUTE_CONTROL_PATH, ROUTE_STATUS_PATH, SCOPE_RETIREMENT_PATH))

    class _PluginAdmissionMiddleware:
        def __init__(self, inner_app):
            self.inner_app = inner_app

        async def __call__(self, scope, receive, send):
            if scope.get("type") != "http":
                await self.inner_app(scope, receive, send)
                return
            path = str(scope.get("path") or "")
            if token is not None and path not in delegated_paths:
                req = Request(scope)
                try:
                    require_plugin_bearer(req, token)
                except HTTPException as exc:
                    resp = JSONResponse(
                        status_code=exc.status_code, content={"detail": exc.detail}
                    )
                    await resp(scope, receive, send)
                    return
            boot_header_name = DIRECT_BOOT_ID_HEADER.lower().encode("ascii")
            boots = [
                value.decode("latin-1")
                for name, value in scope.get("headers", ())
                if name.lower() == boot_header_name
            ]
            if boots:
                current = (
                    lifecycle_getter()
                    if registry_id is None and len(boots) == 1
                    else None
                )
                if current is None or boots[0] != current.boot_id:
                    resp = JSONResponse(
                        status_code=409,
                        content={"detail": "Direct plugin boot mismatch"},
                    )
                    await resp(scope, receive, send)
                    return
            await self.inner_app(scope, receive, send)

    app.add_middleware(_PluginAdmissionMiddleware)
    app.state.plugin_lifecycle_getter = lifecycle_getter

    return controller


def _gpu_admission_headers(request: Request) -> tuple[str | None, str | None]:
    try:
        return parse_gpu_admission_header_values(
            request.headers.getlist(GPU_GENERATION_HEADER),
            request.headers.getlist(GPU_ADMISSION_TOKEN_HEADER),
        ) or (None, None)
    except ValueError as exc:
        raise LifecycleHTTPError(LifecycleErrorCode.ADMISSION_DENIED) from exc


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
        app,
        options.get("expected_registry_id"),
        lifecycle_getter=lifecycle_getter,
        bind_host=bind_host,
        environ=environ,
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
                generation, admission_token = _gpu_admission_headers(request)
                return await lifecycle().terminal_drain_signed(
                    body.generation, generation_header=generation, token=admission_token
                )

    return True


async def _rpc_payload(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if len(raw) > PLUGIN_UI_MAX_PAYLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Plugin RPC request exceeds 256 KiB")
    try:
        payload = json.loads(raw.decode("utf-8")) if raw else {}
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Invalid JSON body") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Plugin RPC body must be a JSON object")
    return payload


async def _invoke_rpc(handler: Callable[[dict[str, Any]], Any], payload: dict[str, Any]) -> Any:
    if iscoroutinefunction(handler) or iscoroutinefunction(type(handler).__call__):
        result = handler(payload)
    else:
        result = await run_blocking_until_complete(copy_context().run, handler, payload)
    return await result if isawaitable(result) else result


def register_plugin_rpc_handlers(
    app: FastAPI,
    handlers: Mapping[str, Callable[[dict[str, Any]], Any]],
    *,
    proposal_handlers: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None,
    analysis_handlers: Mapping[str, Callable[[dict[str, Any]], Any]] | None = None,
    allowed_methods: Sequence[str] | None = None,
) -> None:
    """Register view/proposal RPCs and separately admitted image analysis workloads.

    Analysis handlers receive the full host envelope and return a heatmap result dict.
    Install the plugin boundary before registering them so admission uses the same
    lifecycle as prediction, including drain and GPU generation checks.
    """
    validated_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
    for name, fn in handlers.items():
        clean_name = validate_plugin_ui_identifier(name, label="rpc handler name")
        validated_handlers[clean_name] = fn
    validated_proposal_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
    for name, fn in (proposal_handlers or {}).items():
        clean_name = validate_plugin_ui_identifier(name, label="proposal handler name")
        if clean_name in validated_handlers:
            raise ValueError(
                f"RPC method {clean_name!r} cannot be registered as both a read-only view and a proposal handler"
            )
        validated_proposal_handlers[clean_name] = fn
    validated_analysis_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
    for name, fn in (analysis_handlers or {}).items():
        clean_name = validate_plugin_ui_identifier(name, label="analysis handler name")
        if clean_name in validated_handlers or clean_name in validated_proposal_handlers:
            raise ValueError(f"Analysis method {clean_name!r} cannot also be a view or proposal handler")
        validated_analysis_handlers[clean_name] = fn
    allowed_list = (
        list(allowed_methods)
        if allowed_methods is not None
        else list(validated_handlers.keys())
    )

    if validated_analysis_handlers:
        from yoao_plugin_sdk.image_analysis import _AnalysisRequest

        lifecycle_getter = getattr(app.state, "plugin_lifecycle_getter", None)
        if lifecycle_getter is None:
            raise ValueError("image analysis requires install_plugin_boundary or install_plugin_service")
        if not validated_analysis_handlers.keys().isdisjoint(allowed_list):
            raise ValueError("image analysis cannot be invoked by a UI view")

        # /plugin-rpc/ is read-only and bypasses signed execution route admission.
        @app.post("/plugin-image-analysis/{method}")
        async def plugin_image_analysis(method: str, request: Request):
            handler = validated_analysis_handlers.get(method)
            if handler is None:
                raise HTTPException(status_code=404, detail="Unknown image analysis method")
            payload = await _rpc_payload(request)
            try:
                binding = _AnalysisRequest.model_validate(payload)
                if binding.method != method:
                    raise ValueError("method mismatch")
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="Invalid image analysis request") from exc
            lifecycle = lifecycle_getter()
            if lifecycle is None:
                raise HTTPException(status_code=503, detail="backend not ready")
            generation, token = _gpu_admission_headers(request)
            operation = await lifecycle.begin_workload(
                AdmissionScope.PREDICT, generation_header=generation, token=token
            )
            started = time.perf_counter()
            try:
                result = await _invoke_rpc(handler, payload)
            except ManagedBuildTimeout as exc:
                operation.track_future(exc.builder)
                app.state.backend_routing_controller.track_background_future(exc.builder)
                raise HTTPException(status_code=504, detail="Model build timed out") from exc
            finally:
                await operation.close()
            try:
                body = await run_blocking_until_complete(binding.encode_result, result)
            except (ValueError, OverflowError) as exc:
                raise HTTPException(status_code=502, detail="Invalid image analysis result") from exc
            return Response(
                content=body,
                media_type="application/json",
                headers={"X-YOAO-Plugin-Duration-Ms": f"{(time.perf_counter() - started) * 1000:.3f}"},
            )

    @app.post("/plugin-rpc/{method}")
    async def plugin_rpc_dispatch(method: str, request: Request):
        try:
            clean_method = validate_plugin_ui_identifier(method, label="method")
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Unknown plugin RPC method") from exc
        is_proposal = clean_method in validated_proposal_handlers
        handler = (
            validated_proposal_handlers.get(clean_method)
            if is_proposal
            else validated_handlers.get(clean_method)
        )
        if handler is None:
            raise HTTPException(status_code=404, detail="Unknown plugin RPC method")
        payload = await _rpc_payload(request)
        t_handler = time.perf_counter()
        result = await _invoke_rpc(handler, payload)
        if is_proposal:
            try:
                validated = validate_plugin_proposal_bundle(
                    result,
                    expected_request_id=str(payload.get("request_id") or ""),
                    expected_source_revision=str(payload.get("source_revision") or ""),
                ).model_dump(mode="json", exclude_none=True)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
        else:
            try:
                validated = validate_ui_view(result, allowed_methods=allowed_list)
            except UiViewValidationError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
        plugin_ms = (time.perf_counter() - t_handler) * 1000.0
        return JSONResponse(
            status_code=200,
            content=validated,
            headers={"X-YOAO-Plugin-Duration-Ms": f"{plugin_ms:.3f}"},
        )

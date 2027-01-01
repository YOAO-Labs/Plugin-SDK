"""HTTP composition for detection providers; model code never handles protocol envelopes."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID
import httpx

from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from yoao_plugin_sdk.inference.controls import ParamUi, VariantAxis, VariantOption
from yoao.contracts.protocol_v2.roles import PlatformRole
from yoao_plugin_sdk.inference.runtime.plugin_service import (
    direct_plugin_setup_fields,
    install_plugin_boundary,
)
from yoao_plugin_sdk.inference.runtime.gpu_lifecycle import ManagedGpuLifecycle
from yoao_plugin_sdk.inference.runtime.managed_pool import (
    BuildArtifact,
    ManagedBuildTimeout,
    ManagedLruPool,
    ManagedPoolBusyError,
    run_blocking_until_complete,
)
from yoao_plugin_sdk.inference.runtime.versions import versions_payload
from yoao.contracts.protocol_v2 import BatchPredictResponse, PredictionResult, TaskItem
from yoao.contracts.protocol_v2.lifecycle import (
    AdmissionScope,
    GenerationTransitionRequest,
    LifecycleModeRequest,
    LifecycleResetRequest,
    ManagedLifecycleCapabilities,
    TerminalDrainRequest,
    GPU_GENERATION_HEADER,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_HEALTH_CHALLENGE_HEADER,
    GPU_HEALTH_CHALLENGE_QUERY_PARAM,
    match_gpu_health_challenge,
    parse_gpu_admission_header_values,
    parse_gpu_control_token_header_values,
)
from yoao.contracts.protocol_v2.version import PROTOCOL_VERSION, COMPAT_PROTOCOL_VERSIONS

from .conversion import rectangles
from .image import fetch_image
from .types import CpuStandaloneMode, DetectionConfig, DetectionProvider


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conf: float = Field(
        default=0.25, ge=0, le=1, allow_inf_nan=False, title="置信度阈值",
        json_schema_extra={"x-platform-role": PlatformRole.CONFIDENCE.value, **ParamUi(widget="slider").hints()},
    )
    iou: float = Field(
        default=0.7, ge=0, le=1, allow_inf_nan=False, title="IoU 阈值",
        json_schema_extra={"x-platform-role": PlatformRole.IOU.value, **ParamUi(widget="slider").hints()},
    )
    max_det: int = Field(
        default=300, ge=1, le=1000, title="最大检出数",
        json_schema_extra={"x-platform-role": PlatformRole.MAX_DET.value},
    )


def receipt_digest(receipt: dict) -> str:
    return hashlib.sha256(
        json.dumps(
            receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _validation_http_error(exc: ValidationError) -> HTTPException:
    return HTTPException(
        422,
        detail=exc.errors(
            include_url=False, include_input=False, include_context=False
        ),
    )


async def _parse_json_body(request: Request) -> Any:
    try:
        return await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(422, "Malformed JSON request body") from exc


def _validate_model(model_cls: type[Any], payload: Any) -> Any:
    try:
        return model_cls.model_validate(payload)
    except ValidationError as exc:
        raise _validation_http_error(exc) from exc


def _validate_model_json(model_cls: type[Any], raw: bytes) -> Any:
    try:
        return model_cls.model_validate_json(raw)
    except (ValidationError, UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise _validation_http_error(exc) from exc
        raise HTTPException(422, "Malformed JSON request body") from exc


def create_detection_app(
    provider: DetectionProvider, config: DetectionConfig, *, bind_host: str | None = None
) -> FastAPI:
    """Compose one process, one pool, and one lifecycle around a provider."""

    deployment_mode = config.deployment_mode
    has_cpu_terminal_drain = (
        isinstance(deployment_mode, CpuStandaloneMode)
        and bool(config.expected_registry_id)
    )
    has_gpu_terminal_drain = (
        config.device.startswith("cuda:")
        and bool(config.expected_registry_id)
        and bool(config.expected_gpu_resource_id)
    )

    topology = {"models": {"cap": config.pool_capacity}}
    device_family = "cpu" if config.device == "cpu" else "cuda"
    if config.expected_registry_id is None and config.plugin_identity:
        setup_fields = direct_plugin_setup_fields(
            config.plugin_identity["plugin_id"],
            config.plugin_identity["version"],
            topology,
            config.versions,
            device=device_family,
        )
    else:
        setup_fields = {
            "pool_topology": topology,
            "plugin_identity": dict(config.plugin_identity),
            "runtime_info": {
                "device": device_family,
                "runtime_versions": dict(config.versions),
            },
        }
    if config.expected_registry_id is not None:
        setup_fields.update(
            registry_id=config.expected_registry_id,
            gpu_resource_id=config.expected_gpu_resource_id,
            physical_gpu_uuid=config.physical_gpu_uuid,
        )

    def resolve_managed(identity_obj: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        if config.managed_store is None:
            raise HTTPException(409, "Managed models are not configured")
        ref = identity_obj["ref"]
        try:
            path, receipt = config.managed_store.resolve(
                ref["model_version_id"], ref["sha256"]
            )
            actual = config.runtime_receipt(receipt)
            if any(
                actual.get(k) != ref[k]
                for k in ("model_version_id", "sha256", "classes_digest")
            ):
                raise ValueError("installed model identity changed")
            runtime = actual.get("inference_runtime")
            if (
                runtime != identity_obj["runtime"]
                or receipt_digest(actual) != identity_obj["receipt_digest"]
            ):
                raise ValueError("installed model runtime changed")
            return path, receipt
        except HTTPException:
            raise
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(409, str(exc)) from exc

    def preflight(key: str) -> None:
        identity_obj = json.loads(key)
        if identity_obj["kind"] == "builtin":
            if identity_obj["name"] not in config.catalog:
                raise HTTPException(422, "Unsupported model variant")
            return
        resolve_managed(identity_obj)

    def build(key: str) -> BuildArtifact:
        identity_obj = json.loads(key)
        if identity_obj["kind"] == "builtin":
            name = identity_obj["name"]
            model = provider.load(name, config.device, config.catalog[name])
        else:
            ref = identity_obj["ref"]
            path, receipt = resolve_managed(identity_obj)
            model = provider.load(
                "trained:" + ref["model_version_id"],
                config.device,
                {"receipt": receipt, "path": path, "frozen_model_ref": ref},
            )
        return BuildArtifact(resource=model, attachments=(model,))

    def close_models(items: tuple[Any, ...]) -> None:
        for item in items:
            item.close()

    pool = ManagedLruPool(
        config.pool_capacity,
        build,
        lambda key: key,
        lambda: None,
        cleanup_attachments=close_models,
        device_of=lambda _: config.device,
        preflight=preflight,
        pool_name="models",
    )
    lifecycle = ManagedGpuLifecycle(
        pool,
        verify_keyring=config.verify_keyring,
        evictable_verified=config.evictable_verified,
        allow_legacy_workloads=config.device == "cpu" or config.allow_legacy_workloads,
        expected_registry_id=config.expected_registry_id,
        expected_gpu_resource_id=config.expected_gpu_resource_id,
        terminal_cpu_enabled=config.device == "cpu",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            await lifecycle.shutdown()

    app = FastAPI(title="YOAO detection plugin", lifespan=lifespan)

    controller = install_plugin_boundary(
        app,
        config.expected_registry_id,
        lifecycle_getter=lambda: lifecycle,
        bind_host=bind_host,
    )

    def track(operation, future):
        operation.track_future(future)
        if future is not None:
            controller.track_background_future(future)

    def track_pending_builders(operation, key: str | None) -> None:
        if key is None:
            return
        for pending in pool.pending_builder_futures_now(key):
            track(operation, pending)

    async def run_tracked(operation, call, *args):
        future = asyncio.get_running_loop().run_in_executor(None, call, *args)
        track(operation, future)
        outer_cancelled: asyncio.CancelledError | None = None
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError as exc:
                if future.cancelled():
                    raise
                outer_cancelled = outer_cancelled or exc
            except BaseException:
                if future.done():
                    break
                raise
        if outer_cancelled is not None:
            try:
                future.result()
            except BaseException as exc:
                if exc is not outer_cancelled:
                    raise outer_cancelled from exc
            raise outer_cancelled
        return future.result()

    def headers(request: Request):
        try:
            return parse_gpu_admission_header_values(
                request.headers.getlist(GPU_GENERATION_HEADER),
                request.headers.getlist(GPU_ADMISSION_TOKEN_HEADER),
            ) or (None, None)
        except ValueError as exc:
            raise HTTPException(
                status_code=403, detail="Invalid GPU admission headers"
            ) from exc

    def control_token(request: Request):
        try:
            return parse_gpu_control_token_header_values(
                request.headers.getlist(GPU_GENERATION_HEADER),
                request.headers.getlist(GPU_ADMISSION_TOKEN_HEADER),
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=403, detail="Invalid GPU control headers"
            ) from exc

    async def begin(request: Request, scope: AdmissionScope):
        generation, token = headers(request)
        return await lifecycle.begin_workload(
            scope, generation_header=generation, token=token
        )

    def validate_context_structure(context: Any) -> dict[str, Any]:
        if not isinstance(context, dict):
            raise HTTPException(422, "Context must be an object")
        if context.get("task", "detect") not in ("detect", "detection") or context.get(
            "type"
        ) not in (None, "none"):
            raise HTTPException(422, "Only non-interactive detection is supported")
        ref = context.get("frozen_model_ref")
        variants = context.get("model_variants") or context.get("variants") or {}
        if not isinstance(variants, dict):
            raise HTTPException(422, "Model variants must be an object")
        if ref is None:
            if context.get("model_id") not in (None, "detect"):
                raise HTTPException(422, "Unknown model id")
            name = variants.get("size", config.default_model)
            if (
                name not in config.catalog
                or variants.get("series", config.series) != config.series
                or any(k not in {"series", "size"} for k in variants)
            ):
                raise HTTPException(422, "Unsupported model variant")
            return {"kind": "builtin", "name": name}
        if not isinstance(ref, dict) or variants or config.managed_store is None:
            raise HTTPException(
                422,
                "Managed model reference requires an installed model and empty variants",
            )
        return {"kind": "managed", "ref": ref, "model_id": context.get("model_id")}

    async def resolve_identity(
        parsed_context: dict[str, Any], operation
    ) -> tuple[str, dict | None]:
        if parsed_context["kind"] == "builtin":
            return (
                json.dumps(
                    {"kind": "builtin", "name": parsed_context["name"]}, sort_keys=True
                ),
                None,
            )
        ref = parsed_context["ref"]
        try:
            version = str(UUID(str(ref["model_version_id"])))
            if parsed_context["model_id"] != "trained:" + version:
                raise ValueError("model_id does not match reference")
            receipt = await run_tracked(
                operation, config.managed_store.receipt, version
            )
            actual = config.runtime_receipt(receipt)
            if any(
                actual.get(k) != ref.get(k)
                for k in ("model_version_id", "sha256", "classes_digest")
            ):
                raise ValueError("reference differs from installed receipt")
            runtime = actual["inference_runtime"]
            pinned = ref.get("inference_runtime")
            if (
                pinned is None
                and runtime.get("qualification", {}).get("device") != "cpu"
            ) or (pinned is not None and pinned != runtime):
                raise ValueError("reference runtime differs from installed runtime")
            key = json.dumps(
                {
                    "kind": "managed",
                    "ref": ref,
                    "runtime": runtime,
                    "receipt_digest": receipt_digest(actual),
                    "device": config.device,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            return key, {
                "trained_model": {
                    k: actual[k]
                    for k in ("model_version_id", "sha256", "classes_digest")
                },
                "inference_runtime": runtime,
            }
        except (KeyError, ValueError, FileNotFoundError) as exc:
            raise HTTPException(409, str(exc)) from exc

    def runtime_facts():
        return config.runtime_info() if callable(config.runtime_info) else config.runtime_info

    @app.get("/health")
    async def health(request: Request, response: Response):
        challenge = match_gpu_health_challenge(
            request.headers.getlist(GPU_HEALTH_CHALLENGE_HEADER),
            request.query_params.getlist(GPU_HEALTH_CHALLENGE_QUERY_PARAM),
        )
        if challenge is not None:
            response.headers[GPU_HEALTH_CHALLENGE_HEADER] = challenge
            response.headers["Cache-Control"] = "no-store"
        snapshot, residency = await lifecycle.snapshot_and_residency()
        facts = runtime_facts()
        return {
            "status": "ok",
            "compute": {
                "configured_device": config.device,
                "effective_device": config.device if snapshot["current_size"] else None,
                "cpu_fallback_supported": False,
            },
            "pool": snapshot,
            "pool_topology": {"models": {"cap": snapshot["cap"]}},
            "gpu_info": {
                "device_uuid": config.physical_gpu_uuid,
                "driver_version": facts.get("driver_version"),
                "total_memory_mb": facts.get("total_memory_mb"),
            },
            "residency": residency.model_dump(mode="json"),
        }

    params_schema = Params.model_json_schema()
    axes = [
        VariantAxis(
            key="series", title="系列",
            variants=[VariantOption(value=config.series, label=config.series)],
        ),
        VariantAxis(
            key="size", title="尺寸",
            variants=[
                VariantOption(value=size, label=size, recommended=size == config.default_model)
                for size in config.catalog
            ],
        ),
    ]
    supported_variants = [axis.model_dump(exclude_none=True) for axis in axes]

    @app.get("/setup")
    async def setup():
        model = {
            "id": "detect",
            "display_name": config.display_name,
            "task": "detect",
            "is_interactive": False,
            "composition": "atom",
            "output_attribute_types": ["class"],
            "resource_profile": {
                "device": "gpu" if config.device.startswith("cuda:") else "cpu",
                "batchable": True,
            },
            "default_variants": {"series": config.series, "size": config.default_model},
            "supported_prompts": ["none"],
            "supported_inputs": ["full_image", "crop"],
            "supported_geometric_outputs": ["bbox"],
            "supported_variants": supported_variants,
            "params": params_schema,
        }
        result = {
            "protocol_version": PROTOCOL_VERSION,
            "compat_protocol_versions": COMPAT_PROTOCOL_VERSIONS,
            "task_contract_revision": 1,
            "name": "detection-plugin",
            "is_interactive": False,
            "supported_prompts": ["none"],
            "supported_geometric_outputs": ["bbox"],
            "models": [model],
            **setup_fields,
            "warmup_endpoint": True,
            "params": params_schema,
            "managed_model_compatibility": list(config.managed_model_compatibility),
            "runtime_info": {**setup_fields.get("runtime_info", {}), **runtime_facts()},
        }
        if config.evictable_verified:
            result["managed_lifecycle"] = ManagedLifecycleCapabilities().model_dump(
                mode="json"
            )
        if has_gpu_terminal_drain:
            result["terminal_lifecycle"] = {
                "terminal_drain_signed_endpoint": "/lifecycle/terminal-drain-signed"
            }
        elif has_cpu_terminal_drain:
            result["terminal_lifecycle"] = {
                "terminal_drain_endpoint": "/lifecycle/terminal-drain"
            }
        return result

    @app.get("/versions")
    async def versions():
        return versions_payload(
            config.versions.get("model_version", config.default_model),
            config.versions.get("backend_version", "0.1.0"),
            **{
                k: v
                for k, v in config.versions.items()
                if k not in {"model_version", "backend_version"}
            },
        )

    @app.post("/managed-models")
    async def install(request: Request):
        if config.managed_store is None:
            raise HTTPException(404, "Managed models are not configured")
        raw_body = await _parse_json_body(request)
        body = _validate_model(config.install_request_model, raw_body)
        operation = await lifecycle.begin_maintenance()
        try:
            install_task = asyncio.create_task(config.managed_store.install(body))
            track(operation, install_task)
            try:
                installed = await asyncio.shield(install_task)
            except asyncio.CancelledError:
                while not install_task.done():
                    try:
                        await asyncio.shield(install_task)
                    except asyncio.CancelledError:
                        pass
                    except BaseException:
                        break
                raise
            return config.runtime_receipt(installed)
        finally:
            await operation.close()

    @app.get("/managed-models/{version_id}")
    async def receipt(version_id: str):
        if config.managed_store is None:
            raise HTTPException(404, "Managed models are not configured")
        try:
            return config.runtime_receipt(
                await run_blocking_until_complete(
                    config.managed_store.receipt, version_id
                )
            )
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(404, "Managed model unavailable") from exc

    @app.post("/predict")
    async def predict(request: Request):
        body = await _parse_json_body(request)
        if not isinstance(body, dict) or not isinstance(
            body.get("context", {}), dict
        ):
            raise HTTPException(422, "Invalid prediction envelope")
        single = "task" in body and "tasks" not in body
        raw_tasks = [body["task"]] if single else body.get("tasks")
        if not isinstance(raw_tasks, list) or not raw_tasks:
            raise HTTPException(422, "At least one task is required")
        context = body.get("context", {})
        try:
            tasks = [TaskItem.model_validate(item) for item in raw_tasks]
            params = Params.model_validate(context.get("params") or {}).model_dump()
        except ValidationError as exc:
            raise _validation_http_error(exc) from exc
        if "classes" in context:
            classes = context["classes"]
            if (
                not isinstance(classes, list)
                or not classes
                or any(type(index) is not int or index < 0 for index in classes)
            ):
                raise HTTPException(
                    422,
                    "classes must be a nonempty list of nonnegative integer indices",
                )
            params["classes"] = classes
        parsed_context = validate_context_structure(context)

        operation = await begin(request, AdmissionScope.PREDICT)
        key = None
        try:
            key, meta = await resolve_identity(parsed_context, operation)
            output = []
            try:
                async with pool.borrow(key) as lease:
                    if "classes" in params and any(
                        index >= len(lease.resource.classes)
                        for index in params["classes"]
                    ):
                        raise HTTPException(
                            422, "class index is not supported by the model"
                        )
                    model_version = (
                        context.get("model_id") if meta else json.loads(key)["name"]
                    )
                    for task_index, task in enumerate(tasks):
                        try:
                            image = await run_tracked(
                                operation,
                                fetch_image,
                                task.file_path,
                                config.allowed_image_hosts,
                            )
                        except (ValueError, OSError, httpx.HTTPError) as exc:
                            raise HTTPException(
                                422,
                                "Image input is invalid or unavailable; check the allowed host and image limits",
                            ) from exc
                        detected = await run_tracked(
                            operation,
                            lease.resource.predict,
                            image,
                            params,
                        )
                        items = rectangles(
                            detected, lease.resource.classes, image.width, image.height
                        )
                        output.append(
                            PredictionResult(
                                task=task.id,
                                result=items,
                                meta=meta,
                                model_version=model_version,
                                cache_hit=lease.cache_hit if task_index == 0 else True,
                                model_load_ms=lease.load_ms if task_index == 0 else None,
                            )
                        )
            except ManagedPoolBusyError as exc:
                raise HTTPException(503, str(exc)) from exc
            except ManagedBuildTimeout as exc:
                track(operation, exc.builder)
                raise HTTPException(504, str(exc)) from exc
            if single:
                return output[0].model_dump(exclude_none=True)
            return BatchPredictResponse(results=output).model_dump(exclude_none=True)
        finally:
            track_pending_builders(operation, key)
            await operation.close()

    @app.post("/warmup")
    async def warmup(request: Request):
        body = await _parse_json_body(request)
        parsed_context = validate_context_structure(body)
        operation = await begin(request, AdmissionScope.WARMUP)
        key = None
        try:
            key, _ = await resolve_identity(parsed_context, operation)
            try:
                hit, duration, evicted = await pool.warmup(key)
            except ManagedPoolBusyError as exc:
                raise HTTPException(503, str(exc)) from exc
            except ManagedBuildTimeout as exc:
                track(operation, exc.builder)
                raise HTTPException(504, str(exc)) from exc
            return {
                "ok": True,
                "cache_hit": hit,
                "model_load_ms": duration,
                "evicted": evicted,
            }
        finally:
            track_pending_builders(operation, key)
            await operation.close()

    @app.post("/unload")
    async def unload(request: Request):
        generation, token = headers(request)
        body = await request.body()
        if not body.strip():
            if generation is not None:
                raise HTTPException(403, "Generation requires a signed transition")
            try:
                return await lifecycle.legacy_unload()
            except ManagedPoolBusyError as exc:
                raise HTTPException(503, str(exc)) from exc
        transition = _validate_model_json(GenerationTransitionRequest, body)
        try:
            return (
                await lifecycle.managed_unload(
                    transition.generation, generation_header=generation, token=token
                )
            ).model_dump(mode="json")
        except ManagedPoolBusyError as exc:
            raise HTTPException(503, str(exc)) from exc

    if has_cpu_terminal_drain:

        @app.post("/lifecycle/terminal-drain")
        async def terminal_drain(body: TerminalDrainRequest):
            return await lifecycle.terminal_drain(
                registry_id=body.registry_id,
                boot_id=body.boot_id,
                operation_id=body.operation_id,
            )

    if has_gpu_terminal_drain:

        @app.post("/lifecycle/terminal-drain-signed")
        async def terminal_drain_signed(
            body: GenerationTransitionRequest, request: Request
        ):
            generation, token = headers(request)
            return await lifecycle.terminal_drain_signed(
                body.generation, generation_header=generation, token=token
            )

    @app.post("/drain")
    @app.post("/drain/cancel")
    async def drain(request: Request):
        generation, token = headers(request)
        transition = _validate_model(
            GenerationTransitionRequest, await _parse_json_body(request)
        )
        method = (
            lifecycle.cancel_drain
            if request.url.path.endswith("/cancel")
            else lifecycle.drain
        )
        return (
            await method(
                transition.generation, generation_header=generation, token=token
            )
        ).model_dump(mode="json")

    @app.post("/lifecycle/mode")
    async def mode(request: Request):
        req = _validate_model(LifecycleModeRequest, await _parse_json_body(request))
        return (
            await lifecycle.set_mode(
                req,
                token=control_token(request),
            )
        ).model_dump(mode="json")

    @app.post("/lifecycle/reset")
    async def reset(request: Request):
        req = _validate_model(LifecycleResetRequest, await _parse_json_body(request))
        return (
            await lifecycle.reset(
                req,
                token=control_token(request),
            )
        ).model_dump(mode="json")

    return app

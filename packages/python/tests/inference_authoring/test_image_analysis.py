"""Author CLI, manifest identity, and admitted HTTP execution for analysis panels."""

from __future__ import annotations

import json
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi import FastAPI
import httpx
import pytest
from yoao.contracts.plugin import ui
from yoao.contracts.protocol_v2.lifecycle import (
    AdmissionScope,
    AdmissionTokenClaims,
    GPU_ADMISSION_TOKEN_HEADER,
    GPU_GENERATION_HEADER,
    LifecycleModeRequest,
    sign_admission_token,
)
from yoao_plugin_sdk.cli import main
from yoao_plugin_sdk.inference import load_manifest, runtime
from yoao_plugin_sdk.inference.runtime.plugin_service import install_plugin_service
from yoao_plugin_sdk.manifest import load_manifest_file, validate_manifest_dict
from yoao_plugin_sdk.ui_view import markdown, ui_view

# The released protocol lock predates image analysis. Its legacy author workflows
# still run in the same suite; these cases require the candidate protocol.
pytestmark = pytest.mark.skipif(
    not hasattr(ui, "PluginImageAnalysisResultV1"),
    reason="requires yoao-sdk[protocol] with image analysis support",
)

PATH = "/plugin-image-analysis/analyze"
TOKEN = "s" * 48


@pytest.fixture
def manifest(tmp_path):
    root = tmp_path / "lens"
    assert main(["init", "--type", "inference", str(root)]) == 0
    doc = json.loads((root / "manifest.json").read_bytes())
    doc["extension"].update(execution_mode="container", asset_manifest_sha256="a" * 64)
    doc["ui"] = {
        "panels": [{
            "id": "lens",
            "title": "Lens",
            "renderer": "webview",
            "contexts": ["annotate:image", "review:image"],
            "sandbox": {
                "entry": "panel.worker.js",
                "sha256": "b" * 64,
                "size_bytes": 512,
                "targets": ["web"],
                "bridge_version": "1.1",
                "data_source": "backend_rpc",
                "required_capabilities": ["image.analyze_read_only", "overlay.heatmap_2d"],
                "allowed_actions": ["analyze_image"],
            },
            "image_analysis": {
                "method": "analyze",
                "models": [{"model_id": "detect"}],
            },
        }],
        "rpc_methods": [{
            "name": "analyze",
            "read_only": True,
            "output_kind": "image_analysis_heatmap",
            "analysis_protocol": ui.PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL,
            "timeout_ms": 30_000,
        }],
    }
    return doc


@pytest.mark.parametrize("mixed", [False, True])
def test_analysis_manifest_cli_build_and_identity(tmp_path, manifest, mixed):
    root = tmp_path / "lens"
    path = root / "manifest.json"
    panel = manifest["ui"]["panels"][0]
    if mixed:
        panel.update(methods=["inspect"], initial_method="inspect")
        panel["contexts"].append("annotate:video")
        panel["sandbox"]["required_capabilities"].append("rpc.read_only")
        manifest["ui"]["rpc_methods"].append({"name": "inspect", "read_only": True})
    path.write_text(json.dumps(manifest))
    (root / "pyproject.toml").write_text('[project]\nname = "lens"\n')
    assert main(["validate", str(path)]) == 0
    assert runtime.plugin_manifest_identity("lens", source_root=root) == {
        "plugin_id": manifest["plugin_id"], "version": manifest["version"]
    }
    source = load_manifest_file(path)
    assert source.ui.panels[0].initial_method == ("inspect" if mixed else None)
    assert source.ui.rpc_methods[0].view_protocol is None
    bound = source.bind_artifact("registry.example/lens@sha256:" + "c" * 64)
    path.write_text(bound.model_dump_json(exclude_none=True))
    assert load_manifest(path).ui == ui.PluginUiManifestV1.model_validate(manifest["ui"])


def test_analysis_requires_image_only_context_without_a_view(manifest):
    manifest["ui"]["panels"][0]["contexts"].append("review:video")
    with pytest.raises(ValueError, match="image"):
        validate_manifest_dict(manifest)


@pytest.mark.parametrize("invalid", ["initial", "undeclared", "wrong_kind", "capability", "timeout"])
def test_author_rejects_invalid_analysis_declarations(manifest, invalid):
    panel = manifest["ui"]["panels"][0]
    method = manifest["ui"]["rpc_methods"][0]
    if invalid == "initial":
        panel["initial_method"] = "analyze"
    elif invalid == "undeclared":
        method["name"] = "other"
    elif invalid == "wrong_kind":
        method.update(output_kind="ui_view", timeout_ms=5000)
        del method["analysis_protocol"]
    elif invalid == "capability":
        panel["sandbox"]["required_capabilities"].remove("overlay.heatmap_2d")
    else:
        method["timeout_ms"] = 30_001
    with pytest.raises(ValueError):
        validate_manifest_dict(manifest)


def _envelope():
    return {
        "protocol": ui.PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL,
        "panel_id": "lens",
        "context": "review:image",
        "method": "analyze",
        "task_id": "11111111-1111-4111-8111-111111111111",
        "image": {"url": "https://media.example/image", "width": 400, "height": 200, "version": "img:1"},
        "model_id": "detect",
        "target": {"label": "cat"},
        "params": {"layer": 1},
    }


def _heatmap(payload, **overrides):
    from yoao_plugin_sdk.image_analysis import heatmap_2d_result, heatmap_transform

    return heatmap_2d_result(**{
        "task_id": payload["task_id"],
        "model_id": payload["model_id"],
        "image_version": payload["image"]["version"],
        "target": payload["target"],
        "width": 1,
        "height": 1,
        "values": [0.25],
        "transform": heatmap_transform(
            source_width=400, source_height=200, input_width=200, input_height=100,
            scale_x=0.5, scale_y=0.5,
        ),
        **overrides,
    })


def _lifecycle(**options):
    pool = runtime.ManagedLruPool(1, runtime.BuildArtifact, str, lambda: None, device_of=lambda _: "cpu")
    return runtime.ManagedGpuLifecycle(pool, **options)


def _client(tmp_path, lifecycle, handler):
    token = tmp_path / "token"
    token.write_text(TOKEN)
    app = FastAPI()
    install_plugin_service(app, lambda: lifecycle, environ={"YOAO_PLUGIN_TOKEN_FILE": str(token)})
    runtime.register_plugin_rpc_handlers(
        app, {"inspect": lambda _: ui_view([markdown("Ready")])}, analysis_handlers={"analyze": handler}
    )
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://plugin", headers={"Authorization": f"Bearer {TOKEN}"}
    )


def test_analysis_registration_requires_admission_and_distinct_methods():
    with pytest.raises(ValueError, match="install_plugin_boundary"):
        runtime.register_plugin_rpc_handlers(FastAPI(), {}, analysis_handlers={"analyze": _heatmap})
    for group in ("handlers", "proposal_handlers"):
        with pytest.raises(ValueError, match="cannot also be"):
            runtime.register_plugin_rpc_handlers(
                FastAPI(), analysis_handlers={"analyze": _heatmap},
                **{"handlers": {}, group: {"analyze": _heatmap}},
            )


@pytest.mark.asyncio
async def test_analysis_uses_prediction_admission_and_cannot_run_as_view(tmp_path):
    key = Ed25519PrivateKey.generate()
    lifecycle = _lifecycle(
        verify_keyring={"k": key.public_key()}, evictable_verified=True, allow_legacy_workloads=False,
        expected_registry_id="registry", expected_gpu_resource_id="node/GPU-1", boot_id="boot",
    )

    def sign(scope, jti, generation=None):
        claims = AdmissionTokenClaims(
            scope=scope, backend_registry_id="registry", gpu_resource_id="node/GPU-1", boot_id="boot",
            control_epoch="1", generation=generation, jti=jti, exp=int(time.time()) + 60,
            owner="owner" if scope == AdmissionScope.MODE else None,
            operation="mode" if scope == AdmissionScope.MODE else None,
        )
        return sign_admission_token(claims, private_key=key, kid="k")

    calls = []

    async def analyze(payload):
        assert (await lifecycle.residency()).active_requests == 1
        calls.append(payload)
        return _heatmap(payload)

    try:
        await lifecycle.set_mode(
            LifecycleModeRequest(gate="enforce", control_epoch="1"), token=sign(AdmissionScope.MODE, "mode")
        )
        async with _client(tmp_path, lifecycle, analyze) as client:
            assert (await client.post("/plugin-rpc/inspect", json={})).status_code == 200
            assert (await client.post("/plugin-rpc/analyze", json=_envelope())).status_code == 404
            assert (await client.post(PATH, json=_envelope())).status_code == 403
            headers = {GPU_GENERATION_HEADER: "1"}
            assert (await client.post(PATH, json=_envelope(), headers=headers)).status_code == 403
            headers[GPU_ADMISSION_TOKEN_HEADER] = sign(AdmissionScope.WARMUP, "warm", "1")
            assert (await client.post(PATH, json=_envelope(), headers=headers)).status_code == 403
            headers[GPU_ADMISSION_TOKEN_HEADER] = sign(AdmissionScope.PREDICT, "work", "1")
            response = await client.post(PATH, json=_envelope(), headers=headers)
            assert response.status_code == 200
            assert response.json() == _heatmap(_envelope())
            assert (await lifecycle.residency()).active_requests == 0
            assert (await client.post(PATH, json=_envelope(), headers=headers)).status_code == 403
            assert calls == [_envelope()]
    finally:
        await lifecycle.shutdown()


@pytest.mark.asyncio
async def test_analysis_request_and_result_bindings_survive_handler_mutation(tmp_path):
    lifecycle = _lifecycle(verify_keyring={})
    calls = []

    def analyze(payload):
        calls.append(payload)
        return _heatmap(payload)

    try:
        async with _client(tmp_path, lifecycle, analyze) as client:
            for field, invalid in (("context", "review:video"), ("method", "view"), ("image", {}), ("target", [])):
                response = await client.post(PATH, json={**_envelope(), field: invalid})
                assert response.status_code == 422
            assert calls == []

        def mutate(payload):
            payload["target"]["label"] = "dog"
            return _heatmap(payload)

        async with _client(tmp_path, lifecycle, mutate) as client:
            assert (await client.post(PATH, json=_envelope())).status_code == 502
        wrong_source = _heatmap(_envelope())["heatmap"]["transform"]
        wrong_source["source_width"] = 401
        for key, value in (
            ("task_id", "22222222-2222-4222-8222-222222222222"),
            ("model_id", "other"),
            ("image_version", "img:2"),
            ("transform", wrong_source),
        ):
            async with _client(tmp_path, lifecycle, lambda body: _heatmap(body, **{key: value})) as client:
                assert (await client.post(PATH, json=_envelope())).status_code == 502
        assert (await lifecycle.residency()).active_requests == 0
    finally:
        await lifecycle.shutdown()


@pytest.mark.parametrize("encoding", ["float_list", "float32_le_b64"])
@pytest.mark.parametrize("invalid", [True, "0.25", -1.0, float("nan"), float("inf")])
def test_author_rejects_invalid_values_before_serializing(encoding, invalid):
    with pytest.raises(ValueError):
        _heatmap(_envelope(), encoding=encoding, values=[invalid])


def test_compact_encoding_checks_values_before_and_after_float32_rounding():
    with pytest.raises(ValueError):
        _heatmap(_envelope(), encoding="float32_le_b64", values=[500000.001], value_range=(0, 500000))
    with pytest.raises(ValueError):
        _heatmap(_envelope(), encoding="float32_le_b64", values=[500000.02], value_range=(0, 500000.02))


@pytest.mark.asyncio
async def test_heatmap_exact_utf8_byte_limit_and_compact_encoding(tmp_path):
    payload = _envelope()
    # Each 0.125 costs six bytes including its comma. Replace enough with
    # 0.25 (one byte shorter) to fit the UTF-8 envelope and both 3-digit axes.
    one = _heatmap(payload, values=[0.125], summary="谱")
    size = len(json.dumps(one, ensure_ascii=False, separators=(",", ":")).encode())
    count = 512 * 512
    limit = 1_572_864
    excess = size + 4 + (count - 1) * 6 - limit
    values = [0.25] * excess + [0.125] * (count - excess)
    grid = {"width": 512, "height": 512, "values": values}
    result = _heatmap(payload, summary="谱", **grid)
    with pytest.raises(ValueError, match="1572864"):
        _heatmap(payload, summary="谱!", **grid)
    lifecycle = _lifecycle(verify_keyring={})
    try:
        async with _client(tmp_path, lifecycle, lambda _: result) as client:
            response = await client.post(PATH, json=payload)
            assert response.status_code == 200
            assert len(response.content) == limit
            result["summary"] += "!"
            assert (await client.post(PATH, json=payload)).status_code == 502
            result = _heatmap(payload, encoding="float32_le_b64", summary="谱!", **grid)
            response = await client.post(PATH, json=payload)
            assert response.status_code == 200
            assert len(response.content) < limit
            parsed = ui.PluginImageAnalysisResultV1.model_validate(response.json())
            assert parsed.heatmap.decode_values() == tuple(values)
    finally:
        await lifecycle.shutdown()

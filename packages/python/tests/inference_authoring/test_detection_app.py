import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from yoao_plugin_sdk import __version__
from yoao_plugin_sdk.inference.authoring import Detection, DetectionConfig, create_detection_app


TOKEN = "a" * 32


class Model:
    classes = ["cat", "dog"]

    def __init__(self):
        self.closed = False

    def predict(self, image, parameters):
        detections = [Detection(1, 2, 5, 8, 0, 0.9), Detection(5, 0, 10, 4, 1, 0.4)]
        selected = parameters.get("classes")
        return [
            item
            for item in detections
            if selected is None or item.class_index in selected
        ]

    def close(self):
        self.closed = True


class Provider:
    def __init__(self):
        self.models = []

    def load(self, model_id, device, config):
        assert model_id == "t"
        assert device == "cpu"
        model = Model()
        self.models.append(model)
        return model


def image_url():
    output = io.BytesIO()
    Image.new("RGB", (10, 10)).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode()


def test_detection_protocol_and_cleanup():
    provider = Provider()
    app = create_detection_app(
        provider,
        DetectionConfig(
             device="cpu", catalog={"t": {}}, default_model="t"
        ),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/setup").status_code in (401, 403)
        client.headers["Authorization"] = "Bearer " + TOKEN
        setup = client.get("/setup").json()
        assert setup["models"][0]["supported_inputs"] == ["full_image", "crop"]
        model = setup["models"][0]
        params = model["params"]["properties"]
        assert params["conf"]["default"] == 0.25
        assert params["iou"]["default"] == 0.7
        assert params["max_det"]["maximum"] == 1000
        if not __version__.startswith("0.3."):
            assert params["conf"]["x-platform-role"] == "confidence"
            assert params["iou"]["x-ui-widget"] == "slider"
        assert model["default_variants"]["size"] == model["supported_variants"][1]["variants"][0]["value"]
        response = client.post(
            "/predict",
            json={
                "tasks": [{"id": 7, "file_path": image_url()}],
                "context": {"task": "detect"},
            },
        )
        assert response.status_code == 200
        result = response.json()["results"][0]
        assert result["task"] == 7
        assert [r["native_class_index"] for r in result["result"]] == [0, 1]
        assert result["result"][0]["value"]["x"] == 10
        assert result["result"][0]["value"]["width"] == 40
        assert (
            client.post(
                "/predict",
                json={
                    "tasks": [{"id": 7, "file_path": image_url()}],
                    "context": {"params": {"conf": 2}},
                },
            ).status_code
            == 422
        )
        assert client.post("/unload").json()["unloaded"] == 1
        assert provider.models[0].closed


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_unbound_setup_matches_health_without_managed_claims(device):
    app = create_detection_app(
        Provider(),
        DetectionConfig(
            device=device,
            physical_gpu_uuid="GPU-123" if device != "cpu" else None,
            allow_legacy_workloads=device != "cpu",
            catalog={"t": {}},
            default_model="t",
            pool_capacity=2,
            plugin_identity={"plugin_id": "demo.detector", "version": "1.2"},
            versions={"python": "3.11.13"},
            runtime_info=lambda: {"precision": "fp32"},
        ),
    )
    with TestClient(app, headers={"Authorization": "Bearer " + TOKEN}) as client:
        setup = client.get("/setup").json()
        health = client.get("/health").json()
        assert setup["pool_topology"] == health["pool_topology"] == {"models": {"cap": 2}}
        assert health["compute"]["configured_device"] == device
        assert health["compute"]["cpu_fallback_supported"] is False
        assert health["residency"]["boot_id"]
        assert health["residency"].get("control_epoch") is None
        assert setup["plugin_identity"] == {"plugin_id": "demo.detector", "version": "1.2"}
        assert setup["runtime_info"] == {
            "device": "cpu" if device == "cpu" else "cuda",
            "runtime_versions": {"python": "3.11.13"},
            "precision": "fp32",
        }
        assert not {
            "registry_id", "physical_gpu_uuid", "gpu_resource_id",
            "terminal_lifecycle", "managed_lifecycle",
        }.intersection(setup)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_managed_setup_always_exposes_runtime_info_device(device):
    from uuid import uuid4
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    registry_id = str(uuid4())
    is_gpu = device != "cpu"
    key = Ed25519PrivateKey.generate()
    app = create_detection_app(
        Provider(),
        DetectionConfig(
            device=device,
            physical_gpu_uuid="GPU-123" if is_gpu else None,
            catalog={"t": {}},
            default_model="t",
            plugin_identity={"plugin_id": "demo.detector", "version": "1.2"},
            versions={"python": "3.12.0"},
            expected_registry_id=registry_id,
            expected_gpu_resource_id="local/GPU-123" if is_gpu else None,
            verify_keyring={"local": key.public_key()} if is_gpu else {},
            runtime_info=lambda: {"precision": "fp32"},
        ),
    )
    with TestClient(app, headers={"Authorization": "Bearer " + TOKEN}) as client:
        setup = client.get("/setup").json()
        assert setup["registry_id"] == registry_id
        assert setup["plugin_identity"] == {"plugin_id": "demo.detector", "version": "1.2"}
        assert setup["runtime_info"] == {
            "device": "cuda" if is_gpu else "cpu",
            "runtime_versions": {"python": "3.12.0"},
            "precision": "fp32",
        }


@pytest.mark.parametrize("bound", [False, True])
def test_direct_boot_header_fences_supervised_loopback_before_loading(monkeypatch, bound):
    from uuid import uuid4

    monkeypatch.delenv("YOAO_PLUGIN_TOKEN_FILE")
    monkeypatch.setenv("YOAO_PLUGIN_EXECUTION_MODE", "uv_venv")
    monkeypatch.setenv("YOAO_PLUGIN_INSTALLATION_ID", str(uuid4()))
    monkeypatch.setenv("YOAO_PLUGIN_HOST", "127.0.0.1")
    provider = Provider()
    config = DetectionConfig(
        device="cpu", catalog={"t": {}}, default_model="t",
        expected_registry_id=str(uuid4()) if bound else None,
    )
    app = create_detection_app(provider, config, bind_host="127.0.0.1")
    with TestClient(app) as client:
        boot = client.get("/health").json()["residency"]["boot_id"]
        header = ("X-YOAO-Direct-Boot-ID", boot)
        body = {"tasks": [{"id": 7, "file_path": image_url()}], "context": {}}
        assert client.post("/predict", headers=[header, header], json=body).status_code == 409
        assert not provider.models
        response = client.post("/predict", headers=[header], json=body)
        if bound:
            assert response.status_code == 409
            assert not provider.models
        else:
            assert response.status_code == 200
            assert response.json()["results"][0]["task"] == 7


def test_unbound_detection_cannot_ignore_explicit_registry(monkeypatch):
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", "12345678-1234-4234-8234-123456789abc")
    config = DetectionConfig(device="cpu", catalog={"t": {}}, default_model="t")
    with pytest.raises(RuntimeError):
        create_detection_app(Provider(), config)


def test_class_filter_applies_to_emitted_detections():
    app = create_detection_app(
        Provider(),
        DetectionConfig(
             device="cpu", catalog={"t": {}}, default_model="t"
        ),
    )
    with TestClient(app, headers={"Authorization": "Bearer " + TOKEN}) as client:
        body = {
            "tasks": [{"id": 7, "file_path": image_url()}],
            "context": {"classes": [1]},
        }
        response = client.post("/predict", json=body)
        assert response.status_code == 200
        assert [
            item["native_class_index"]
            for item in response.json()["results"][0]["result"]
        ] == [1]
        for invalid in ([True], ["1"], [-1], [2], [], None, "1"):
            body["context"]["classes"] = invalid
            assert client.post("/predict", json=body).status_code == 422
        body["context"] = {"params": {"classes": [1]}}
        assert client.post("/predict", json=body).status_code == 422


def test_reject_local_file_and_unapproved_host():
    from yoao_plugin_sdk.inference.authoring.image import fetch_image

    with pytest.raises(ValueError):
        fetch_image("/etc/passwd", [])
    with pytest.raises(ValueError):
        fetch_image("http://127.0.0.1/internal", [])


def test_reject_invalid_detection_instead_of_returning_empty_success():
    from yoao_plugin_sdk.inference.authoring.conversion import rectangles

    with pytest.raises(ValueError):
        rectangles([Detection(1, 0, 11, 2, 0, 0.5)], ["cat"], 10, 10)
    assert rectangles([], ["cat"], 10, 10) == []


def test_boxes_touching_image_edges_stay_inside_percentage_bounds():
    from yoao_plugin_sdk.inference.authoring.conversion import rectangles

    value = rectangles(
        [Detection(669.6178588867188, 669.6178588867188, 810, 810, 0, 0.9)],
        ["person"],
        810,
        810,
    )[0]["value"]
    assert value["width"] <= 100 - value["x"]
    assert value["height"] <= 100 - value["y"]
    assert value["x"] + value["width"] == 100
    assert value["y"] + value["height"] == 100


def test_detection_config_discriminates_deployment_modes_and_blocks_deadlocks():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from yoao_plugin_sdk.inference.authoring import (
        CpuStandaloneMode,
        GpuLocalDevMode,
        GpuManagedMode,
    )

    cpu_cfg = DetectionConfig(
         device="cpu", catalog={"t": {}}, default_model="t"
    )
    assert isinstance(cpu_cfg.deployment_mode, CpuStandaloneMode)

    dev_gpu_cfg = DetectionConfig(
        device="cuda:0",
        physical_gpu_uuid="GPU-123",
        catalog={"t": {}},
        default_model="t",
        allow_legacy_workloads=True,
    )
    assert isinstance(dev_gpu_cfg.deployment_mode, GpuLocalDevMode)

    key = Ed25519PrivateKey.generate()
    managed_gpu_cfg = DetectionConfig(
        device="cuda:0",
        physical_gpu_uuid="GPU-123",
        catalog={"t": {}},
        default_model="t",
        expected_registry_id="reg-1",
        expected_gpu_resource_id="res-1",
        verify_keyring={"k1": key.public_key()},
    )
    assert isinstance(managed_gpu_cfg.deployment_mode, GpuManagedMode)

    # Deadlocked CUDA config: neither keyring nor allow_legacy_workloads.
    with pytest.raises(ValueError, match="allow_legacy_workloads"):
        DetectionConfig(
            device="cuda:0",
            physical_gpu_uuid="GPU-123",
            catalog={"t": {}},
            default_model="t",
            allow_legacy_workloads=False,
            verify_keyring={},
        )

    # CPU cannot bind GPU resource ID or admission keyring.
    with pytest.raises(ValueError, match="GPU resource"):
        DetectionConfig(
            device="cpu",
            catalog={"t": {}},
            default_model="t",
            expected_gpu_resource_id="res-1",
        )
    with pytest.raises(ValueError, match="CPU deployment"):
        DetectionConfig(
            device="cpu",
            catalog={"t": {}},
            default_model="t",
            expected_registry_id="reg-1",
            expected_gpu_resource_id="res-1",
            verify_keyring={"k1": key.public_key()},
        )


def test_malformed_body_returns_422_without_consuming_jti():
    from uuid import uuid4
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from yoao_plugin_sdk.inference.authoring.qualification import _sign
    from yoao.contracts.protocol_v2.lifecycle import (
        AdmissionScope,
        GPU_ADMISSION_TOKEN_HEADER,
        GPU_GENERATION_HEADER,
    )

    class GpuProvider:
        def load(self, model_id, device, config):
            return Model()

    registry, resource = str(uuid4()), "local/GPU-123"
    key = Ed25519PrivateKey.generate()
    config = DetectionConfig(
        device="cuda:0",
        physical_gpu_uuid="GPU-123",
        catalog={"t": {}},
        default_model="t",
        expected_registry_id=registry,
        expected_gpu_resource_id=resource,
        verify_keyring={"local": key.public_key()},
        evictable_verified=True,
    )
    with TestClient(
        create_detection_app(GpuProvider(), config),
        headers={"Authorization": "Bearer " + TOKEN},
    ) as client:
        boot = client.get("/health").json()["residency"]["boot_id"]
        mode_token = _sign(key, boot, registry, resource, AdmissionScope.MODE)
        # Malformed JSON on /lifecycle/mode -> 422 and JTI is NOT consumed.
        assert (
            client.post(
                "/lifecycle/mode",
                headers={
                    GPU_ADMISSION_TOKEN_HEADER: mode_token,
                    "Content-Type": "application/json",
                },
                content=b"{not-json",
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/lifecycle/mode",
                headers={GPU_ADMISSION_TOKEN_HEADER: mode_token},
                json={"gate": "enforce", "control_epoch": "2"},
            ).status_code
            == 200
        )

        # Malformed JSON / invalid schema on /predict -> 422 and JTI is NOT consumed.
        pred_token = _sign(
            key, boot, registry, resource, AdmissionScope.PREDICT, generation="1"
        )
        pred_headers = {
            GPU_GENERATION_HEADER: "1",
            GPU_ADMISSION_TOKEN_HEADER: pred_token,
        }
        assert (
            client.post(
                "/predict",
                headers={**pred_headers, "Content-Type": "application/json"},
                content=b"{broken",
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/predict",
                headers=pred_headers,
                json={"tasks": [], "context": {}},
            ).status_code
            == 422
        )
        # Same JTI still succeeds on a structurally valid request.
        valid_resp = client.post(
            "/predict",
            headers=pred_headers,
            json={
                "tasks": [{"id": 1, "file_path": image_url()}],
                "context": {"task": "detect"},
            },
        )
        assert valid_resp.status_code == 200


def test_batch_predict_borrows_model_once_without_jitter():
    app = create_detection_app(
        Provider(),
        DetectionConfig(
             device="cpu", catalog={"t": {}}, default_model="t"
        ),
    )
    with TestClient(app, headers={"Authorization": "Bearer " + TOKEN}) as client:
        assert client.post("/warmup", json={"task": "detect"}).status_code == 200
        response = client.post(
            "/predict",
            json={
                "tasks": [
                    {"id": 1, "file_path": image_url()},
                    {"id": 2, "file_path": image_url()},
                    {"id": 3, "file_path": image_url()},
                ],
                "context": {"task": "detect"},
            },
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert [r["task"] for r in results] == [1, 2, 3]
        # Model was already warm; a single borrow produces hit_count == 1 (not 3).
        health = client.get("/health").json()
        assert health["pool"]["loaded_keys"][0]["hit_count"] == 1


def test_pool_busy_and_build_timeout_map_to_503_and_504(monkeypatch):
    import asyncio
    from yoao_plugin_sdk.inference.runtime.managed_pool import (
        ManagedBuildTimeout,
        ManagedLruPool,
        ManagedPoolBusyError,
    )

    cfg = DetectionConfig(
         device="cpu", catalog={"t": {}}, default_model="t"
    )

    async def _busy(_self, _key):
        raise ManagedPoolBusyError("all models slots are active")

    monkeypatch.setattr(ManagedLruPool, "warmup", _busy)
    with TestClient(
        create_detection_app(Provider(), cfg),
        headers={"Authorization": "Bearer " + TOKEN},
    ) as client:
        resp = client.post("/warmup", json={"task": "detect"})
        assert resp.status_code == 503

    async def _timeout(_self, _key):
        done_task = asyncio.create_task(asyncio.sleep(0))
        await done_task
        raise ManagedBuildTimeout("models build timeout", builder=done_task)

    monkeypatch.setattr(ManagedLruPool, "warmup", _timeout)
    with TestClient(
        create_detection_app(Provider(), cfg),
        headers={"Authorization": "Bearer " + TOKEN},
    ) as client:
        resp = client.post("/warmup", json={"task": "detect"})
        assert resp.status_code == 504

import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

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
            token=TOKEN, device="cpu", catalog={"t": {}}, default_model="t"
        ),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/setup").status_code in (401, 403)
        client.headers["Authorization"] = "Bearer " + TOKEN
        setup = client.get("/setup").json()
        assert setup["models"][0]["supported_inputs"] == ["full_image", "crop"]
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


def test_reported_pool_topology_uses_configured_capacity():
    app = create_detection_app(
        Provider(),
        DetectionConfig(
            token=TOKEN,
            device="cpu",
            catalog={"t": {}},
            default_model="t",
            pool_capacity=2,
        ),
    )
    with TestClient(app, headers={"Authorization": "Bearer " + TOKEN}) as client:
        assert client.get("/setup").json()["pool_topology"] == {"models": {"cap": 2}}
        assert client.get("/health").json()["pool_topology"] == {"models": {"cap": 2}}


def test_class_filter_applies_to_emitted_detections():
    app = create_detection_app(
        Provider(),
        DetectionConfig(
            token=TOKEN, device="cpu", catalog={"t": {}}, default_model="t"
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
        token=TOKEN, device="cpu", catalog={"t": {}}, default_model="t"
    )
    assert isinstance(cpu_cfg.deployment_mode, CpuStandaloneMode)

    dev_gpu_cfg = DetectionConfig(
        token=TOKEN,
        device="cuda:0",
        physical_gpu_uuid="GPU-123",
        catalog={"t": {}},
        default_model="t",
        allow_legacy_workloads=True,
    )
    assert isinstance(dev_gpu_cfg.deployment_mode, GpuLocalDevMode)

    key = Ed25519PrivateKey.generate()
    managed_gpu_cfg = DetectionConfig(
        token=TOKEN,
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
            token=TOKEN,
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
            token=TOKEN,
            device="cpu",
            catalog={"t": {}},
            default_model="t",
            expected_gpu_resource_id="res-1",
        )
    with pytest.raises(ValueError, match="CPU deployment"):
        DetectionConfig(
            token=TOKEN,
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
    from yoao_protocol_v2.lifecycle import (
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
        token=TOKEN,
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
            token=TOKEN, device="cpu", catalog={"t": {}}, default_model="t"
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
        token=TOKEN, device="cpu", catalog={"t": {}}, default_model="t"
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

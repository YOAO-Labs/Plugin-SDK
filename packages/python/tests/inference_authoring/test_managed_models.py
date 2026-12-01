import asyncio
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from yoao_plugin_sdk.inference.authoring import DetectionConfig, create_detection_app
from .test_detection_app import Model, TOKEN, image_url

VERSION = "7c5fba75-1432-458d-b874-111111111111"
IDENTITY = {"model_version_id": VERSION, "sha256": "a" * 64, "classes_digest": "b" * 64}
RUNTIME = {"qualification": {"device": "cpu"}, "revision": 1}


class Install(BaseModel):
    model_version_id: str


class Store:
    def receipt(self, version_id):
        assert version_id == VERSION
        return dict(IDENTITY)
    def resolve(self, version_id, sha256):
        assert (version_id, sha256) == (VERSION, "a" * 64)
        return Path("/controlled/checkpoint"), self.receipt(version_id)
    async def install(self, request):
        return self.receipt(request.model_version_id)


class Provider:
    def load(self, model_id, device, config):
        assert model_id == "trained:" + VERSION
        assert config["path"] == Path("/controlled/checkpoint")
        return Model()


def test_managed_reference_is_pinned_and_returned():
    config = DetectionConfig(token=TOKEN, device="cpu", catalog={"t": {}}, default_model="t",
                             managed_store=Store(), runtime_receipt=lambda receipt: {**receipt, "inference_runtime": RUNTIME},
                             install_request_model=Install,
                             managed_model_compatibility=[{"framework": "libreyolo", "format": "native", "runtime_device": "cpu"}])
    with TestClient(create_detection_app(Provider(), config), headers={"Authorization": "Bearer " + TOKEN}) as client:
        body = {"tasks": [{"id": "crop", "file_path": image_url()}], "context": {"model_id": "trained:" + VERSION,
                "frozen_model_ref": {**IDENTITY, "inference_runtime": RUNTIME}, "model_variants": {}}}
        response = client.post("/predict", json=body)
        assert response.status_code == 200
        meta = response.json()["results"][0]["meta"]
        assert meta == {"trained_model": IDENTITY, "inference_runtime": RUNTIME}
        del body["context"]["frozen_model_ref"]["inference_runtime"]
        assert client.post("/predict", json=body).status_code == 200
        body["context"]["frozen_model_ref"]["inference_runtime"] = {"qualification": {"device": "cuda"}, "revision": 1}
        assert client.post("/predict", json=body).status_code == 409
        body["context"]["frozen_model_ref"]["inference_runtime"] = RUNTIME
        body["context"]["model_variants"] = {"size": "t"}
        assert client.post("/predict", json=body).status_code == 422


def test_bad_managed_reference_in_preflight_returns_409_without_poisoning_pool():
    """SDK-ISM-05: resolve/receipt mismatch in preflight never poisons the model pool."""

    class CorruptResolveStore(Store):
        def resolve(self, version_id, sha256):
            raise ValueError("installed model weights corrupted")

    class MixedProvider:
        def load(self, model_id, device, config):
            return Model()

    config = DetectionConfig(
        token=TOKEN,
        device="cpu",
        catalog={"t": {}},
        default_model="t",
        managed_store=CorruptResolveStore(),
        runtime_receipt=lambda receipt: {**receipt, "inference_runtime": RUNTIME},
        install_request_model=Install,
    )
    with TestClient(
        create_detection_app(MixedProvider(), config),
        headers={"Authorization": "Bearer " + TOKEN},
    ) as client:
        bad_body = {
            "tasks": [{"id": "bad", "file_path": image_url()}],
            "context": {
                "model_id": "trained:" + VERSION,
                "frozen_model_ref": {**IDENTITY, "inference_runtime": RUNTIME},
                "model_variants": {},
            },
        }
        assert client.post("/predict", json=bad_body).status_code == 409

        health = client.get("/health").json()
        assert health["pool"]["cleanup_failed"] is False
        assert health["residency"]["state"] != "unknown"

        builtin_body = {
            "tasks": [{"id": "ok", "file_path": image_url()}],
            "context": {"task": "detect"},
        }
        assert client.post("/predict", json=builtin_body).status_code == 200


@pytest.mark.asyncio
async def test_managed_model_install_is_fenced_after_and_tracked_during_terminal_drain():
    """SDK-ISM-05: POST /managed-models tracks in-flight writes and is rejected after terminal drain."""
    entered = asyncio.Event()
    release = asyncio.Event()
    install_calls = 0

    class BlockingStore(Store):
        async def install(self, request):
            nonlocal install_calls
            install_calls += 1
            entered.set()
            await release.wait()
            return self.receipt(request.model_version_id)

    class MixedProvider:
        def load(self, model_id, device, config):
            return Model()

    registry = str(uuid4())
    config = DetectionConfig(
        token=TOKEN,
        device="cpu",
        catalog={"t": {}},
        default_model="t",
        expected_registry_id=registry,
        managed_store=BlockingStore(),
        runtime_receipt=lambda receipt: {**receipt, "inference_runtime": RUNTIME},
        install_request_model=Install,
    )
    app = create_detection_app(MixedProvider(), config)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://plugin",
            headers={"Authorization": "Bearer " + TOKEN},
        ) as client:
            boot = (await client.get("/health")).json()["residency"]["boot_id"]
            in_flight = asyncio.create_task(
                client.post("/managed-models", json={"model_version_id": VERSION})
            )
            await asyncio.wait_for(entered.wait(), timeout=2)

            stop = asyncio.create_task(
                client.post(
                    "/lifecycle/terminal-drain",
                    json={
                        "registry_id": registry,
                        "boot_id": boot,
                        "operation_id": "stop-install",
                    },
                )
            )
            await asyncio.sleep(0.03)
            # Terminal drain must wait for the in-flight install to finish.
            assert not stop.done()

            # A new install after terminal drain started is immediately rejected.
            rejected = await client.post(
                "/managed-models", json={"model_version_id": VERSION}
            )
            assert rejected.status_code >= 400
            assert install_calls == 1

            release.set()
            assert (await asyncio.wait_for(in_flight, timeout=2)).status_code == 200
            assert (await asyncio.wait_for(stop, timeout=2)).json()["unloaded"] is True

            # After terminal drain completes, POST /managed-models remains permanently rejected.
            after = await client.post(
                "/managed-models", json={"model_version_id": VERSION}
            )
            assert after.status_code >= 400
            assert install_calls == 1

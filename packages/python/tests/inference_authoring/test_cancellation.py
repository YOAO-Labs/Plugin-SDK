import asyncio
import threading

import httpx
import pytest

from yoao_plugin_sdk.inference.authoring import DetectionConfig, create_detection_app
from .test_detection_app import Model, TOKEN, image_url


@pytest.mark.asyncio
async def test_cancelled_request_retains_model_until_native_predict_exits():
    entered = threading.Event()
    release = threading.Event()

    class BlockingModel(Model):
        def predict(self, image, parameters):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test did not release prediction")
            return super().predict(image, parameters)

    model = BlockingModel()
    class Provider:
        def load(self, model_id, device, config):
            return model

    app = create_detection_app(Provider(), DetectionConfig(token=TOKEN, device="cpu", catalog={"t": {}}, default_model="t"))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://plugin", headers={"Authorization": "Bearer " + TOKEN}) as client:
            request = asyncio.create_task(client.post("/predict", json={"tasks": [{"id": 1, "file_path": image_url()}], "context": {}}))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                request.cancel()
                assert (await client.post("/unload")).json()["unloaded"] == 0
                assert not model.closed
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await request
            assert (await client.post("/unload")).json()["unloaded"] == 1
            assert model.closed


@pytest.mark.asyncio
async def test_fetch_image_and_managed_receipt_threads_tracked_during_terminal_drain(
    monkeypatch,
):
    """SDK-ISM-05: fetch_image and managed_store.receipt threads keep WorkloadOperation active."""
    from uuid import uuid4
    from pydantic import BaseModel
    from PIL import Image
    import yoao_plugin_sdk.inference.authoring.app as authoring_app

    receipt_entered = threading.Event()
    receipt_release = threading.Event()
    version = "7c5fba75-1432-458d-b874-111111111111"
    identity = {"model_version_id": version, "sha256": "a" * 64, "classes_digest": "b" * 64}
    runtime = {"qualification": {"device": "cpu"}, "revision": 1}

    class Install(BaseModel):
        model_version_id: str

    class BlockingReceiptStore:
        def receipt(self, version_id):
            receipt_entered.set()
            assert receipt_release.wait(5)
            return dict(identity)

        def resolve(self, version_id, sha256):
            from pathlib import Path
            return Path("/controlled/checkpoint"), dict(identity)

        async def install(self, request):
            return dict(identity)

    class Provider:
        def load(self, model_id, device, config):
            return Model()

    registry = str(uuid4())
    config = DetectionConfig(
        token=TOKEN,
        device="cpu",
        catalog={"t": {}},
        default_model="t",
        expected_registry_id=registry,
        managed_store=BlockingReceiptStore(),
        runtime_receipt=lambda r: {**r, "inference_runtime": runtime},
        install_request_model=Install,
    )
    app = create_detection_app(Provider(), config)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://plugin",
            headers={"Authorization": "Bearer " + TOKEN},
        ) as client:
            boot = (await client.get("/health")).json()["residency"]["boot_id"]
            req = asyncio.create_task(
                client.post(
                    "/warmup",
                    json={
                        "model_id": "trained:" + version,
                        "frozen_model_ref": {**identity, "inference_runtime": runtime},
                        "model_variants": {},
                    },
                )
            )
            assert await asyncio.to_thread(receipt_entered.wait, 5)
            stop = asyncio.create_task(
                client.post(
                    "/lifecycle/terminal-drain",
                    json={"registry_id": registry, "boot_id": boot, "operation_id": "stop-receipt"},
                )
            )
            await asyncio.sleep(0.05)
            assert not stop.done()
            receipt_release.set()
            assert (await asyncio.wait_for(req, timeout=5)).status_code == 200
            assert (await asyncio.wait_for(stop, timeout=5)).json()["unloaded"] is True

    # Also verify fetch_image thread is tracked during terminal drain.
    fetch_entered = threading.Event()
    fetch_release = threading.Event()

    def _blocking_fetch(_path, _hosts):
        fetch_entered.set()
        assert fetch_release.wait(5)
        return Image.new("RGB", (10, 10))

    monkeypatch.setattr(authoring_app, "fetch_image", _blocking_fetch)
    registry2 = str(uuid4())
    app2 = create_detection_app(
        Provider(),
        DetectionConfig(
            token=TOKEN,
            device="cpu",
            catalog={"t": {}},
            default_model="t",
            expected_registry_id=registry2,
        ),
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2),
            base_url="http://plugin",
            headers={"Authorization": "Bearer " + TOKEN},
        ) as client:
            boot = (await client.get("/health")).json()["residency"]["boot_id"]
            req = asyncio.create_task(
                client.post(
                    "/predict",
                    json={"tasks": [{"id": 1, "file_path": image_url()}], "context": {}},
                )
            )
            assert await asyncio.to_thread(fetch_entered.wait, 5)
            stop = asyncio.create_task(
                client.post(
                    "/lifecycle/terminal-drain",
                    json={"registry_id": registry2, "boot_id": boot, "operation_id": "stop-fetch"},
                )
            )
            await asyncio.sleep(0.05)
            assert not stop.done()
            fetch_release.set()
            assert (await asyncio.wait_for(req, timeout=5)).status_code == 200
            assert (await asyncio.wait_for(stop, timeout=5)).json()["unloaded"] is True

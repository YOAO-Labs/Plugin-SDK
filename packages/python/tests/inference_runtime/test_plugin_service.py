from __future__ import annotations

import asyncio
import base64
from contextvars import ContextVar
from threading import Event
from uuid import uuid4

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from yoao.contracts.protocol_v2.routing import (
    ROUTE_CONTROL_PATH,
    ROUTE_CONTROL_PROTOCOL,
    ROUTE_STATUS_PATH,
)

from yoao_plugin_sdk.inference import runtime
from yoao_plugin_sdk.inference.runtime.plugin_service import (
    install_plugin_service,
    is_loopback_host,
    load_plugin_token,
    plugin_lifecycle_options,
    plugin_setup_fields,
    register_plugin_rpc_handlers,
)
from yoao_plugin_sdk.ui_view import markdown, ui_view

_CLEAN_ENV_KEYS = (
    "YOAO_PLUGIN_TOKEN_FILE",
    "YOAO_PLUGIN_HOST",
    "YOAO_PLUGIN_EXECUTION_MODE",
    "YOAO_PLUGIN_INSTALLATION_ID",
    "YOAO_PLUGIN_DEVICE",
    "YOAO_PLUGIN_REGISTRY_ID",
    "YOAO_PLUGIN_GPU_RESOURCE_ID",
    "YOAO_PLUGIN_GPU_UUID",
    "ROUTE_REGISTRY_ID",
    "ROUTE_CONTROL_TOKEN",
    "ROUTE_CONTROL_TOKEN_FILE",
    "YOAO_PLUGIN_AUTH_TOKEN_FILE",
    "AAP_PLUGIN_TOKEN_FILE",
    "AAP_PLUGIN_DEVICE",
    "AAP_PLUGIN_REGISTRY_ID",
    "AAP_ROUTE_REGISTRY_ID",
    "AAP_ROUTE_CONTROL_TOKEN_FILE",
    "AAP_ROUTE_CONTROL_TOKEN",
    "AAP_ROUTE_ALLOW_LEGACY_EXECUTION",
    "AAP_PLUGIN_GPU_RESOURCE_ID",
    "AAP_PLUGIN_GPU_UUID",
    "YOLO_MANAGED_MODELS_TOKEN",
    "AAP_BACKEND_AUTH_TOKEN",
    "BACKEND_AUTH_DIR",
    "AAP_BACKEND_AUTH_DIR",
)


def _clear_plugin_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in _CLEAN_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def _sample_app() -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/setup")
    def setup():
        return {"service": "plugin"}

    @app.post("/predict")
    def predict():
        return {"results": []}

    @app.post("/control/ping")
    def control_ping():
        return {"ok": True}

    return app


@pytest.mark.parametrize("returns_awaitable", [False, True])
@pytest.mark.asyncio
async def test_sync_plugin_rpc_does_not_block_another_request(returns_awaitable: bool) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = Event()
    title_prefix = ContextVar("title_prefix", default="")
    title_prefix.set("RPC: ")

    def view(title):
        return ui_view([markdown(title)], title=title)

    async def quick(payload):
        return view(payload["title"])

    def blocking(payload):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5), "Concurrent RPC never completed"
        title = title_prefix.get() + payload["title"]
        return quick({"title": title}) if returns_awaitable else view(title)

    app = FastAPI()
    register_plugin_rpc_handlers(app, {"blocking": blocking, "quick": quick})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        pending = asyncio.create_task(client.post("/plugin-rpc/blocking", json={"title": "Slow"}))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            response = await client.post("/plugin-rpc/quick", json={"title": "Fast"})
            assert response.status_code == 200
            assert response.json()["title"] == "Fast"
            assert not pending.done()
        finally:
            release.set()
            response = await pending

    assert response.status_code == 200
    assert response.json()["title"] == "RPC: Slow"


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "[::1]", "localhost", "LOCALHOST"])
def test_loopback_only_plugin_without_token_file_allows_requests(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    _clear_plugin_env(monkeypatch)
    registry = str(uuid4())
    monkeypatch.setenv("YOAO_PLUGIN_HOST", host)
    monkeypatch.setenv("YOAO_PLUGIN_EXECUTION_MODE", "uv_venv")
    monkeypatch.setenv("YOAO_PLUGIN_INSTALLATION_ID", str(uuid4()))
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cpu")
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", registry)
    monkeypatch.setenv("ROUTE_REGISTRY_ID", registry)

    assert is_loopback_host(host) is True
    assert load_plugin_token() is None
    with pytest.raises(RuntimeError):
        install_plugin_service(_sample_app(), lambda: None, bind_host="0.0.0.0")

    app = _sample_app()
    assert install_plugin_service(app, lambda: None) is True

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/setup").status_code == 200
        assert client.post("/predict").status_code == 200
        assert client.post("/control/ping").status_code == 200


@pytest.mark.parametrize("host", [None, "", "0.0.0.0", "::", "192.168.1.10"])
def test_non_loopback_plugin_without_token_file_fails_closed(
    monkeypatch: pytest.MonkeyPatch, host: str | None
) -> None:
    _clear_plugin_env(monkeypatch)
    if host is not None:
        monkeypatch.setenv("YOAO_PLUGIN_HOST", host)

    assert is_loopback_host(host) is False
    with pytest.raises(RuntimeError, match="YOAO_PLUGIN_TOKEN_FILE"):
        install_plugin_service(_sample_app(), lambda: None)


def test_explicit_token_file_missing_empty_or_invalid_fails_closed_even_on_loopback(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_plugin_env(monkeypatch)
    monkeypatch.setenv("YOAO_PLUGIN_HOST", "127.0.0.1")
    monkeypatch.setenv("YOAO_PLUGIN_EXECUTION_MODE", "uv_venv")
    monkeypatch.setenv("YOAO_PLUGIN_INSTALLATION_ID", str(uuid4()))

    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", "")
    with pytest.raises(RuntimeError, match="YOAO_PLUGIN_TOKEN_FILE"):
        install_plugin_service(_sample_app(), lambda: None)

    missing = tmp_path / "missing-token"
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(missing))
    with pytest.raises(RuntimeError, match="YOAO_PLUGIN_TOKEN_FILE"):
        install_plugin_service(_sample_app(), lambda: None)

    empty = tmp_path / "empty-token"
    empty.write_text("   \n\t ", encoding="utf-8")
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(empty))
    with pytest.raises(RuntimeError, match="YOAO_PLUGIN_TOKEN_FILE"):
        install_plugin_service(_sample_app(), lambda: None)

    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(tmp_path))
    with pytest.raises(RuntimeError, match="YOAO_PLUGIN_TOKEN_FILE"):
        install_plugin_service(_sample_app(), lambda: None)


def test_valid_token_file_keeps_health_public_and_enforces_same_token_everywhere(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_plugin_env(monkeypatch)
    token = "a" * 64
    token_file = tmp_path / "token"
    token_file.write_text(token + "\n", encoding="utf-8")
    registry = "12345678-1234-4234-8234-123456789abc"
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cpu")
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", registry)
    monkeypatch.setenv("ROUTE_REGISTRY_ID", registry)

    app = _sample_app()
    assert install_plugin_service(app, lambda: None) is True

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200

        for method, path in (
            ("GET", "/setup"),
            ("POST", "/predict"),
            ("POST", "/control/ping"),
        ):
            assert client.request(method, path).status_code in (401, 403)
            assert (
                client.request(
                    method, path, headers={"Authorization": "Bearer wrong"}
                ).status_code
                in (401, 403)
            )
            assert (
                client.request(
                    method,
                    path,
                    headers=[
                        ("Authorization", f"Bearer {token}"),
                        ("Authorization", f"Bearer {token}"),
                    ],
                ).status_code
                in (401, 403)
            )

        assert (
            client.get("/setup", headers={"Authorization": f"Bearer {token}"}).status_code
            == 200
        )

        assert client.get(ROUTE_STATUS_PATH).status_code == 401
        assert (
            client.get(
                ROUTE_STATUS_PATH, headers={"Authorization": "Bearer wrong"}
            ).status_code
            == 401
        )
        assert (
            client.get(
                ROUTE_STATUS_PATH, headers={"Authorization": f"Bearer {token}"}
            ).status_code
            == 503
        )

        drain_command = {
            "schema": ROUTE_CONTROL_PROTOCOL,
            "command_id": str(uuid4()),
            "registry_id": registry,
            "authority_epoch": str(uuid4()),
            "retired_epoch": None,
            "challenge": "c" * 64,
            "action": "drain",
            "signing_key": None,
        }
        assert client.post(ROUTE_CONTROL_PATH, json=drain_command).status_code == 401
        assert (
            client.post(
                ROUTE_CONTROL_PATH,
                json=drain_command,
                headers={"Authorization": "Bearer wrong"},
            ).status_code
            == 401
        )
        drained = client.post(
            ROUTE_CONTROL_PATH,
            json=drain_command,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert drained.status_code == 200
        assert drained.json()["phase"] == "drained"

        bind_command = {
            **drain_command,
            "action": "bind",
            "signing_key": base64.urlsafe_b64encode(b"k" * 32).decode().rstrip("="),
        }
        bound = client.post(
            ROUTE_CONTROL_PATH,
            json=bind_command,
            headers={"Authorization": f"Bearer {token}"},
        )
        assert bound.status_code == 200
        assert bound.json()["phase"] == "bound"
        assert (
            client.get(
                ROUTE_STATUS_PATH, headers={"Authorization": f"Bearer {token}"}
            ).status_code
            == 200
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_direct_setup_reports_only_artifact_identity_and_runtime_facts(device):
    fields = runtime.direct_plugin_setup_fields(
        "rapidocr", "0.1.0", {"engines": {"cap": 2}}, {"python": "3.11.13"},
        device=device,
    )
    assert fields == {
        "plugin_identity": {"plugin_id": "rapidocr", "version": "0.1.0"},
        "pool_topology": {"engines": {"cap": 2}},
        "runtime_info": {"device": device, "runtime_versions": {"python": "3.11.13"}},
    }


def test_direct_setup_rejects_missing_identity_or_unknown_device():
    with pytest.raises(RuntimeError):
        runtime.direct_plugin_setup_fields("", "0.1.0", {}, {}, device="cpu")
    with pytest.raises(RuntimeError):
        runtime.direct_plugin_setup_fields("rapidocr", " ", {}, {}, device="cpu")
    with pytest.raises(ValueError):
        runtime.direct_plugin_setup_fields("rapidocr", "0.1.0", {}, {}, device="cuda:0")


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_managed_setup_keeps_registry_and_lifecycle_evidence(device):
    registry = str(uuid4())
    env = {
        "YOAO_PLUGIN_ID": "rapidocr",
        "YOAO_PLUGIN_VERSION": "0.1.0",
        "YOAO_PLUGIN_REGISTRY_ID": registry,
        "ROUTE_REGISTRY_ID": registry,
        "YOAO_PLUGIN_DEVICE": device,
    }
    terminal = {"terminal_drain_endpoint": "/lifecycle/terminal-drain"}
    if device == "cuda:0":
        env["YOAO_PLUGIN_GPU_RESOURCE_ID"] = "node/GPU-123"
        env["YOAO_PLUGIN_GPU_UUID"] = "GPU-123"
        terminal = {"terminal_drain_signed_endpoint": "/lifecycle/terminal-drain-signed"}

    fields = plugin_setup_fields({"engines": {"cap": 2}}, {"python": "3.11.13"}, environ=env)
    assert fields == {
        "plugin_identity": {"plugin_id": "rapidocr", "version": "0.1.0"},
        "registry_id": registry,
        "gpu_resource_id": env.get("YOAO_PLUGIN_GPU_RESOURCE_ID"),
        "physical_gpu_uuid": env.get("YOAO_PLUGIN_GPU_UUID"),
        "managed_model_compatibility": [],
        "pool_topology": {"engines": {"cap": 2}},
        "runtime_info": {
            "device": "cpu" if device == "cpu" else "cuda",
            "runtime_versions": {"python": "3.11.13"},
        },
        "terminal_lifecycle": terminal,
    }


@pytest.mark.parametrize(
    "binding",
    [
        {"YOAO_PLUGIN_REGISTRY_ID": ""},
        {"ROUTE_REGISTRY_ID": ""},
        {"YOAO_PLUGIN_REGISTRY_ID": str(uuid4())},
        {"ROUTE_REGISTRY_ID": str(uuid4())},
        {"YOAO_PLUGIN_GPU_RESOURCE_ID": "node/GPU-123"},
        {"YOAO_PLUGIN_REGISTRY_ID": str(uuid4()), "ROUTE_REGISTRY_ID": str(uuid4())},
    ],
)
def test_partial_binding_cannot_select_unregistered_setup(binding):
    with pytest.raises(RuntimeError):
        plugin_setup_fields({}, {}, environ={"YOAO_PLUGIN_DEVICE": "cpu", **binding})


def _assert_unbound(client: TestClient) -> None:
    assert client.get(ROUTE_STATUS_PATH).status_code == 503
    assert client.post(ROUTE_CONTROL_PATH, json={}).status_code == 503
    assert client.post("/lifecycle/terminal-drain", json={}).status_code == 404
    assert client.post("/lifecycle/terminal-drain-signed", json={}).status_code == 404


def test_unregistered_supervised_uv_loopback_without_token_has_no_route_authority():
    env = {
        "YOAO_PLUGIN_HOST": "127.0.0.1",
        "YOAO_PLUGIN_EXECUTION_MODE": "uv_venv",
        "YOAO_PLUGIN_INSTALLATION_ID": str(uuid4()),
        "YOAO_PLUGIN_DEVICE": "cpu",
    }
    assert plugin_setup_fields({}, {}, environ=env) == {}
    with pytest.raises(RuntimeError):
        install_plugin_service(_sample_app(), lambda: None, bind_host="0.0.0.0", environ=env)
    app = _sample_app()
    install_plugin_service(app, lambda: None, bind_host="127.0.0.1", environ=env)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/setup").status_code == 200
        assert client.post("/predict").status_code == 200
        _assert_unbound(client)


def test_direct_boot_fence_tracks_current_lifecycle_before_native_work(tmp_path):
    token = "f" * 48
    token_file = tmp_path / "token"
    token_file.write_text(token)
    app = FastAPI()
    predictions = []

    @app.post("/predict")
    def predict():
        predictions.append("completed")
        return predictions

    current = None
    install_plugin_service(
        app, lambda: current, environ={"YOAO_PLUGIN_TOKEN_FILE": str(token_file)}
    )
    pool = runtime.ManagedLruPool(
        1, runtime.BuildArtifact, str, lambda: None, device_of=lambda _: "cpu"
    )
    with TestClient(app) as client:
        client.headers["X-YOAO-Direct-Boot-ID"] = "first"
        assert client.post("/predict").status_code == 403
        client.headers["Authorization"] = f"Bearer {token}"
        assert client.post("/predict").status_code == 409
        current = runtime.ManagedGpuLifecycle(pool, verify_keyring={}, boot_id="first")
        assert client.post("/predict").json() == ["completed"]
        current = runtime.ManagedGpuLifecycle(pool, verify_keyring={}, boot_id="second")
        rejected = client.post("/predict")
        assert rejected.status_code == 409
        assert token not in rejected.text
        assert predictions == ["completed"]
        client.headers["X-YOAO-Direct-Boot-ID"] = "second"
        assert client.post("/predict").json() == ["completed", "completed"]


def test_standalone_token_file_protects_setup_predict_and_control(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_plugin_env(monkeypatch)
    token = "s" * 48
    token_file = tmp_path / "token"
    token_file.write_text(token, encoding="utf-8")
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(token_file))

    app = _sample_app()
    assert install_plugin_service(app, lambda: None) is True

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/setup").status_code in (401, 403)
        assert client.post("/predict").status_code in (401, 403)
        assert client.post("/control/ping").status_code in (401, 403)

        client.headers["Authorization"] = "Bearer wrong"
        assert client.get("/setup").status_code in (401, 403)
        assert client.post("/predict").status_code in (401, 403)

        client.headers["Authorization"] = f"Bearer {token}"
        assert client.get("/setup").status_code == 200
        assert client.post("/predict").status_code == 200
        assert client.post("/control/ping").status_code == 200
        _assert_unbound(client)


def test_legacy_auth_env_vars_are_not_honored(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_plugin_env(monkeypatch)
    legacy_token = "legacy-secret-" + "z" * 40
    legacy_file = tmp_path / "legacy-token"
    legacy_file.write_text(legacy_token, encoding="utf-8")
    auth_dir = tmp_path / "auth-dir"
    auth_dir.mkdir()
    (auth_dir / "token").write_text(legacy_token, encoding="utf-8")

    monkeypatch.setenv("AAP_PLUGIN_TOKEN_FILE", str(legacy_file))
    monkeypatch.setenv("YOLO_MANAGED_MODELS_TOKEN", legacy_token)
    monkeypatch.setenv("BACKEND_AUTH_DIR", str(auth_dir))
    monkeypatch.setenv("YOAO_PLUGIN_AUTH_TOKEN_FILE", str(legacy_file))
    monkeypatch.setenv("ROUTE_CONTROL_TOKEN_FILE", str(legacy_file))
    monkeypatch.setenv("ROUTE_CONTROL_TOKEN", legacy_token)
    monkeypatch.setenv("AAP_BACKEND_AUTH_TOKEN", legacy_token)

    assert plugin_lifecycle_options() == {}

    with pytest.raises(RuntimeError, match="YOAO_PLUGIN_TOKEN_FILE"):
        install_plugin_service(_sample_app(), lambda: None)

    monkeypatch.setenv("YOAO_PLUGIN_HOST", "127.0.0.1")
    with pytest.raises(RuntimeError):
        load_plugin_token()
    monkeypatch.setenv("YOAO_PLUGIN_EXECUTION_MODE", "uv_venv")
    with pytest.raises(RuntimeError):
        load_plugin_token()

    real_token = "real-secret-" + "r" * 40
    real_file = tmp_path / "real-token"
    real_file.write_text(real_token, encoding="utf-8")
    registry = str(uuid4())
    monkeypatch.setenv("YOAO_PLUGIN_TOKEN_FILE", str(real_file))
    monkeypatch.setenv("YOAO_PLUGIN_DEVICE", "cpu")
    monkeypatch.setenv("YOAO_PLUGIN_REGISTRY_ID", registry)
    monkeypatch.setenv("ROUTE_REGISTRY_ID", registry)

    app = _sample_app()
    install_plugin_service(app, lambda: None)
    with TestClient(app) as client:
        assert (
            client.get(
                "/setup", headers={"Authorization": f"Bearer {legacy_token}"}
            ).status_code
            in (401, 403)
        )
        assert (
            client.get(
                ROUTE_STATUS_PATH, headers={"Authorization": f"Bearer {legacy_token}"}
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/setup", headers={"Authorization": f"Bearer {real_token}"}
            ).status_code
            == 200
        )
        assert (
            client.get(
                ROUTE_STATUS_PATH, headers={"Authorization": f"Bearer {real_token}"}
            ).status_code
            == 503
        )

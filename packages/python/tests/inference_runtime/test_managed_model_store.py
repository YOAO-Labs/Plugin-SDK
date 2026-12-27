"""Unit tests for ManagedModelStore (SDK-ISM-08)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import HTTPException
from pydantic import BaseModel

from yoao_plugin_sdk.inference.runtime.managed_models import (
    InstallProbe,
    ManagedModelStore,
)


VERSION_1 = "11111111-1111-4111-8111-111111111111"
VERSION_2 = "22222222-2222-4222-8222-222222222222"


class InstallPayload(BaseModel):
    model_version_id: str
    sha256: str
    classes_digest: str
    download_url: str
    size_bytes: int


def _make_payload(
    version_id: str,
    data: bytes,
    *,
    classes_digest: str = "c" * 64,
    url: str = "https://artifacts.local/weights.pt",
) -> InstallPayload:
    return InstallPayload(
        model_version_id=version_id,
        sha256=hashlib.sha256(data).hexdigest(),
        classes_digest=classes_digest,
        download_url=url,
        size_bytes=len(data),
    )


def _patch_httpx_stream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    payload: bytes,
    headers: dict[str, str] | None = None,
) -> None:
    response_headers = (
        dict(headers) if headers is not None else {"Content-Length": str(len(payload))}
    )

    class _FakeResponse:
        def __init__(self) -> None:
            self.headers = response_headers

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self, chunk_size: int = 1024 * 1024):
            for offset in range(0, len(payload), chunk_size):
                yield payload[offset : offset + chunk_size]

    class _FakeStreamCtx:
        async def __aenter__(self) -> _FakeResponse:
            return _FakeResponse()

        async def __aexit__(self, *_exc: object) -> None:
            return None

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> _FakeClient:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        def stream(self, method: str, url: str) -> _FakeStreamCtx:
            assert method == "GET"
            return _FakeStreamCtx()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeClient)


@pytest.mark.asyncio
async def test_install_probe_states_and_staging_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = b"fake-checkpoint-bytes-001"
    payload = _make_payload(VERSION_1, weights)
    expected = payload.model_dump(
        mode="json", exclude={"download_url", "size_bytes"}, exclude_none=True
    )
    _patch_httpx_stream(monkeypatch, payload=weights)

    synced_dirs: list[Path] = []
    real_sync = ManagedModelStore._sync_directory

    def _recording_sync(path: Path) -> None:
        synced_dirs.append(Path(path))
        real_sync(path)

    monkeypatch.setattr(ManagedModelStore, "_sync_directory", staticmethod(_recording_sync))

    store = ManagedModelStore(
        tmp_path / "models",
        inspect=lambda _path, _exp: None,
        validate_receipt=lambda _receipt, _path: None,
    )

    # 1. Fresh state -> NOT_INSTALLED
    assert store._probe_version_locked(VERSION_1, expected).status is InstallProbe.NOT_INSTALLED

    # Install succeeds, syncs staging directory before rename, and resolve() succeeds.
    receipt = await store.install(payload)
    assert receipt == expected
    if os.name == "posix":
        assert any(path.name == VERSION_1 and ".install-" in str(path.parent) for path in synced_dirs)
    resolved_path, resolved_receipt = store.resolve(VERSION_1, payload.sha256)
    assert resolved_path.read_bytes() == weights
    assert resolved_receipt == expected
    assert json.loads((resolved_path.parent / "receipt.json").read_bytes()) == expected
    if os.name == "nt":
        with pytest.raises(PermissionError):
            resolved_path.open("r+b")

    # Another version must reuse the immutable blob even if the source is gone.
    _patch_httpx_stream(monkeypatch, payload=b"unavailable")
    await store.install(_make_payload(VERSION_2, weights))
    sibling_path, _ = store.resolve(VERSION_2, payload.sha256)
    assert sibling_path.samefile(resolved_path)

    # 2. Valid installed state -> INSTALLED_VALID
    assert store._probe_version_locked(VERSION_1, expected).status is InstallProbe.INSTALLED_VALID

    # 3. Corrupted weights -> REPAIRABLE_WEIGHTS
    weights_path = store.root / VERSION_1 / "weights.pt"
    weights_path.unlink()
    weights_path.write_bytes(b"corrupted")
    assert sibling_path.read_bytes() == weights
    assert (
        store._probe_version_locked(VERSION_1, expected).status
        is InstallProbe.REPAIRABLE_WEIGHTS
    )

    # 4. Different expected receipt -> CONFLICT_OR_DAMAGED
    conflicting = {**expected, "classes_digest": "d" * 64}
    assert (
        store._probe_version_locked(VERSION_1, conflicting).status
        is InstallProbe.CONFLICT_OR_DAMAGED
    )


@pytest.mark.asyncio
async def test_repair_path_revalidates_receipt_before_publishing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = b"repaired-weights-payload"
    payload = _make_payload(VERSION_1, weights)
    _patch_httpx_stream(monkeypatch, payload=weights)

    allow_validation = True

    def _validate_receipt(receipt: dict[str, Any], path: Path) -> None:
        if not allow_validation:
            raise ValueError("receipt invariant rejected")

    store = ManagedModelStore(
        tmp_path / "models",
        inspect=lambda _path, _exp: None,
        validate_receipt=_validate_receipt,
    )
    await store.install(payload)

    # Simulate missing/corrupted weights so next install takes the repair path.
    weights_path = store.root / VERSION_1 / "weights.pt"
    weights_path.unlink()

    # If _validate_receipt fails on repair, install() MUST fail (422) rather than
    # returning 200 while a subsequent resolve() would fail with 409.
    allow_validation = False
    with pytest.raises(HTTPException) as exc_info:
        await store.install(payload)
    assert exc_info.value.status_code == 422
    assert not weights_path.exists()

    # Once validation succeeds, repair publishes weights and resolve() immediately passes.
    allow_validation = True
    repaired = await store.install(payload)
    assert repaired["model_version_id"] == VERSION_1
    resolved_path, _ = store.resolve(VERSION_1, payload.sha256)
    assert resolved_path.read_bytes() == weights


@pytest.mark.asyncio
async def test_lock_table_reclaimed_and_lock_ordering_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights_1 = b"weights-alpha"
    weights_2 = b"weights-beta"
    p1 = _make_payload(VERSION_1, weights_1)
    p2 = _make_payload(VERSION_2, weights_2)

    store = ManagedModelStore(
        tmp_path / "models",
        inspect=lambda _path, _exp: None,
        validate_receipt=lambda _receipt, _path: None,
    )

    _patch_httpx_stream(monkeypatch, payload=weights_1)
    await store.install(p1)
    assert store._locks == {}

    _patch_httpx_stream(monkeypatch, payload=weights_2)
    await store.install(p2)
    assert store._locks == {}

    # Concurrent lock contention on the same key reclaims the lock when all callers exit.
    entered = asyncio.Event()
    release = asyncio.Event()

    async def _holder() -> None:
        async with store._version_lock(VERSION_1):
            entered.set()
            await release.wait()

    async def _waiter() -> None:
        await entered.wait()
        async with store._version_lock(VERSION_1):
            pass

    t1 = asyncio.create_task(_holder())
    t2 = asyncio.create_task(_waiter())
    await entered.wait()
    await asyncio.sleep(0.02)
    assert f"versions:{VERSION_1}" in store._locks
    release.set()
    await asyncio.gather(t1, t2)
    assert store._locks == {}

    # Valid order: versions -> sha256 succeeds.
    async with store._version_lock(VERSION_1):
        async with store._blob_lock(p1.sha256):
            pass
    assert store._locks == {}

    # Inverted order: sha256 -> versions is rejected immediately.
    with pytest.raises(RuntimeError, match="Lock ordering violation"):
        async with store._blob_lock(p1.sha256):
            async with store._version_lock(VERSION_1):
                pass
    assert store._locks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_header", ["abc", "-1", "", "12.5", "10, 10"])
async def test_malformed_content_length_maps_to_422(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_header: str
) -> None:
    weights = b"some-weights"
    payload = _make_payload(VERSION_1, weights)
    _patch_httpx_stream(
        monkeypatch, payload=weights, headers={"Content-Length": bad_header}
    )

    store = ManagedModelStore(
        tmp_path / "models",
        inspect=lambda _path, _exp: None,
        validate_receipt=lambda _receipt, _path: None,
    )
    with pytest.raises(HTTPException) as exc_info:
        await store.install(payload)
    assert exc_info.value.status_code == 422
    assert store._locks == {}

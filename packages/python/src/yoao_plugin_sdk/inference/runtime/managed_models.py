"""Immutable managed model installation mechanics, independent of model framework."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import os
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import httpx
from fastapi import HTTPException

if os.name == "nt":
    from yoao.contracts.inference import os_primitives
else:
    import fcntl

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)


class InstallProbe(StrEnum):
    """Explicit installation probe outcome for a managed model version."""

    NOT_INSTALLED = "not_installed"
    INSTALLED_VALID = "installed_valid"
    REPAIRABLE_WEIGHTS = "repairable_weights"
    CONFLICT_OR_DAMAGED = "conflict_or_damaged"


@dataclass(frozen=True, slots=True)
class VersionProbe:
    """Result of probing an installation directory under the version lock."""

    status: InstallProbe
    receipt: dict[str, Any] | None = None
    raw_receipt: bytes | None = None
    reason: str | None = None


@dataclass(slots=True)
class _RefCountedLock:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    refcount: int = 0


_LOCK_ORDER_RANK: dict[str, int] = {
    "versions": 0,
    "sha256": 1,
}
_HELD_LOCKS: contextvars.ContextVar[tuple[tuple[int, str, str], ...]] = (
    contextvars.ContextVar("managed_model_store_held_locks", default=())
)


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _write_chunk_and_hash(stream: Any, sha: Any, chunk: bytes) -> None:
    sha.update(chunk)
    stream.write(chunk)


def _flush_and_sync_file(stream: Any) -> None:
    stream.flush()
    os.fsync(stream.fileno())


def _write_json_file_synced(path: Path, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if os.name == "nt":
        os_primitives.atomic_write_bytes(path, data)
        return
    with path.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class ManagedModelStore:
    def __init__(self, root: Path, *, inspect, validate_receipt):
        self.root = root
        self.inspect = inspect
        self._validate_receipt = validate_receipt
        self._locks: dict[str, _RefCountedLock] = {}

    def _lock_path(self, namespace: str, identity: str) -> Path:
        directory = self.root / ".locks" / namespace
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            directory.parent.chmod(0o700)
        return directory / f"{identity}.lock"

    @staticmethod
    def _try_lock(path: Path):
        if os.name == "nt":
            return os_primitives.acquire_file_lock(path, blocking=False)
        stream = os.fdopen(os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "r+b")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            stream.close()
            raise
        return stream

    @asynccontextmanager
    async def _process_lock(
        self, namespace: str, identity: str
    ) -> AsyncIterator[None]:
        """Serialize local processes without blocking the event loop or threads.

        Lock files remain in place: unlinking them permits another process to
        acquire a different inode for the same logical lock. Cancellation closes
        the descriptor before it can be reused; no background flock outlives it.
        All installation paths acquire ``versions`` before ``sha256``, never
        the reverse.
        """
        rank = _LOCK_ORDER_RANK.get(namespace)
        if rank is None:
            raise ValueError(f"Unsupported lock namespace: {namespace!r}")
        store_id = id(self)
        held = _HELD_LOCKS.get()
        for held_store_id, held_namespace, _held_identity in held:
            if held_store_id == store_id and _LOCK_ORDER_RANK[held_namespace] >= rank:
                raise RuntimeError(
                    f"Lock ordering violation: cannot acquire {namespace!r} "
                    f"while holding {held_namespace!r}"
                )

        key = f"{namespace}:{identity}"
        entry = self._locks.get(key)
        if entry is None:
            entry = _RefCountedLock()
            self._locks[key] = entry
        entry.refcount += 1
        token = _HELD_LOCKS.set((*held, (store_id, namespace, identity)))
        try:
            async with entry.lock:
                path = await asyncio.to_thread(self._lock_path, namespace, identity)
                while True:
                    try:
                        lock = await asyncio.to_thread(self._try_lock, path)
                        break
                    except BlockingIOError:
                        await asyncio.sleep(0.05)
                with lock:
                    yield
        finally:
            _HELD_LOCKS.reset(token)
            entry.refcount -= 1
            if entry.refcount == 0 and self._locks.get(key) is entry:
                self._locks.pop(key, None)

    @asynccontextmanager
    async def _version_lock(self, version_id: str) -> AsyncIterator[None]:
        async with self._process_lock("versions", version_id):
            yield

    @asynccontextmanager
    async def _blob_lock(self, sha256: str) -> AsyncIterator[None]:
        async with self._process_lock("sha256", sha256):
            yield

    @staticmethod
    def _sync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _publish(self, source: Path, target: Path, *, seal_blob: bool = False) -> None:
        if os.name == "nt":
            from yoao_native import publish_staged

            publish_staged(str(source), str(target), seal_blob)
        else:
            if seal_blob:
                source.chmod(0o400)
            os.replace(source, target)
            self._sync_directory(target.parent)

    def _probe_version_locked(
        self, version_id: str, expected: dict[str, Any]
    ) -> VersionProbe:
        """Inspect installation state explicitly without using exceptions as control flow."""
        directory = self.root / version_id
        if not directory.exists() and not directory.is_symlink():
            return VersionProbe(status=InstallProbe.NOT_INSTALLED)
        if directory.is_symlink() or not directory.is_dir():
            return VersionProbe(
                status=InstallProbe.CONFLICT_OR_DAMAGED,
                reason="Invalid installation directory",
            )
        receipt_path = directory / "receipt.json"
        if receipt_path.is_symlink() or not receipt_path.is_file():
            return VersionProbe(
                status=InstallProbe.CONFLICT_OR_DAMAGED,
                reason="Missing or invalid receipt.json",
            )
        try:
            with receipt_path.open("rb") as source:
                raw = source.read(1024 * 1024 + 1)
            if len(raw) > 1024 * 1024:
                return VersionProbe(
                    status=InstallProbe.CONFLICT_OR_DAMAGED,
                    reason="Receipt exceeds maximum size",
                )
            parsed = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError, TypeError) as exc:
            return VersionProbe(
                status=InstallProbe.CONFLICT_OR_DAMAGED,
                reason=f"Unreadable receipt.json: {exc}",
            )
        if parsed != expected or parsed.get("model_version_id") != version_id:
            return VersionProbe(
                status=InstallProbe.CONFLICT_OR_DAMAGED,
                reason="Installed identity differs",
            )

        weights_path = directory / "weights.pt"
        if weights_path.is_symlink() or not weights_path.is_file():
            return VersionProbe(
                status=InstallProbe.REPAIRABLE_WEIGHTS,
                receipt=parsed,
                raw_receipt=raw,
                reason="Weights file missing or symlink",
            )
        try:
            if file_digest(weights_path) != parsed["sha256"]:
                return VersionProbe(
                    status=InstallProbe.REPAIRABLE_WEIGHTS,
                    receipt=parsed,
                    raw_receipt=raw,
                    reason="Installed artifact digest mismatch",
                )
            self._validate_receipt(parsed, weights_path)
        except (OSError, ValueError, KeyError) as exc:
            return VersionProbe(
                status=InstallProbe.REPAIRABLE_WEIGHTS,
                receipt=parsed,
                raw_receipt=raw,
                reason=f"Installed artifact failed validation: {exc}",
            )
        return VersionProbe(
            status=InstallProbe.INSTALLED_VALID,
            receipt=parsed,
            raw_receipt=raw,
        )

    @staticmethod
    def _valid_blob(path: Path, body: Any) -> bool:
        try:
            return bool(
                not path.is_symlink()
                and path.is_file()
                and path.stat().st_size == body.size_bytes
                and file_digest(path) == body.sha256
            )
        except OSError:
            return False

    @staticmethod
    def _parse_content_length(raw_value: str | None, expected_size: int) -> None:
        if raw_value is None:
            return
        stripped = raw_value.strip()
        if not stripped or not stripped.isascii() or not stripped.isdigit():
            raise HTTPException(
                status_code=422, detail="Malformed Content-Length header"
            )
        if int(stripped) != expected_size:
            raise HTTPException(status_code=422, detail="Artifact size differs")

    @classmethod
    async def _download_blob(cls, body: Any, path: Path) -> None:
        sha = hashlib.sha256()
        total = 0
        async with httpx.AsyncClient(timeout=120, follow_redirects=False) as client:
            async with client.stream("GET", body.download_url) as response:
                response.raise_for_status()
                cls._parse_content_length(
                    response.headers.get("Content-Length"), body.size_bytes
                )
                stream = await asyncio.to_thread(path.open, "wb")
                try:
                    async for chunk in response.aiter_bytes(1024 * 1024):
                        total += len(chunk)
                        if total > body.size_bytes:
                            raise HTTPException(
                                status_code=422, detail="Artifact size exceeded"
                            )
                        await asyncio.to_thread(_write_chunk_and_hash, stream, sha, chunk)
                    await asyncio.to_thread(_flush_and_sync_file, stream)
                finally:
                    await asyncio.to_thread(stream.close)
        if total != body.size_bytes or sha.hexdigest() != body.sha256:
            raise HTTPException(status_code=422, detail="Artifact digest differs")

    async def _inspect_for_install(self, path: Path, expected: dict[str, Any]) -> None:
        try:
            await asyncio.to_thread(self.inspect, path, expected)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail="Checkpoint task/classes/runtime validation failed",
            ) from exc

    async def _validate_receipt_for_install(
        self, expected: dict[str, Any], path: Path
    ) -> None:
        try:
            await asyncio.to_thread(self._validate_receipt, expected, path)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail="Installed receipt validation failed",
            ) from exc

    def _prepare_blobs_dir(self) -> Path:
        blobs_root = self.root / ".blobs"
        blobs = blobs_root / "sha256"
        blobs.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name != "nt":
            blobs_root.chmod(0o700)
        return blobs

    def _publish_blob_sync(self, path: Path, blob: Path) -> None:
        # Never modify an inode that another retained version may link.
        self._publish(path, blob, seal_blob=True)
        os.link(blob, path)

    async def _materialize_blob(
        self, body: Any, path: Path, expected: dict[str, Any]
    ) -> None:
        # Private artifacts never enter the public /model-assets bind. The blob
        # directory belongs to this environment's existing managed state volume.
        blobs = await asyncio.to_thread(self._prepare_blobs_dir)
        blob = blobs / f"{body.sha256}.pt"
        async with self._blob_lock(body.sha256):
            if await asyncio.to_thread(self._valid_blob, blob, body):
                await asyncio.to_thread(os.link, blob, path)
                # Byte reuse is not another installation's task, class or native
                # runtime qualification. Inspect every new installation identity.
                await self._inspect_for_install(path, expected)
            else:
                await self._download_blob(body, path)
                await self._inspect_for_install(path, expected)
                await asyncio.to_thread(self._publish_blob_sync, path, blob)

    def _publish_repair_sync(self, staged_weights: Path, directory: Path) -> None:
        self._publish(staged_weights, directory / "weights.pt")

    def _publish_fresh_sync(
        self, staging: Path, directory: Path, expected: dict[str, Any]
    ) -> None:
        _write_json_file_synced(staging / "receipt.json", expected)
        if os.name != "nt":
            self._sync_directory(staging)
        self._publish(staging, directory)

    def receipt(self, version_id: str, *, verify: bool = True) -> dict[str, Any]:
        version_id = str(uuid.UUID(version_id))
        directory = self.root / version_id
        try:
            if directory.is_symlink() or not directory.is_dir():
                raise ValueError("Invalid installation directory")
            receipt_path = directory / "receipt.json"
            if receipt_path.is_symlink() or not receipt_path.is_file():
                raise ValueError("Missing receipt.json")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            path = directory / "weights.pt"
            if (
                receipt["model_version_id"] != version_id
                or path.is_symlink()
                or not path.is_file()
            ):
                raise ValueError("Installed identity mismatch")
            if verify and file_digest(path) != receipt["sha256"]:
                raise ValueError("Installed artifact digest mismatch")
            self._validate_receipt(receipt, path)
            return receipt
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(
                status_code=409, detail="Controlled model is missing or invalid"
            ) from exc

    def resolve(self, version_id: str, sha256: str) -> tuple[Path, dict[str, Any]]:
        receipt = self.receipt(version_id)
        if receipt["sha256"] != sha256:
            raise FileNotFoundError("Controlled model weight digest differs")
        return self.root / str(uuid.UUID(version_id)) / "weights.pt", receipt

    def _ensure_root_dir(self) -> None:
        if os.name == "nt":
            os_primitives.ensure_private_state_dir(self.root)
        else:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)

    async def install(self, body: Any) -> dict[str, Any]:
        version_id = str(body.model_version_id)
        await asyncio.to_thread(self._ensure_root_dir)
        expected = body.model_dump(
            mode="json", exclude={"download_url", "size_bytes"}, exclude_none=True
        )
        async with self._version_lock(version_id):
            probe = await asyncio.to_thread(
                self._probe_version_locked, version_id, expected
            )
            if probe.status is InstallProbe.CONFLICT_OR_DAMAGED:
                raise HTTPException(
                    status_code=409,
                    detail="Installed model versions are immutable or require receipt recovery",
                )
            if probe.status is InstallProbe.INSTALLED_VALID:
                assert probe.receipt is not None
                return probe.receipt

            directory = self.root / version_id
            with tempfile.TemporaryDirectory(
                prefix=".install-", dir=self.root
            ) as temp:
                staging = Path(temp) / version_id
                await asyncio.to_thread(staging.mkdir)
                path = staging / "weights.pt"
                await self._materialize_blob(body, path, expected)
                # Re-verify receipt invariants against the staged artifact before
                # publishing on both fresh and repair paths so install() never
                # succeeds when a subsequent resolve() would reject with 409.
                await self._validate_receipt_for_install(expected, path)
                if probe.status is InstallProbe.REPAIRABLE_WEIGHTS:
                    # Repair only the artifact: the canonical immutable receipt must
                    # remain discoverable even if this process dies during publication.
                    await asyncio.to_thread(self._publish_repair_sync, path, directory)
                else:
                    await asyncio.to_thread(
                        self._publish_fresh_sync, staging, directory, expected
                    )
            return expected


__all__ = [
    "InstallProbe",
    "ManagedModelStore",
    "VersionProbe",
    "file_digest",
]

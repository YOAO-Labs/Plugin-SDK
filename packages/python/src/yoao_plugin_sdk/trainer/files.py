"""Atomic, fsynced file writes, SHA-256 helpers, and immutable artifact copies."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import errno
import hashlib
import os
from pathlib import Path
import tempfile
import threading
from typing import TYPE_CHECKING, Any, BinaryIO, TypedDict

if TYPE_CHECKING:
    from pydantic import BaseModel

_HARDLINK_UNSUPPORTED_ERRNOS = frozenset(
    code
    for name in ("EPERM", "EXDEV", "EOPNOTSUPP", "ENOTSUP", "EMLINK")
    if (code := getattr(errno, name, None)) is not None
)
_FALLBACK_PUBLISH_LOCK = threading.Lock()


class ImmutableArtifactInfo(TypedDict):
    name: str
    sha256: str
    size_bytes: int


class _AtomicTempFile:
    """Managed temporary file handle for fsynced atomic publishing."""

    def __init__(self, stream: BinaryIO, path: Path, mode: int) -> None:
        self.stream = stream
        self.path = path
        self._mode = mode
        self._finalized = False

    def finalize(self) -> Path:
        if not self._finalized:
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.stream.close()
            os.chmod(self.path, self._mode)
            self._finalized = True
        return self.path


@contextmanager
def _atomic_temp_file(
    directory: str | Path,
    *,
    prefix: str = ".tmp-",
    mode: int = 0o644,
) -> Iterator[_AtomicTempFile]:
    parent = Path(directory)
    parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, dir=str(parent))
    fd_open = True
    stream: BinaryIO | None = None
    try:
        stream = os.fdopen(fd, "wb")
        fd_open = False
        yield _AtomicTempFile(stream, Path(tmp_name), mode)
    except BaseException:
        if stream is not None and not stream.closed:
            try:
                stream.close()
            except OSError:
                pass
        if fd_open:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    finally:
        if stream is not None and not stream.closed:
            stream.close()


def digest_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def sync_directory(path: str | Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        descriptor = os.open(str(path), flags)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_write_bytes(
    path: str | Path,
    data: bytes,
    *,
    mode: int = 0o644,
) -> None:
    target = Path(path)
    with _atomic_temp_file(target.parent, mode=mode) as tmp:
        tmp.stream.write(data)
        tmp_path = tmp.finalize()
        os.replace(str(tmp_path), target)
        sync_directory(target.parent)


def atomic_write_json(
    path: str | Path,
    payload: BaseModel | dict[str, Any],
    *,
    mode: int = 0o644,
) -> None:
    from yoao_plugin_sdk.trainer.protocol import canonical_json_bytes

    encoded = canonical_json_bytes(payload) + b"\n"
    atomic_write_bytes(path, encoded, mode=mode)


def _verify_existing_immutable(dst: Path, expected_sha256: str) -> ImmutableArtifactInfo:
    if dst.is_symlink():
        raise ValueError("Immutable artifact destination must not be a symlink")
    if not dst.is_file():
        raise ValueError("Immutable artifact destination must be a regular file")
    dst_digest = digest_file(dst)
    if dst_digest != expected_sha256:
        raise ValueError("Immutable artifact already exists with different content")
    return {
        "name": dst.name,
        "sha256": dst_digest,
        "size_bytes": dst.stat().st_size,
    }


def _publish_immutable_fallback(
    tmp_path: Path,
    dst: Path,
    expected_sha256: str,
    size_bytes: int,
) -> ImmutableArtifactInfo:
    with _FALLBACK_PUBLISH_LOCK:
        if dst.is_symlink():
            raise ValueError("Immutable artifact destination must not be a symlink")
        if dst.exists():
            info = _verify_existing_immutable(dst, expected_sha256)
            tmp_path.unlink(missing_ok=True)
            return info
        os.replace(str(tmp_path), dst)
        sync_directory(dst.parent)
        return {
            "name": dst.name,
            "sha256": expected_sha256,
            "size_bytes": size_bytes,
        }


def _publish_immutable_temp(
    tmp_path: Path,
    dst: Path,
    expected_sha256: str,
    size_bytes: int,
) -> ImmutableArtifactInfo:
    if os.name == "posix" and hasattr(os, "link"):
        try:
            os.link(str(tmp_path), dst)
        except FileExistsError:
            info = _verify_existing_immutable(dst, expected_sha256)
            tmp_path.unlink(missing_ok=True)
            return info
        except OSError as exc:
            if exc.errno not in _HARDLINK_UNSUPPORTED_ERRNOS:
                raise
            return _publish_immutable_fallback(tmp_path, dst, expected_sha256, size_bytes)
        else:
            tmp_path.unlink(missing_ok=True)
            sync_directory(dst.parent)
            return {
                "name": dst.name,
                "sha256": expected_sha256,
                "size_bytes": size_bytes,
            }
    return _publish_immutable_fallback(tmp_path, dst, expected_sha256, size_bytes)


def immutable_copy(
    source: str | Path,
    destination: str | Path,
    *,
    mode: int = 0o644,
) -> ImmutableArtifactInfo:
    src = Path(source)
    dst = Path(destination)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        raise ValueError("Immutable artifact destination must not be a symlink")
    if dst.exists():
        if not dst.is_file():
            raise ValueError("Immutable artifact destination must be a regular file")
        return _verify_existing_immutable(dst, digest_file(src))
    hasher = hashlib.sha256()
    size_bytes = 0
    with src.open("rb") as original:
        with _atomic_temp_file(dst.parent, mode=mode) as tmp:
            for chunk in iter(lambda: original.read(1024 * 1024), b""):
                hasher.update(chunk)
                tmp.stream.write(chunk)
                size_bytes += len(chunk)
            tmp_path = tmp.finalize()
            return _publish_immutable_temp(tmp_path, dst, hasher.hexdigest(), size_bytes)


__all__ = [
    "ImmutableArtifactInfo",
    "atomic_write_bytes",
    "atomic_write_json",
    "digest_file",
    "immutable_copy",
    "sync_directory",
]

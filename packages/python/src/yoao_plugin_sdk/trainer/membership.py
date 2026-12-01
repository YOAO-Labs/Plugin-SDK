"""Frozen input membership contract and native loader admission proof."""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
import re
from typing import Any
import uuid

from yoao_plugin_sdk.trainer.errors import InputMismatchError
from yoao_plugin_sdk.trainer.files import atomic_write_json
from yoao_plugin_sdk.trainer.protocol import canonical_json_digest

MAX_MEMBERS = 20000
SPLITS = ("train", "val")
MEMBER_FIELDS = (
    "task_id",
    "split",
    "image_path",
    "label_path",
    "sha256",
    "label_sha256",
    "width",
    "height",
    "size_bytes",
)
POLICY_DIGEST = canonical_json_digest(
    {
        "schema": 1,
        "scope": "native-loader-membership",
        "member_fields": list(MEMBER_FIELDS),
        "splits": list(SPLITS),
        "max_members": MAX_MEMBERS,
    }
)
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def _is_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _validate_member_path(value: Any, kind: str, split: str) -> PurePosixPath:
    if (
        not isinstance(value, str)
        or len(value) > 1000
        or "\\" in value
        or "\x00" in value
    ):
        raise ValueError("Invalid frozen input member path")
    path = PurePosixPath(value)
    if (
        path.as_posix() != value
        or len(path.parts) != 3
        or path.parts[:2] != (kind, split)
        or ".." in path.parts
    ):
        raise ValueError("Invalid frozen input member path")
    return path


def member_records(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if not isinstance(manifest, dict):
        raise ValueError("Invalid frozen input manifest")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_MEMBERS:
        raise ValueError("Frozen input members are missing or exceed the version limit")
    records: dict[str, dict[str, Any]] = {}
    labels: set[str] = set()
    for sample in samples:
        if not isinstance(sample, dict) or sample.get("split") not in SPLITS:
            raise ValueError("Invalid frozen input member split")
        split = sample["split"]
        image = _validate_member_path(sample.get("image_path"), "images", split)
        label = _validate_member_path(sample.get("label_path"), "labels", split)
        if (
            not _is_uuid(sample.get("task_id"))
            or not _is_sha256(sample.get("sha256"))
            or not _is_sha256(sample.get("label_sha256"))
            or image.stem != label.stem
            or str(image) in records
            or str(label) in labels
        ):
            raise ValueError("Invalid or duplicate frozen input member")
        for field in ("width", "height", "size_bytes"):
            val = sample.get(field)
            if val is not None and (type(val) is not int or val <= 0):
                raise ValueError("Invalid frozen input member dimensions or size")
        member = {field: sample.get(field) for field in MEMBER_FIELDS}
        records[str(image)] = {
            "task_id": sample["task_id"],
            "member_digest": canonical_json_digest(member),
            "split": split,
        }
        labels.add(str(label))
    return records


def compact_members(records: dict[str, dict[str, Any]]) -> dict[str, list[dict[str, str]]]:
    return {
        split: sorted(
            (
                {"task_id": row["task_id"], "member_digest": row["member_digest"]}
                for row in records.values()
                if row["split"] == split
            ),
            key=lambda row: (row["member_digest"], row["task_id"]),
        )
        for split in SPLITS
    }


def contract_for(manifest: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(manifest, dict):
        raise ValueError("Invalid frozen input manifest")
    if "samples" not in manifest:
        return None
    members = compact_members(member_records(manifest))
    if not all(members.values()):
        raise ValueError("Frozen training and validation members are required")
    return {
        "schema": 1,
        "policy_digest": POLICY_DIGEST,
        "members_digest": canonical_json_digest(members),
        "counts": {split: len(rows) for split, rows in members.items()},
    }


def observed_members(
    records: dict[str, dict[str, Any]],
    split: str,
    paths: list[str],
) -> list[dict[str, str]]:
    if (
        split not in SPLITS
        or not isinstance(paths, list)
        or len(paths) > MAX_MEMBERS
        or any(not isinstance(path, str) for path in paths)
    ):
        raise ValueError("Invalid native input members")
    expected = [path for path, row in records.items() if row["split"] == split]
    if Counter(paths) != Counter(expected):
        raise ValueError("Native loader members differ from the frozen manifest")
    return compact_members({path: records[path] for path in paths})[split]


def has_member_identities(manifest: dict[str, Any]) -> bool:
    if not isinstance(manifest, dict):
        return False
    samples = manifest.get("samples")
    return (
        isinstance(samples, list)
        and bool(samples)
        and all(
            isinstance(sample, dict) and _is_uuid(sample.get("task_id"))
            for sample in samples
        )
    )


def _declares_member_identities(manifest: Any) -> bool:
    if not isinstance(manifest, dict):
        return False
    samples = manifest.get("samples")
    return isinstance(samples, list) and any(
        isinstance(sample, dict) and "task_id" in sample for sample in samples
    )


class MembershipPhase(str, Enum):
    """Lifecycle phase for InputMembership observation and sealing."""

    OBSERVING = "observing"
    COMPLETED = "completed"


@dataclass(frozen=True)
class InputMembershipResult:
    path: Path
    proof: dict[str, Any]


class InputMembership:
    """Observes train/val image paths admitted by native dataloaders and writes proof."""

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        output_dir: str | Path,
        manifest: dict[str, Any],
        run_id: str,
        attempt_id: str,
        config_digest: str,
        dataset_snapshot_digest: str | None = None,
        dataset_id: str | None = None,
        dataset_sha256: str | None = None,
        require_identities: bool = True,
    ) -> None:
        self.root = Path(dataset_dir).resolve()
        self.output = Path(output_dir)
        self.manifest = manifest
        self.run_id = str(run_id)
        self.attempt_id = str(attempt_id)
        self.config_digest = str(config_digest)
        self.dataset_snapshot_digest = dataset_snapshot_digest
        self.dataset_id = dataset_id
        self.dataset_sha256 = dataset_sha256
        self.require_identities = bool(require_identities)
        self.has_identities = (
            True if self.require_identities else _declares_member_identities(manifest)
        )
        self._phase = MembershipPhase.OBSERVING
        self._resolved_dataset_id: str | None = None
        self._resolved_dataset_sha256: str | None = None
        self._completed_path: Path | None = None
        self._completed_proof: dict[str, Any] | None = None
        self.members: dict[str, Any] = {}
        self.contract: dict[str, Any] | None = None
        self.records: dict[str, dict[str, Any]] = {}
        self.expected_paths: dict[str, list[str]] = {}
        try:
            if self.has_identities:
                if not isinstance(manifest, dict) or "samples" not in manifest:
                    raise ValueError("Frozen manifest lacks samples for membership proof")
                self.records = member_records(manifest)
                members = compact_members(self.records)
                if not all(members.values()):
                    raise ValueError("Frozen training and validation members are required")
                self.contract = {
                    "schema": 1,
                    "policy_digest": POLICY_DIGEST,
                    "members_digest": canonical_json_digest(members),
                    "counts": {split: len(rows) for split, rows in members.items()},
                }
                self.expected_paths = {
                    split: [
                        path for path, row in self.records.items() if row["split"] == split
                    ]
                    for split in SPLITS
                }
                self._resolved_dataset_id, self._resolved_dataset_sha256 = (
                    self._resolve_identity_fields()
                )
            else:
                if not isinstance(manifest, dict):
                    raise ValueError("Invalid frozen input manifest")
                samples = manifest.get("samples")
                if not isinstance(samples, list) or not 1 <= len(samples) <= MAX_MEMBERS:
                    raise ValueError(
                        "Frozen input members are missing or exceed the version limit"
                    )
                seen_images: set[str] = set()
                seen_labels: set[str] = set()
                by_split: dict[str, list[str]] = {split: [] for split in SPLITS}
                for sample in samples:
                    if not isinstance(sample, dict) or sample.get("split") not in SPLITS:
                        raise ValueError("Invalid frozen input member split")
                    split = sample["split"]
                    image = _validate_member_path(sample.get("image_path"), "images", split)
                    label = _validate_member_path(sample.get("label_path"), "labels", split)
                    if (
                        image.stem != label.stem
                        or str(image) in seen_images
                        or str(label) in seen_labels
                    ):
                        raise ValueError("Invalid or duplicate frozen input member")
                    seen_images.add(str(image))
                    seen_labels.add(str(label))
                    by_split[split].append(str(image))
                if not all(by_split.values()):
                    raise ValueError("Frozen training and validation members are required")
                self.expected_paths = by_split
        except InputMismatchError:
            raise
        except (ValueError, KeyError, TypeError) as exc:
            raise InputMismatchError(str(exc)) from exc

    @property
    def phase(self) -> MembershipPhase:
        return self._phase

    def _normalize_paths(self, native_paths: Any) -> list[str]:
        if not isinstance(native_paths, (list, tuple)):
            raise ValueError("Native input paths must be a sequence")
        if len(native_paths) > MAX_MEMBERS:
            raise ValueError("Native input members exceed the version limit")
        paths: list[str] = []
        for value in native_paths:
            if not isinstance(value, (str, Path)):
                raise ValueError("Native input path is invalid")
            raw_str = str(value)
            if "\x00" in raw_str:
                raise ValueError("Native input path contains null byte")
            path = Path(value)
            if ".." in path.parts:
                raise ValueError("Native input path must not contain traversal segments")
            if not path.is_absolute():
                path = self.root / path
            resolved = path.resolve()
            paths.append(resolved.relative_to(self.root).as_posix())
        return paths

    def observe(self, split: str, native_paths: Any) -> None:
        if self._phase is MembershipPhase.COMPLETED:
            raise InputMismatchError(
                "Cannot observe native inputs after InputMembership is completed"
            )
        try:
            if split not in SPLITS:
                raise ValueError(f"Unknown dataset split: {split!r}")
            paths = self._normalize_paths(native_paths)
            if self.has_identities:
                observed: Any = observed_members(self.records, split, paths)
            else:
                if Counter(paths) != Counter(self.expected_paths[split]):
                    raise ValueError("Native loader members differ from the frozen manifest")
                observed = sorted(paths)
            if split in self.members and self.members[split] != observed:
                raise ValueError("Native input members changed during execution")
            self.members[split] = observed
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise InputMismatchError(str(exc)) from exc

    def _resolve_identity_fields(self) -> tuple[str, str]:
        if self.dataset_id is not None:
            if not (_is_uuid(self.dataset_id) or _is_sha256(self.dataset_id)):
                raise InputMismatchError(
                    "dataset_id must be a canonical UUID or 64-char lowercase hex digest"
                )
            resolved_id = self.dataset_id
        else:
            manifest_id = self.manifest.get("dataset_id")
            if manifest_id is not None:
                if not (_is_uuid(manifest_id) or _is_sha256(manifest_id)):
                    raise InputMismatchError(
                        "manifest dataset_id must be a canonical UUID or 64-char lowercase hex digest"
                    )
                resolved_id = manifest_id
            elif _is_sha256(self.dataset_snapshot_digest):
                assert isinstance(self.dataset_snapshot_digest, str)
                resolved_id = self.dataset_snapshot_digest
            else:
                raise InputMismatchError(
                    "dataset_id must be a canonical UUID or 64-char lowercase hex digest"
                )

        if self.dataset_sha256 is not None:
            if not _is_sha256(self.dataset_sha256):
                raise InputMismatchError(
                    "dataset_sha256 must be a 64-char lowercase hex SHA-256"
                )
            resolved_sha256 = self.dataset_sha256
        else:
            manifest_sha = self.manifest.get("dataset_sha256")
            if manifest_sha is not None:
                if not _is_sha256(manifest_sha):
                    raise InputMismatchError(
                        "manifest dataset_sha256 must be a 64-char lowercase hex SHA-256"
                    )
                resolved_sha256 = manifest_sha
            elif _is_sha256(self.dataset_snapshot_digest):
                assert isinstance(self.dataset_snapshot_digest, str)
                resolved_sha256 = self.dataset_snapshot_digest
            else:
                raise InputMismatchError(
                    "dataset_sha256 must be a 64-char lowercase hex SHA-256"
                )

        return resolved_id, resolved_sha256

    def complete(self) -> InputMembershipResult | None:
        if self._phase is MembershipPhase.COMPLETED:
            if not self.has_identities:
                return None
            assert self._completed_path is not None and self._completed_proof is not None
            return InputMembershipResult(
                path=self._completed_path,
                proof=copy.deepcopy(self._completed_proof),
            )
        if set(self.members) != set(SPLITS):
            raise InputMismatchError("Native input observation is incomplete")
        if not self.has_identities:
            self._phase = MembershipPhase.COMPLETED
            return None
        members_copy = copy.deepcopy(self.members)
        members_digest = canonical_json_digest(members_copy)
        if self.contract is None or members_digest != self.contract["members_digest"]:
            raise InputMismatchError("Observed members differ from frozen contract")
        assert self._resolved_dataset_id is not None and self._resolved_dataset_sha256 is not None
        proof: dict[str, Any] = {
            "schema": 1,
            "policy_digest": POLICY_DIGEST,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "config_digest": self.config_digest,
            "dataset_id": self._resolved_dataset_id,
            "dataset_sha256": self._resolved_dataset_sha256,
            "members_digest": members_digest,
            "members": members_copy,
            "counts": {split: len(members_copy[split]) for split in SPLITS},
        }
        target = self.output / "input-membership.json"
        atomic_write_json(target, proof)
        self._completed_path = target
        self._completed_proof = copy.deepcopy(proof)
        self._phase = MembershipPhase.COMPLETED
        return InputMembershipResult(path=target, proof=proof)


__all__ = [
    "MAX_MEMBERS",
    "MEMBER_FIELDS",
    "POLICY_DIGEST",
    "SPLITS",
    "InputMembership",
    "InputMembershipResult",
    "MembershipPhase",
    "compact_members",
    "contract_for",
    "has_member_identities",
    "member_records",
    "observed_members",
]

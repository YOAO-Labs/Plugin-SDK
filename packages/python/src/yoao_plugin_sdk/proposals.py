"""Separate ProposalBundleV1 builders and validators for YOAO plugin authors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

from yoao_plugin_sdk.ui_view import (
    PLUGIN_UI_MAX_PAYLOAD_BYTES,
    PLUGIN_UI_PROPOSAL_PROTOCOL,
    UiViewValidationError,
    validate_plugin_ui_identifier,
)

PLUGIN_UI_PROPOSAL_MAX_CANDIDATES = 500
PLUGIN_UI_PROPOSAL_MAX_POLYGON_POINTS = 512
_COORD_EPS = 1e-6

FORBIDDEN_ATTRIBUTE_PATCH_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "task_id",
        "project_id",
        "user_id",
        "source",
        "annotation_type",
        "tool_unit_id",
        "class_name",
        "label",
        "geometry",
        "confidence",
        "parent_prediction_id",
        "parent_annotation_id",
        "track_id",
        "scene_track_id",
        "video_segment_id",
        "sensor_role",
        "sensor_dataset_item_id",
        "sensor_visibility",
        "temporal_role",
        "is_locked",
        "is_hidden",
        "is_active",
        "was_cancelled",
        "ground_truth",
        "version",
        "z_order",
        "attributes_meta",
        "created_at",
        "updated_at",
    }
)


def _check_text(value: Any, max_len: int, path: str) -> str:
    if type(value) is not str or not value or value != value.strip() or len(value) > max_len:
        raise UiViewValidationError(path, f"must be 1..{max_len} trimmed printable characters")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise UiViewValidationError(path, "must not contain control characters")
    return value


def _check_unit(value: Any, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise UiViewValidationError(path, "must be a finite number")
    val = float(value)
    if not math.isfinite(val) or val < -_COORD_EPS or val > 1.0 + _COORD_EPS:
        raise UiViewValidationError(path, "must be a finite normalized coordinate in [0, 1]")
    return min(1.0, max(0.0, val))


def _check_attributes(raw: Any, path: str, *, require_non_empty: bool = False) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise UiViewValidationError(path, "must be an object")
    if require_non_empty and not raw:
        raise UiViewValidationError(path, "must contain at least one attribute")
    if len(raw) > 64:
        raise UiViewValidationError(path, "exceeds maximum of 64 attributes")
    out: dict[str, Any] = {}
    for key, val in raw.items():
        k = _check_text(key, 64, f"{path}.<key>")
        if k in FORBIDDEN_ATTRIBUTE_PATCH_KEYS or k.startswith("_"):
            raise UiViewValidationError(f"{path}.{k}", "targets a forbidden system or geometry field")
        out[k] = val
    return out


def bbox_candidate(
    candidate_id: str,
    label: str,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    score: float | None = None,
    attributes: Mapping[str, Any] | None = None,
    frame_index: int | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    cid = validate_plugin_ui_identifier(candidate_id, label="candidate.id")
    lbl = _check_text(label, 100, "candidate.label")
    nx = _check_unit(x, "candidate.geometry.x")
    ny = _check_unit(y, "candidate.geometry.y")
    nw = float(w)
    nh = float(h)
    if isinstance(w, bool) or isinstance(h, bool) or not (math.isfinite(nw) and math.isfinite(nh)):
        raise UiViewValidationError("candidate.geometry", "w and h must be finite numbers")
    if nw <= 0.0 or nh <= 0.0 or nx + nw > 1.0 + _COORD_EPS or ny + nh > 1.0 + _COORD_EPS:
        raise UiViewValidationError("candidate.geometry", "bbox must have positive area within [0, 1]")
    item: dict[str, Any] = {
        "id": cid,
        "label": lbl,
        "geometry": {"type": "bbox", "x": nx, "y": ny, "w": nw, "h": nh},
    }
    if score is not None:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)) or not (0.0 <= float(score) <= 1.0):
            raise UiViewValidationError("candidate.score", "must be in [0, 1]")
        item["score"] = float(score)
    if attributes is not None:
        item["attributes"] = _check_attributes(attributes, "candidate.attributes")
    if frame_index is not None:
        if type(frame_index) is not int or frame_index < 0:
            raise UiViewValidationError("candidate.frame_index", "must be a non-negative integer")
        item["frame_index"] = frame_index
    if summary is not None:
        item["summary"] = _check_text(summary, 160, "candidate.summary")
    return item


def polygon_candidate(
    candidate_id: str,
    label: str,
    *,
    points: Sequence[Sequence[float]],
    score: float | None = None,
    attributes: Mapping[str, Any] | None = None,
    frame_index: int | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    cid = validate_plugin_ui_identifier(candidate_id, label="candidate.id")
    lbl = _check_text(label, 100, "candidate.label")
    if not (3 <= len(points) <= PLUGIN_UI_PROPOSAL_MAX_POLYGON_POINTS):
        raise UiViewValidationError("candidate.geometry.points", "must contain 3..512 vertices")
    norm_pts: list[list[float]] = []
    for idx, pt in enumerate(points):
        if len(pt) != 2:
            raise UiViewValidationError(f"candidate.geometry.points[{idx}]", "must be [x, y]")
        norm_pts.append([
            _check_unit(pt[0], f"candidate.geometry.points[{idx}][0]"),
            _check_unit(pt[1], f"candidate.geometry.points[{idx}][1]"),
        ])
    area = 0.0
    n = len(norm_pts)
    for idx in range(n):
        x1, y1 = norm_pts[idx]
        x2, y2 = norm_pts[(idx + 1) % n]
        area += x1 * y2 - x2 * y1
    if abs(area) * 0.5 <= 1e-10:
        raise UiViewValidationError("candidate.geometry.points", "polygon must have positive area")
    item: dict[str, Any] = {
        "id": cid,
        "label": lbl,
        "geometry": {"type": "polygon", "points": norm_pts},
    }
    if score is not None:
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)) or not (0.0 <= float(score) <= 1.0):
            raise UiViewValidationError("candidate.score", "must be in [0, 1]")
        item["score"] = float(score)
    if attributes is not None:
        item["attributes"] = _check_attributes(attributes, "candidate.attributes")
    if frame_index is not None:
        if type(frame_index) is not int or frame_index < 0:
            raise UiViewValidationError("candidate.frame_index", "must be a non-negative integer")
        item["frame_index"] = frame_index
    if summary is not None:
        item["summary"] = _check_text(summary, 160, "candidate.summary")
    return item


def propose_candidates_bundle(
    candidates: Sequence[Mapping[str, Any]],
    *,
    request_id: str,
    source_revision: str,
    title: str | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    req_id = _check_text(request_id, 128, "request_id")
    src_rev = _check_text(source_revision, 256, "source_revision")
    if not (1 <= len(candidates) <= PLUGIN_UI_PROPOSAL_MAX_CANDIDATES):
        raise UiViewValidationError(
            "candidates", f"must contain 1..{PLUGIN_UI_PROPOSAL_MAX_CANDIDATES} candidates"
        )
    seen: set[str] = set()
    items: list[dict[str, Any]] = []
    for idx, raw in enumerate(candidates):
        if not isinstance(raw, Mapping):
            raise UiViewValidationError(f"candidates[{idx}]", "must be an object")
        cid = validate_plugin_ui_identifier(raw.get("id"), label=f"candidates[{idx}].id")
        if cid in seen:
            raise UiViewValidationError(f"candidates[{idx}].id", f"duplicate candidate id {cid}")
        seen.add(cid)
        items.append(dict(raw))
    bundle: dict[str, Any] = {
        "protocol": PLUGIN_UI_PROPOSAL_PROTOCOL,
        "kind": "propose_candidates",
        "request_id": req_id,
        "source_revision": src_rev,
        "candidates": items,
    }
    if title is not None:
        bundle["title"] = _check_text(title, 80, "title")
    if summary is not None:
        bundle["summary"] = _check_text(summary, 240, "summary")
    encoded = json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > PLUGIN_UI_MAX_PAYLOAD_BYTES:
        raise UiViewValidationError("bundle", f"exceeds {PLUGIN_UI_MAX_PAYLOAD_BYTES} bytes")
    return bundle


def patch_selected_attributes_bundle(
    annotation_id: str,
    expected_version: int,
    attributes: Mapping[str, Any],
    *,
    request_id: str,
    source_revision: str,
    reason: str | None = None,
    title: str | None = None,
    summary: str | None = None,
) -> dict[str, Any]:
    req_id = _check_text(request_id, 128, "request_id")
    src_rev = _check_text(source_revision, 256, "source_revision")
    ann_id = _check_text(annotation_id, 128, "patch.annotation_id")
    if type(expected_version) is not int or expected_version < 1:
        raise UiViewValidationError("patch.expected_version", "must be a positive integer")
    patch_attrs = _check_attributes(attributes, "patch.attributes", require_non_empty=True)
    patch: dict[str, Any] = {
        "annotation_id": ann_id,
        "expected_version": expected_version,
        "attributes": patch_attrs,
    }
    if reason is not None:
        patch["reason"] = _check_text(reason, 240, "patch.reason")
    bundle: dict[str, Any] = {
        "protocol": PLUGIN_UI_PROPOSAL_PROTOCOL,
        "kind": "patch_selected_attributes",
        "request_id": req_id,
        "source_revision": src_rev,
        "patch": patch,
    }
    if title is not None:
        bundle["title"] = _check_text(title, 80, "title")
    if summary is not None:
        bundle["summary"] = _check_text(summary, 240, "summary")
    return bundle


__all__ = [
    "FORBIDDEN_ATTRIBUTE_PATCH_KEYS",
    "PLUGIN_UI_PROPOSAL_MAX_CANDIDATES",
    "PLUGIN_UI_PROPOSAL_MAX_POLYGON_POINTS",
    "PLUGIN_UI_PROPOSAL_PROTOCOL",
    "bbox_candidate",
    "patch_selected_attributes_bundle",
    "polygon_candidate",
    "propose_candidates_bundle",
]

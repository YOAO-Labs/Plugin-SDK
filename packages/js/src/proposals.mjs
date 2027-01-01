import { PLUGIN_UI_MAX_PAYLOAD_BYTES, PLUGIN_UI_PROPOSAL_PROTOCOL } from "./ui-view.mjs";
import { UiViewValidationError, validatePluginUiIdentifier } from "./ui-validation.mjs";

export const PLUGIN_UI_PROPOSAL_MAX_CANDIDATES = 500;
export const PLUGIN_UI_PROPOSAL_MAX_POLYGON_POINTS = 512;
const COORD_EPS = 1e-6;

export const FORBIDDEN_ATTRIBUTE_PATCH_KEYS = Object.freeze(
  new Set([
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
  ]),
);

function isPlainObject(v) {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}

function checkText(value, maxLen, path) {
  if (typeof value !== "string" || !value || value !== value.trim() || value.length > maxLen) {
    throw new UiViewValidationError(path, `must be 1..${maxLen} trimmed printable characters`);
  }
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 32 || code === 127) {
      throw new UiViewValidationError(path, "must not contain control characters");
    }
  }
  return value;
}

function checkUnit(value, path) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < -COORD_EPS || value > 1 + COORD_EPS) {
    throw new UiViewValidationError(path, "must be a finite normalized coordinate in [0, 1]");
  }
  return Math.min(1, Math.max(0, value));
}

function checkAttributes(raw, path, requireNonEmpty = false) {
  if (!isPlainObject(raw)) {
    throw new UiViewValidationError(path, "must be an object");
  }
  const keys = Object.keys(raw);
  if (requireNonEmpty && keys.length === 0) {
    throw new UiViewValidationError(path, "must contain at least one attribute");
  }
  if (keys.length > 64) {
    throw new UiViewValidationError(path, "exceeds maximum of 64 attributes");
  }
  const out = {};
  for (const key of keys) {
    const k = checkText(key, 64, `${path}.<key>`);
    if (FORBIDDEN_ATTRIBUTE_PATCH_KEYS.has(k) || k.startsWith("_")) {
      throw new UiViewValidationError(`${path}.${k}`, "targets a forbidden system or geometry field");
    }
    out[k] = raw[key];
  }
  return out;
}

export function bboxCandidate({
  id,
  label,
  x,
  y,
  w,
  h,
  score,
  attributes,
  frame_index,
  summary,
}) {
  const cid = validatePluginUiIdentifier(id, "candidate.id");
  const lbl = checkText(label, 100, "candidate.label");
  const nx = checkUnit(x, "candidate.geometry.x");
  const ny = checkUnit(y, "candidate.geometry.y");
  if (
    typeof w !== "number" ||
    typeof h !== "number" ||
    !Number.isFinite(w) ||
    !Number.isFinite(h) ||
    w <= 0 ||
    h <= 0 ||
    nx + w > 1 + COORD_EPS ||
    ny + h > 1 + COORD_EPS
  ) {
    throw new UiViewValidationError("candidate.geometry", "bbox must have positive area within [0, 1]");
  }
  const item = {
    id: cid,
    label: lbl,
    geometry: { type: "bbox", x: nx, y: ny, w, h },
  };
  if (score !== undefined && score !== null) {
    if (typeof score !== "number" || !Number.isFinite(score) || score < 0 || score > 1) {
      throw new UiViewValidationError("candidate.score", "must be in [0, 1]");
    }
    item.score = score;
  }
  if (attributes !== undefined && attributes !== null) {
    item.attributes = checkAttributes(attributes, "candidate.attributes");
  }
  if (frame_index !== undefined && frame_index !== null) {
    if (!Number.isInteger(frame_index) || frame_index < 0) {
      throw new UiViewValidationError("candidate.frame_index", "must be a non-negative integer");
    }
    item.frame_index = frame_index;
  }
  if (summary !== undefined && summary !== null) {
    item.summary = checkText(summary, 160, "candidate.summary");
  }
  return item;
}

export function polygonCandidate({
  id,
  label,
  points,
  score,
  attributes,
  frame_index,
  summary,
}) {
  const cid = validatePluginUiIdentifier(id, "candidate.id");
  const lbl = checkText(label, 100, "candidate.label");
  if (!Array.isArray(points) || points.length < 3 || points.length > PLUGIN_UI_PROPOSAL_MAX_POLYGON_POINTS) {
    throw new UiViewValidationError("candidate.geometry.points", "must contain 3..512 vertices");
  }
  const normPts = points.map((pt, idx) => {
    if (!Array.isArray(pt) || pt.length !== 2) {
      throw new UiViewValidationError(`candidate.geometry.points[${idx}]`, "must be [x, y]");
    }
    return [
      checkUnit(pt[0], `candidate.geometry.points[${idx}][0]`),
      checkUnit(pt[1], `candidate.geometry.points[${idx}][1]`),
    ];
  });
  let area = 0;
  for (let i = 0; i < normPts.length; i += 1) {
    const [x1, y1] = normPts[i];
    const [x2, y2] = normPts[(i + 1) % normPts.length];
    area += x1 * y2 - x2 * y1;
  }
  if (Math.abs(area) * 0.5 <= 1e-10) {
    throw new UiViewValidationError("candidate.geometry.points", "polygon must have positive area");
  }
  const item = {
    id: cid,
    label: lbl,
    geometry: { type: "polygon", points: normPts },
  };
  if (score !== undefined && score !== null) {
    if (typeof score !== "number" || !Number.isFinite(score) || score < 0 || score > 1) {
      throw new UiViewValidationError("candidate.score", "must be in [0, 1]");
    }
    item.score = score;
  }
  if (attributes !== undefined && attributes !== null) {
    item.attributes = checkAttributes(attributes, "candidate.attributes");
  }
  if (frame_index !== undefined && frame_index !== null) {
    if (!Number.isInteger(frame_index) || frame_index < 0) {
      throw new UiViewValidationError("candidate.frame_index", "must be a non-negative integer");
    }
    item.frame_index = frame_index;
  }
  if (summary !== undefined && summary !== null) {
    item.summary = checkText(summary, 160, "candidate.summary");
  }
  return item;
}

export function proposeCandidatesBundle({
  candidates,
  request_id,
  source_revision,
  title,
  summary,
}) {
  const reqId = checkText(request_id, 128, "request_id");
  const srcRev = checkText(source_revision, 256, "source_revision");
  if (!Array.isArray(candidates) || candidates.length < 1 || candidates.length > PLUGIN_UI_PROPOSAL_MAX_CANDIDATES) {
    throw new UiViewValidationError(
      "candidates",
      `must contain 1..${PLUGIN_UI_PROPOSAL_MAX_CANDIDATES} candidates`,
    );
  }
  const seen = new Set();
  const items = candidates.map((raw, idx) => {
    if (!isPlainObject(raw)) {
      throw new UiViewValidationError(`candidates[${idx}]`, "must be an object");
    }
    const cid = validatePluginUiIdentifier(raw.id, `candidates[${idx}].id`);
    if (seen.has(cid)) {
      throw new UiViewValidationError(`candidates[${idx}].id`, `duplicate candidate id ${cid}`);
    }
    seen.add(cid);
    return { ...raw };
  });
  const bundle = {
    protocol: PLUGIN_UI_PROPOSAL_PROTOCOL,
    kind: "propose_candidates",
    request_id: reqId,
    source_revision: srcRev,
    candidates: items,
  };
  if (title !== undefined && title !== null) {
    bundle.title = checkText(title, 80, "title");
  }
  if (summary !== undefined && summary !== null) {
    bundle.summary = checkText(summary, 240, "summary");
  }
  const byteLen = new TextEncoder().encode(JSON.stringify(bundle)).length;
  if (byteLen > PLUGIN_UI_MAX_PAYLOAD_BYTES) {
    throw new UiViewValidationError("bundle", `exceeds ${PLUGIN_UI_MAX_PAYLOAD_BYTES} bytes`);
  }
  return bundle;
}

export function patchSelectedAttributesBundle({
  annotation_id,
  expected_version,
  attributes,
  request_id,
  source_revision,
  reason,
  title,
  summary,
}) {
  const reqId = checkText(request_id, 128, "request_id");
  const srcRev = checkText(source_revision, 256, "source_revision");
  const annId = checkText(annotation_id, 128, "patch.annotation_id");
  if (!Number.isInteger(expected_version) || expected_version < 1) {
    throw new UiViewValidationError("patch.expected_version", "must be a positive integer");
  }
  const patchAttrs = checkAttributes(attributes, "patch.attributes", true);
  const patch = {
    annotation_id: annId,
    expected_version,
    attributes: patchAttrs,
  };
  if (reason !== undefined && reason !== null) {
    patch.reason = checkText(reason, 240, "patch.reason");
  }
  const bundle = {
    protocol: PLUGIN_UI_PROPOSAL_PROTOCOL,
    kind: "patch_selected_attributes",
    request_id: reqId,
    source_revision: srcRev,
    patch,
  };
  if (title !== undefined && title !== null) {
    bundle.title = checkText(title, 80, "title");
  }
  if (summary !== undefined && summary !== null) {
    bundle.summary = checkText(summary, 240, "summary");
  }
  return bundle;
}

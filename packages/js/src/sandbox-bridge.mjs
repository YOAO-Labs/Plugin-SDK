import {
  PLUGIN_UI_HEATMAP_COLORMAPS,
  PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTION_GROUPS,
} from "./image-analysis.mjs";
import {
  assertAllowedKeys,
  hasControlChars,
  isPlainObject,
  validateCanonicalText as validateText,
  validatePluginUiIdentifier,
} from "./ui-validation.mjs";

export {
  PLUGIN_UI_HEATMAP_COLORMAPS,
  PLUGIN_UI_IMAGE_ANALYSIS_OUTPUT_TYPES,
  PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL,
} from "./image-analysis.mjs";
export const PLUGIN_UI_SANDBOX_BRIDGE_VERSION = "1.1";
export const PLUGIN_UI_SANDBOX_BRIDGE_MAJOR = 1;
export const PLUGIN_UI_SANDBOX_BRIDGE_MINOR = 1;
export const PLUGIN_UI_SANDBOX_UI_PROTOCOL = "yoao-sandbox-ui/v1";
export const PLUGIN_UI_SANDBOX_MAX_SCRIPT_BYTES = 131_072;
export const PLUGIN_UI_SANDBOX_ENTRY_FILENAME = "panel.worker.js";
export const PLUGIN_UI_SANDBOX_MEDIA_TYPES = Object.freeze([
  "application/javascript",
  "text/javascript",
]);
export const PLUGIN_UI_SANDBOX_TARGETS = Object.freeze(["web", "desktop"]);
export const PLUGIN_UI_SANDBOX_DATA_SOURCES = Object.freeze(["task_summary", "backend_rpc"]);
export const PLUGIN_UI_SANDBOX_BASE_CAPABILITIES = Object.freeze([
  "summary.read",
  "rpc.read_only",
  "action.focus_annotation",
  "action.seek_frame",
  "action.invoke_rpc",
]);
export const PLUGIN_UI_SANDBOX_IMAGE_ANALYSIS_CAPABILITIES = Object.freeze([
  "image.analyze_read_only",
  "overlay.heatmap_2d",
]);
export const PLUGIN_UI_SANDBOX_SUPPORTED_CAPABILITIES = Object.freeze([
  ...PLUGIN_UI_SANDBOX_BASE_CAPABILITIES,
  ...PLUGIN_UI_SANDBOX_IMAGE_ANALYSIS_CAPABILITIES,
]);
export const PLUGIN_UI_SANDBOX_SUMMARY_FIELD_NAMES = Object.freeze([
  "label",
  "type",
  "frame_index",
  "track_id",
  "is_locked",
]);
export const PLUGIN_UI_SANDBOX_MAX_SUMMARY_ATTRIBUTES = 16;
export const PLUGIN_UI_SANDBOX_ALLOWED_ACTIONS = Object.freeze([
  "focus_annotation",
  "seek_frame",
  "invoke_rpc",
  "analyze_image",
]);
export const PLUGIN_UI_SANDBOX_TREE_MAX_DEPTH = 8;
export const PLUGIN_UI_SANDBOX_TREE_MAX_NODES = 500;
export const PLUGIN_UI_SANDBOX_TREE_MAX_BYTES = 262_144;
export const PLUGIN_UI_SANDBOX_MAX_HOST_ACTIONS = 16;
export const PLUGIN_UI_SANDBOX_NODE_TYPES = Object.freeze([
  "stack",
  "text",
  "badge",
  "diff_text",
  "input",
  "select",
  "checkbox",
  "button",
  "list",
  "table",
  "divider",
  "empty",
  "alert",
]);

const SHA256_RE = /^[0-9a-f]{64}$/;
const BRIDGE_VER_RE = /^([0-9]+)\.([0-9]+)$/;
const ATTR_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$/;
const EVENT_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/;
const ACTION_REF_RE = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$/;
const TARGET_SET = new Set(PLUGIN_UI_SANDBOX_TARGETS);
const MEDIA_SET = new Set(PLUGIN_UI_SANDBOX_MEDIA_TYPES);
const DATA_SOURCE_SET = new Set(PLUGIN_UI_SANDBOX_DATA_SOURCES);
const SUPPORTED_CAP_SET = new Set(PLUGIN_UI_SANDBOX_SUPPORTED_CAPABILITIES);
const SUMMARY_FIELD_SET = new Set(PLUGIN_UI_SANDBOX_SUMMARY_FIELD_NAMES);
const ALLOWED_ACTION_SET = new Set(PLUGIN_UI_SANDBOX_ALLOWED_ACTIONS);
const ACTION_TO_CAP = Object.freeze({
  focus_annotation: "action.focus_annotation",
  seek_frame: "action.seek_frame",
  invoke_rpc: "action.invoke_rpc",
  analyze_image: "image.analyze_read_only",
});
const TONE_SET = new Set(["neutral", "info", "positive", "caution", "danger"]);
const ALERT_TONE_SET = new Set(["info", "positive", "caution", "danger"]);
const DIFF_KIND_SET = new Set(["equal", "insert", "delete", "replace"]);
const BUTTON_STYLE_SET = new Set(["default", "primary", "ghost"]);
const INPUT_KIND_SET = new Set(["text", "search", "number", "range"]);
const ACTION_REF_KEYS = new Set(["id", "label", "action_ref", "style", "disabled"]);
const ANALYZE_IMAGE_KEYS = new Set(["id", "label", "kind", "model_id", "target", "params", "style", "disabled"]);
const HEATMAP_DISPLAY_KEYS = new Set(["result_ref", "visible", "colormap", "opacity"]);

export function validateSandboxEntryPath(value, path = "sandbox.entry") {
  const cleaned = validateText(value, 128, path);
  if (
    cleaned.includes("\\") ||
    cleaned.includes(":") ||
    cleaned.includes("?") ||
    cleaned.includes("#") ||
    cleaned.startsWith("/") ||
    cleaned.startsWith("~") ||
    cleaned.endsWith("/")
  ) {
    throw new Error(`${path}: must be a canonical relative POSIX path without scheme or traversal`);
  }
  const parts = cleaned.split("/");
  if (parts.some((p) => p === "" || p === "." || p === "..")) {
    throw new Error(`${path}: must not contain traversal segments`);
  }
  if (parts[parts.length - 1] !== PLUGIN_UI_SANDBOX_ENTRY_FILENAME) {
    throw new Error(`${path}: must target prebuilt ${PLUGIN_UI_SANDBOX_ENTRY_FILENAME}`);
  }
  return cleaned;
}

export function parseBridgeVersion(version, path = "sandbox.bridge_version") {
  if (typeof version !== "string") {
    throw new Error(`${path}: must be a '<major>.<minor>' string`);
  }
  const m = BRIDGE_VER_RE.exec(version);
  if (!m) {
    throw new Error(`${path}: must match '<major>.<minor>'`);
  }
  return { major: Number(m[1]), minor: Number(m[2]) };
}

export function isBridgeVersionCompatible(
  requiredVersion,
  hostVersion = PLUGIN_UI_SANDBOX_BRIDGE_VERSION,
) {
  try {
    const req = parseBridgeVersion(requiredVersion);
    const host = parseBridgeVersion(hostVersion);
    return req.major === host.major && host.minor >= req.minor;
  } catch {
    return false;
  }
}

export function validateSandboxSpec(sandbox, path = "sandbox") {
  if (!isPlainObject(sandbox)) {
    throw new Error(`${path}: must be an object`);
  }
  const allowedKeys = new Set([
    "entry",
    "media_type",
    "sha256",
    "size_bytes",
    "targets",
    "bridge_version",
    "required_capabilities",
    "data_source",
    "summary_fields",
    "allowed_actions",
  ]);
  for (const key of Object.keys(sandbox)) {
    if (!allowedKeys.has(key)) {
      throw new Error(`${path}.${key}: unexpected field`);
    }
  }
  const entry = validateSandboxEntryPath(sandbox.entry, `${path}.entry`);
  const mediaType = sandbox.media_type === undefined ? "application/javascript" : sandbox.media_type;
  if (!MEDIA_SET.has(mediaType)) {
    throw new Error(`${path}.media_type: unsupported media type`);
  }
  if (typeof sandbox.sha256 !== "string" || !SHA256_RE.test(sandbox.sha256)) {
    throw new Error(`${path}.sha256: must be 64 lowercase hex chars`);
  }
  if (
    !Number.isInteger(sandbox.size_bytes) ||
    sandbox.size_bytes < 1 ||
    sandbox.size_bytes > PLUGIN_UI_SANDBOX_MAX_SCRIPT_BYTES
  ) {
    throw new Error(
      `${path}.size_bytes: must be an integer in 1..${PLUGIN_UI_SANDBOX_MAX_SCRIPT_BYTES}`,
    );
  }
  if (!Array.isArray(sandbox.targets) || sandbox.targets.length < 1 || sandbox.targets.length > 2) {
    throw new Error(`${path}.targets: must contain 1..2 targets`);
  }
  const targetSeen = new Set();
  for (const target of sandbox.targets) {
    if (!TARGET_SET.has(target) || targetSeen.has(target)) {
      throw new Error(`${path}.targets: invalid or duplicate target ${String(target)}`);
    }
    targetSeen.add(target);
  }
  const bridgeVersion =
    sandbox.bridge_version === undefined
      ? PLUGIN_UI_SANDBOX_BRIDGE_VERSION
      : sandbox.bridge_version;
  parseBridgeVersion(bridgeVersion, `${path}.bridge_version`);
  if (bridgeVersion.length > 16) {
    throw new Error(`${path}.bridge_version: must be at most 16 characters`);
  }

  if (
    !Array.isArray(sandbox.required_capabilities) ||
    sandbox.required_capabilities.length < 1 ||
    sandbox.required_capabilities.length > 16
  ) {
    throw new Error(`${path}.required_capabilities: must contain 1..16 capabilities`);
  }
  const capSeen = new Set();
  for (const cap of sandbox.required_capabilities) {
    if (typeof cap !== "string" || !SUPPORTED_CAP_SET.has(cap) || capSeen.has(cap)) {
      throw new Error(`${path}.required_capabilities: unsupported or duplicate capability ${String(cap)}`);
    }
    capSeen.add(cap);
  }
  if (!DATA_SOURCE_SET.has(sandbox.data_source)) {
    throw new Error(`${path}.data_source: must be 'task_summary' or 'backend_rpc'`);
  }
  const allowedActions = sandbox.allowed_actions === undefined ? [] : sandbox.allowed_actions;
  if (!Array.isArray(allowedActions) || allowedActions.length > 4) {
    throw new Error(`${path}.allowed_actions: must be an array of <= 4 items`);
  }
  const actionSeen = new Set();
  for (const action of allowedActions) {
    if (!ALLOWED_ACTION_SET.has(action) || actionSeen.has(action)) {
      throw new Error(`${path}.allowed_actions: invalid or duplicate action ${String(action)}`);
    }
    actionSeen.add(action);
    if (!capSeen.has(ACTION_TO_CAP[action])) {
      throw new Error(`${path}.allowed_actions: '${action}' requires capability '${ACTION_TO_CAP[action]}'`);
    }
  }
  if (sandbox.data_source === "task_summary") {
    if (!isPlainObject(sandbox.summary_fields)) {
      throw new Error(`${path}.summary_fields: required when data_source='task_summary'`);
    }
    for (const k of Object.keys(sandbox.summary_fields)) {
      if (k !== "fields" && k !== "attributes") {
        throw new Error(`${path}.summary_fields.${k}: unexpected key`);
      }
    }
    const fields = sandbox.summary_fields.fields ?? [];
    const attrs = sandbox.summary_fields.attributes ?? [];
    if (!Array.isArray(fields) || !Array.isArray(attrs)) {
      throw new Error(`${path}.summary_fields: fields and attributes must be arrays`);
    }
    if (fields.length === 0 && attrs.length === 0) {
      throw new Error(`${path}.summary_fields: must declare at least one field or attribute`);
    }
    if (attrs.length > PLUGIN_UI_SANDBOX_MAX_SUMMARY_ATTRIBUTES) {
      throw new Error(`${path}.summary_fields.attributes: exceeds ${PLUGIN_UI_SANDBOX_MAX_SUMMARY_ATTRIBUTES}`);
    }
    const fSeen = new Set();
    for (const f of fields) {
      if (!SUMMARY_FIELD_SET.has(f) || fSeen.has(f)) {
        throw new Error(`${path}.summary_fields.fields: invalid or duplicate field ${String(f)}`);
      }
      fSeen.add(f);
    }
    const aSeen = new Set();
    for (const a of attrs) {
      if (typeof a !== "string" || a.startsWith("_") || a === "*" || !ATTR_NAME_RE.test(a) || aSeen.has(a)) {
        throw new Error(`${path}.summary_fields.attributes: invalid or duplicate attribute ${String(a)}`);
      }
      aSeen.add(a);
    }
    if (!capSeen.has("summary.read")) {
      throw new Error(`${path}.required_capabilities: must include 'summary.read'`);
    }
    if (
      capSeen.has("rpc.read_only") ||
      capSeen.has("action.invoke_rpc") ||
      capSeen.has("image.analyze_read_only") ||
      capSeen.has("overlay.heatmap_2d") ||
      actionSeen.has("invoke_rpc") ||
      actionSeen.has("analyze_image")
    ) {
      throw new Error(`${path}: task_summary panels cannot use backend RPC or image analysis capabilities`);
    }
  } else {
    if (sandbox.summary_fields !== undefined && sandbox.summary_fields !== null) {
      throw new Error(`${path}.summary_fields: not allowed when data_source='backend_rpc'`);
    }
    if (!capSeen.has("rpc.read_only") && !capSeen.has("image.analyze_read_only")) {
      throw new Error(`${path}.required_capabilities: must include 'rpc.read_only' or 'image.analyze_read_only'`);
    }
    if (capSeen.has("summary.read")) {
      throw new Error(`${path}: backend_rpc panels cannot request 'summary.read'`);
    }
  }
  return {
    entry,
    media_type: mediaType,
    sha256: sandbox.sha256,
    size_bytes: sandbox.size_bytes,
    targets: [...sandbox.targets],
    bridge_version: bridgeVersion,
    required_capabilities: [...sandbox.required_capabilities],
    data_source: sandbox.data_source,
    summary_fields: sandbox.summary_fields ?? null,
    allowed_actions: [...allowedActions],
  };
}

function validateEventId(val, path) {
  if (typeof val !== "string" || !EVENT_ID_RE.test(val)) {
    throw new Error(`${path}: invalid event_id`);
  }
  return val;
}

function validateActionRef(val, path) {
  if (typeof val !== "string" || !ACTION_REF_RE.test(val)) {
    throw new Error(`${path}: invalid action_ref`);
  }
  return val;
}

function validateSandboxNode(node, depth, counter, path) {
  if (depth > PLUGIN_UI_SANDBOX_TREE_MAX_DEPTH) {
    throw new Error(`${path}: exceeds max depth ${PLUGIN_UI_SANDBOX_TREE_MAX_DEPTH}`);
  }
  counter.count += 1;
  if (counter.count > PLUGIN_UI_SANDBOX_TREE_MAX_NODES) {
    throw new Error(`${path}: exceeds max nodes ${PLUGIN_UI_SANDBOX_TREE_MAX_NODES}`);
  }
  if (!isPlainObject(node)) {
    throw new Error(`${path}: node must be an object`);
  }
  const { type } = node;
  if (type === "stack") {
    for (const k of Object.keys(node)) {
      if (!["type", "direction", "gap", "children"].includes(k)) {
        throw new Error(`${path}.${k}: unexpected key`);
      }
    }
    const direction = node.direction ?? "vertical";
    const gap = node.gap ?? "sm";
    if (!["vertical", "horizontal"].includes(direction)) throw new Error(`${path}.direction: invalid`);
    if (!["none", "xs", "sm", "md"].includes(gap)) throw new Error(`${path}.gap: invalid`);
    if (!Array.isArray(node.children)) throw new Error(`${path}.children: must be an array`);
    return {
      type: "stack",
      direction,
      gap,
      children: node.children.map((c, i) =>
        validateSandboxNode(c, depth + 1, counter, `${path}.children[${i}]`),
      ),
    };
  }
  if (type === "text") {
    for (const k of Object.keys(node)) {
      if (!["type", "text", "tone", "mono", "muted"].includes(k)) throw new Error(`${path}.${k}: unexpected key`);
    }
    const tone = node.tone ?? "neutral";
    const mono = node.mono ?? false;
    const muted = node.muted ?? false;
    if (!TONE_SET.has(tone)) throw new Error(`${path}.tone: invalid`);
    if (typeof mono !== "boolean" || typeof muted !== "boolean") throw new Error(`${path}: mono/muted must be boolean`);
    return { type: "text", text: validateText(node.text, 1024, `${path}.text`, true), tone, mono, muted };
  }
  if (type === "badge") {
    for (const k of Object.keys(node)) {
      if (!["type", "label", "tone"].includes(k)) throw new Error(`${path}.${k}: unexpected key`);
    }
    const tone = node.tone ?? "neutral";
    if (!TONE_SET.has(tone)) throw new Error(`${path}.tone: invalid`);
    return { type: "badge", label: validateText(node.label, 64, `${path}.label`), tone };
  }
  if (type === "diff_text") {
    for (const k of Object.keys(node)) {
      if (!["type", "segments"].includes(k)) throw new Error(`${path}.${k}: unexpected key`);
    }
    if (!Array.isArray(node.segments) || node.segments.length > 256) {
      throw new Error(`${path}.segments: must be array of <= 256`);
    }
    return {
      type: "diff_text",
      segments: node.segments.map((seg, i) => {
        const sp = `${path}.segments[${i}]`;
        if (!isPlainObject(seg) || !DIFF_KIND_SET.has(seg.kind)) throw new Error(`${sp}: invalid segment`);
        for (const k of Object.keys(seg)) {
          if (!["kind", "text", "replacement", "accepted", "event_id"].includes(k)) {
            throw new Error(`${sp}.${k}: unexpected key`);
          }
        }
        if (typeof seg.text !== "string" || seg.text.length > 512 || hasControlChars(seg.text, true)) {
          throw new Error(`${sp}.text: invalid`);
        }
        const out = { kind: seg.kind, text: seg.text };
        if (seg.replacement !== undefined && seg.replacement !== null) {
          if (typeof seg.replacement !== "string" || seg.replacement.length > 512 || hasControlChars(seg.replacement, true)) {
            throw new Error(`${sp}.replacement: invalid`);
          }
          out.replacement = seg.replacement;
        }
        if (seg.accepted !== undefined && seg.accepted !== null) {
          if (typeof seg.accepted !== "boolean") throw new Error(`${sp}.accepted: must be boolean`);
          out.accepted = seg.accepted;
        }
        if (seg.event_id !== undefined && seg.event_id !== null) {
          out.event_id = validateEventId(seg.event_id, `${sp}.event_id`);
        }
        return out;
      }),
    };
  }
  if (type === "input") {
    for (const k of Object.keys(node)) {
      if (
        ![
          "type",
          "label",
          "value",
          "placeholder",
          "input_type",
          "min",
          "max",
          "step",
          "event_id",
          "disabled",
        ].includes(k)
      ) {
        throw new Error(`${path}.${k}: unexpected key`);
      }
    }
    const inputType = node.input_type ?? "text";
    const disabled = node.disabled ?? false;
    const value = node.value ?? "";
    if (!INPUT_KIND_SET.has(inputType)) throw new Error(`${path}.input_type: invalid`);
    if (typeof disabled !== "boolean") throw new Error(`${path}.disabled: invalid`);
    if (typeof value !== "string" || value.length > 512 || hasControlChars(value)) throw new Error(`${path}.value: invalid`);
    const out = {
      type: "input",
      input_type: inputType,
      value,
      event_id: validateEventId(node.event_id, `${path}.event_id`),
      disabled,
    };
    for (const bk of ["min", "max", "step"]) {
      if (node[bk] !== undefined && node[bk] !== null) {
        if (typeof node[bk] !== "number" || !Number.isFinite(node[bk])) {
          throw new Error(`${path}.${bk}: must be finite number`);
        }
        out[bk] = node[bk];
      }
    }
    if (node.label !== undefined && node.label !== null) out.label = validateText(node.label, 64, `${path}.label`);
    if (node.placeholder !== undefined && node.placeholder !== null) {
      out.placeholder = validateText(node.placeholder, 96, `${path}.placeholder`);
    }
    return out;
  }
  if (type === "select") {
    for (const k of Object.keys(node)) {
      if (!["type", "label", "value", "options", "event_id", "disabled"].includes(k)) {
        throw new Error(`${path}.${k}: unexpected key`);
      }
    }
    if (!Array.isArray(node.options) || node.options.length > 128) throw new Error(`${path}.options: invalid`);
    const options = node.options.map((o, i) => {
      const op = `${path}.options[${i}]`;
      if (!isPlainObject(o) || typeof o.value !== "string" || o.value.length > 128 || hasControlChars(o.value)) {
        throw new Error(`${op}: invalid`);
      }
      return { value: o.value, label: validateText(o.label, 80, `${op}.label`) };
    });
    const value = node.value ?? "";
    const disabled = node.disabled ?? false;
    if (typeof value !== "string" || value.length > 128 || hasControlChars(value)) throw new Error(`${path}.value: invalid`);
    if (typeof disabled !== "boolean") throw new Error(`${path}.disabled: invalid`);
    const out = {
      type: "select",
      value,
      options,
      event_id: validateEventId(node.event_id, `${path}.event_id`),
      disabled,
    };
    if (node.label !== undefined && node.label !== null) out.label = validateText(node.label, 64, `${path}.label`);
    return out;
  }
  if (type === "checkbox") {
    for (const k of Object.keys(node)) {
      if (!["type", "label", "checked", "event_id", "disabled"].includes(k)) throw new Error(`${path}.${k}: unexpected key`);
    }
    if (typeof node.checked !== "boolean") throw new Error(`${path}.checked: must be boolean`);
    const disabled = node.disabled ?? false;
    if (typeof disabled !== "boolean") throw new Error(`${path}.disabled: must be boolean`);
    return {
      type: "checkbox",
      label: validateText(node.label, 80, `${path}.label`),
      checked: node.checked,
      event_id: validateEventId(node.event_id, `${path}.event_id`),
      disabled,
    };
  }
  if (type === "button") {
    for (const k of Object.keys(node)) {
      if (!["type", "label", "style", "event_id", "disabled"].includes(k)) throw new Error(`${path}.${k}: unexpected key`);
    }
    const style = node.style ?? "default";
    const disabled = node.disabled ?? false;
    if (!BUTTON_STYLE_SET.has(style)) throw new Error(`${path}.style: invalid`);
    if (typeof disabled !== "boolean") throw new Error(`${path}.disabled: invalid`);
    return {
      type: "button",
      label: validateText(node.label, 64, `${path}.label`),
      style,
      event_id: validateEventId(node.event_id, `${path}.event_id`),
      disabled,
    };
  }
  if (type === "list") {
    for (const k of Object.keys(node)) {
      if (!["type", "items", "empty_text"].includes(k)) throw new Error(`${path}.${k}: unexpected key`);
    }
    if (!Array.isArray(node.items) || node.items.length > 200) throw new Error(`${path}.items: invalid`);
    const items = node.items.map((item, i) => {
      const ip = `${path}.items[${i}]`;
      if (!isPlainObject(item)) throw new Error(`${ip}: must be object`);
      const tone = item.tone ?? "neutral";
      const selected = item.selected ?? false;
      if (!TONE_SET.has(tone) || typeof selected !== "boolean") throw new Error(`${ip}: invalid`);
      const out = {
        id: validateText(item.id, 128, `${ip}.id`),
        title: validateText(item.title, 128, `${ip}.title`),
        selected,
        tone,
      };
      if (item.subtitle !== undefined && item.subtitle !== null) out.subtitle = validateText(item.subtitle, 160, `${ip}.subtitle`);
      if (item.badge !== undefined && item.badge !== null) out.badge = validateText(item.badge, 48, `${ip}.badge`);
      if (item.event_id !== undefined && item.event_id !== null) out.event_id = validateEventId(item.event_id, `${ip}.event_id`);
      return out;
    });
    const out = { type: "list", items };
    if (node.empty_text !== undefined && node.empty_text !== null) out.empty_text = validateText(node.empty_text, 160, `${path}.empty_text`);
    return out;
  }
  if (type === "table") {
    for (const k of Object.keys(node)) {
      if (!["type", "columns", "rows", "empty_text"].includes(k)) throw new Error(`${path}.${k}: unexpected key`);
    }
    if (!Array.isArray(node.columns) || node.columns.length < 1 || node.columns.length > 12) {
      throw new Error(`${path}.columns: must contain 1..12 columns`);
    }
    const colKeys = new Set();
    const columns = node.columns.map((c, i) => {
      const cp = `${path}.columns[${i}]`;
      if (!isPlainObject(c)) throw new Error(`${cp}: must be object`);
      const key = validateText(c.key, 64, `${cp}.key`);
      if (colKeys.has(key)) throw new Error(`${cp}.key: duplicate`);
      colKeys.add(key);
      const align = c.align ?? "left";
      const mono = c.mono ?? false;
      if (!["left", "right", "center"].includes(align) || typeof mono !== "boolean") throw new Error(`${cp}: invalid`);
      return { key, label: validateText(c.label, 64, `${cp}.label`), align, mono };
    });
    const rawRows = node.rows ?? [];
    if (!Array.isArray(rawRows) || rawRows.length > 200) throw new Error(`${path}.rows: invalid`);
    const rows = rawRows.map((r, i) => {
      const rp = `${path}.rows[${i}]`;
      if (!isPlainObject(r) || !isPlainObject(r.cells)) throw new Error(`${rp}: invalid`);
      const cells = {};
      for (const [ck, cv] of Object.entries(r.cells)) {
        if (!colKeys.has(ck)) throw new Error(`${rp}.cells.${ck}: undeclared column`);
        if (cv === null || typeof cv === "boolean" || (typeof cv === "number" && Number.isFinite(cv))) {
          cells[ck] = cv;
        } else if (typeof cv === "string" && cv.length <= 256 && !hasControlChars(cv)) {
          cells[ck] = cv;
        } else {
          throw new Error(`${rp}.cells.${ck}: invalid value`);
        }
      }
      const out = {
        id: validateText(r.id, 128, `${rp}.id`),
        cells,
        selected: Boolean(r.selected),
      };
      if (r.event_id !== undefined && r.event_id !== null) out.event_id = validateEventId(r.event_id, `${rp}.event_id`);
      if (r.cell_events !== undefined && r.cell_events !== null) {
        if (!isPlainObject(r.cell_events)) throw new Error(`${rp}.cell_events: must be object`);
        const ce = {};
        for (const [ck, ev] of Object.entries(r.cell_events)) {
          if (!colKeys.has(ck)) throw new Error(`${rp}.cell_events.${ck}: undeclared column`);
          ce[ck] = validateEventId(ev, `${rp}.cell_events.${ck}`);
        }
        out.cell_events = ce;
      }
      return out;
    });
    const out = { type: "table", columns, rows };
    if (node.empty_text !== undefined && node.empty_text !== null) out.empty_text = validateText(node.empty_text, 160, `${path}.empty_text`);
    return out;
  }
  if (type === "divider") return { type: "divider" };
  if (type === "empty") {
    const out = { type: "empty", title: validateText(node.title, 80, `${path}.title`) };
    if (node.description !== undefined && node.description !== null) {
      out.description = validateText(node.description, 240, `${path}.description`);
    }
    return out;
  }
  if (type === "alert") {
    const tone = node.tone ?? "info";
    if (!ALERT_TONE_SET.has(tone)) throw new Error(`${path}.tone: invalid`);
    const out = { type: "alert", tone, title: validateText(node.title, 80, `${path}.title`) };
    if (node.message !== undefined && node.message !== null) {
      out.message = validateText(node.message, 240, `${path}.message`, true);
    }
    return out;
  }
  throw new Error(`${path}.type: unsupported sandbox node type '${String(type)}'`);
}

function validateAnalysisParam(value, path) {
  if (value === null || typeof value === "string" || typeof value === "boolean" || Number.isFinite(value)) {
    return;
  }
  if (!Array.isArray(value) && !isPlainObject(value)) {
    throw new Error(`${path}: must contain only finite JSON values`);
  }
  for (const key of Object.keys(value)) validateAnalysisParam(value[key], `${path}.${key}`);
}

export function validateSandboxUiTree(payload) {
  if (!isPlainObject(payload)) throw new Error("sandbox UI payload must be an object");
  for (const k of Object.keys(payload)) {
    if (!["protocol", "root", "host_actions", "heatmap_display"].includes(k)) {
      throw new Error(`sandbox UI payload has unexpected key: ${k}`);
    }
  }
  if (payload.protocol !== PLUGIN_UI_SANDBOX_UI_PROTOCOL) {
    throw new Error(`sandbox UI protocol must be '${PLUGIN_UI_SANDBOX_UI_PROTOCOL}'`);
  }
  const root = validateSandboxNode(payload.root, 1, { count: 0 }, "root");
  const { host_actions: rawActions = [] } = payload;
  if (!Array.isArray(rawActions) || rawActions.length > PLUGIN_UI_SANDBOX_MAX_HOST_ACTIONS) {
    throw new Error(`host_actions must be an array of <= ${PLUGIN_UI_SANDBOX_MAX_HOST_ACTIONS}`);
  }
  const seenIds = new Set();
  const hostActions = rawActions.map((act, i) => {
    const ap = `host_actions[${i}]`;
    if (!isPlainObject(act)) throw new Error(`${ap}: must be object`);
    assertAllowedKeys(act, act.kind === "analyze_image" ? ANALYZE_IMAGE_KEYS : ACTION_REF_KEYS, ap);
    const id = validateText(act.id, 64, `${ap}.id`);
    if (seenIds.has(id)) throw new Error(`${ap}.id: duplicate`);
    seenIds.add(id);
    const { style = "default", disabled = false } = act;
    if (!BUTTON_STYLE_SET.has(style) || typeof disabled !== "boolean") throw new Error(`${ap}: invalid`);
    if (act.kind === "analyze_image") {
      const modelId = validateText(act.model_id, 128, `${ap}.model_id`);
      const { target = {}, params = {} } = act;
      if (!isPlainObject(target)) throw new Error(`${ap}.target: must be an object`);
      const keys = Object.keys(target);
      if (keys.length > PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTION_GROUPS) {
        throw new Error(`${ap}.target: must have <= ${PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTION_GROUPS} keys`);
      }
      for (const key of keys) {
        validatePluginUiIdentifier(key, `${ap}.target key`);
        validateText(target[key], 128, `${ap}.target.${key}`);
      }
      if (!isPlainObject(params)) throw new Error(`${ap}.params: must be an object`);
      if (act.params !== undefined) validateAnalysisParam(params, `${ap}.params`);
      return {
        id,
        label: validateText(act.label, 64, `${ap}.label`),
        kind: "analyze_image",
        model_id: modelId,
        target,
        params,
        style,
        disabled,
      };
    }
    return {
      id,
      label: validateText(act.label, 64, `${ap}.label`),
      action_ref: validateActionRef(act.action_ref, `${ap}.action_ref`),
      style,
      disabled,
    };
  });
  const out = { protocol: PLUGIN_UI_SANDBOX_UI_PROTOCOL, root, host_actions: hostActions };
  if (payload.heatmap_display === null) {
    out.heatmap_display = null;
  } else if (payload.heatmap_display !== undefined) {
    const hd = payload.heatmap_display;
    if (!isPlainObject(hd)) throw new Error("heatmap_display must be an object or null");
    assertAllowedKeys(hd, HEATMAP_DISPLAY_KEYS, "heatmap_display");
    const resultRef = validateActionRef(hd.result_ref, "heatmap_display.result_ref");
    if (typeof hd.visible !== "boolean") throw new Error("heatmap_display.visible must be boolean");
    const { colormap = "inferno", opacity = 0.55 } = hd;
    if (!PLUGIN_UI_HEATMAP_COLORMAPS.includes(colormap)) throw new Error("heatmap_display.colormap is invalid");
    if (typeof opacity !== "number" || !Number.isFinite(opacity) || opacity < 0 || opacity > 1) {
      throw new Error("heatmap_display.opacity must be in [0, 1]");
    }
    out.heatmap_display = { result_ref: resultRef, visible: hd.visible, colormap, opacity };
  }
  const json = JSON.stringify(out);
  const byteLen =
    typeof TextEncoder !== "undefined" ? new TextEncoder().encode(json).length : json.length;
  if (byteLen > PLUGIN_UI_SANDBOX_TREE_MAX_BYTES) {
    throw new Error(`sandbox UI payload exceeds ${PLUGIN_UI_SANDBOX_TREE_MAX_BYTES} bytes`);
  }
  return out;
}

/**
 * Runtime helper for prebuilt panel.worker.js scripts running inside YOAO's isolated Worker.
 * Works in browser Web Workers without Node APIs.
 */
export function createSandboxPanel(handlers, workerScope = globalThis) {
  let state = null;
  let initInfo = null;
  let disposed = false;

  const listener = (event) => {
    if (disposed) return;
    const msg = event?.data;
    if (!msg || typeof msg !== "object") return;
    try {
      if (msg.type === "host:init") {
        initInfo = msg.payload ?? {};
        if (typeof handlers.onInit === "function") {
          state = handlers.onInit(initInfo);
        }
        workerScope.postMessage({
          type: "worker:ready",
          payload: { bridge_version: PLUGIN_UI_SANDBOX_BRIDGE_VERSION, request_ids: true },
        });
        return;
      }
      if (msg.type === "host:ping") {
        workerScope.postMessage({ type: "worker:pong", requestId: msg.requestId });
        return;
      }
      if (msg.type === "host:context" || msg.type === "host:ui_event") {
        const handler = msg.type === "host:context" ? handlers.onContext : handlers.onEvent;
        const result = handler(msg.payload, state, initInfo);
        if (disposed) return;
        if (result == null) {
          if (msg.requestId !== undefined) {
            workerScope.postMessage({ type: "worker:ack", requestId: msg.requestId });
          }
          return;
        }
        const update = typeof result === "object" && "state" in result && "tree" in result;
        const tree = validateSandboxUiTree(update ? result.tree : result);
        if (update) state = result.state;
        workerScope.postMessage({ type: "worker:render", requestId: msg.requestId, payload: tree });
        return;
      }
      if (msg.type === "host:dispose") {
        disposed = true;
        if (typeof handlers.onDispose === "function") {
          handlers.onDispose(state);
        }
      }
    } catch (err) {
      workerScope.postMessage({
        type: "worker:error",
        payload: { message: err instanceof Error ? err.message : String(err) },
      });
    }
  };

  workerScope.addEventListener("message", listener);
  return {
    dispose() {
      disposed = true;
      workerScope.removeEventListener("message", listener);
    },
  };
}

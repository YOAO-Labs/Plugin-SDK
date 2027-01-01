import { createHash } from "node:crypto";
import { validatePluginUiManifest } from "./ui-view.mjs";

export const EXTENSION_MANIFEST_SCHEMA = "yoao-extension-manifest/v1";
export const INFERENCE_PROTOCOL_VERSION = "yoao-inference/v2";
export const INFERENCE_WIRE_PROTOCOL_VERSION = "2.0";
export const FORMAT_ADAPTER_PROTOCOL_VERSION = "yoao-format-adapter/stdio-v1";
export const ALLOWED_ICON_EXTENSIONS = Object.freeze([".png", ".webp", ".svg"]);
export const MAX_ICON_BYTES = 65536;
const ALLOWED_ICON_EXTENSION_SET = new Set(ALLOWED_ICON_EXTENSIONS);

export const INFERENCE_EXECUTION_MODES = Object.freeze(["container", "direct", "uv_venv"]);
export const TARGET_OS_VALUES = Object.freeze(["linux", "darwin", "windows"]);
export const TARGET_ARCH_VALUES = Object.freeze(["amd64", "arm64"]);
export const TARGET_DEVICE_VALUES = Object.freeze(["cpu", "cuda", "mps", "rocm"]);
export const TARGET_EXECUTION_MODES = Object.freeze(["container", "uv_venv"]);
const NON_REDISTRIBUTABLE_LICENSES = new Set(["unverified", "restricted", "proprietary"]);
export const INFERENCE_TASK_VALUES = Object.freeze([
  "detect",
  "segment",
  "classify",
  "pose",
  "obb",
  "ocr",
  "doc_layout",
  "tracker",
  "interactive_seg",
]);
export const INFERENCE_CAPABILITIES = Object.freeze([
  "inference",
  "detection",
  "segmentation",
  "interactive",
  "video_tracking",
  "ocr",
  "classification",
  "obb",
  "pose",
  "doc_layout",
  "managed_models",
  "managed_evaluation",
]);

const PROTOCOLS_BY_POINT = Object.freeze({
  inference: Object.freeze([INFERENCE_PROTOCOL_VERSION]),
  format_adapter: Object.freeze([FORMAT_ADAPTER_PROTOCOL_VERSION]),
  trainer: Object.freeze(["yoao-trainer/v1"]),
  theme: Object.freeze(["yoao-theme/v1"]),
  workbench: Object.freeze(["yoao-workbench/v1"]),
});

const CAPABILITIES_BY_POINT = Object.freeze({
  inference: new Set(INFERENCE_CAPABILITIES),
  format_adapter: new Set(["import", "export"]),
  trainer: new Set(["train", "evaluate", "preview", "export_weights"]),
  theme: new Set(["light", "dark", "theme.light", "theme.dark", "wcag-aa"]),
  workbench: new Set(["workbench_panel"]),
});

const TOP_LEVEL_MANIFEST_KEYS = new Set([
  "manifest_schema",
  "extension_point",
  "plugin_id",
  "version",
  "display_name",
  "description",
  "homepage",
  "publisher",
  "license",
  "protocol_version",
  "entrypoint",
  "capabilities",
  "resource",
  "extension",
  "ui",
  "artifact",
  "icon",
]);
const INFERENCE_TASKS = new Set(INFERENCE_TASK_VALUES);
const INFERENCE_EXTENSION_KEYS = new Set([
  "execution_mode",
  "models",
  "pools",
  "compute",
  "sdk_compatibility",
  "asset_manifest_sha256",
  "allowed_asset_sources",
  "managed_model_compatibility",
  "python_version",
  "lockfile",
  "lockfile_sha256",
  "target_artifacts",
  "runtime_targets",
  "weights",
  "weight_plan",
]);
const RUNTIME_TARGET_KEYS = new Set([
  "execution_mode",
  "os",
  "arch",
  "device",
  "entrypoint",
  "resource",
  "gpu_memory_mb",
  "extras",
  "system_dependencies",
  "capabilities",
  "models",
  "managed_model_compatibility",
  "asset_manifest_sha256",
  "weight_plan",
]);
const CATALOG_WEIGHT_KEYS = new Set([
  "id",
  "path",
  "size_bytes",
  "sha256",
  "license",
  "redistributable",
  "auth_scope",
  "license_terms",
  "source_url",
  "acquisition_instructions",
]);
const CATALOG_TARGET_KEYS = new Set([
  "os",
  "arch",
  "device",
  "execution_mode",
  "python_version",
  "artifact",
  "lockfile",
  "lockfile_sha256",
  "entrypoint",
  "weights",
]);
const CATALOG_ARTIFACTS_KEYS = new Set([
  "schema_version",
  "python_version",
  "lockfile",
  "lockfile_sha256",
  "artifact",
  "entrypoint",
  "models",
  "weights",
  "target_artifacts",
]);
const LEGACY_FLAT_INFERENCE_KEYS = new Set([
  "models",
  "pools",
  "compute",
  "sdk_compatibility",
  "asset_manifest_sha256",
  "allowed_asset_sources",
  "managed_model_compatibility",
  "execution_mode",
]);
const MODEL_KEYS = new Set([
  "id",
  "task",
  "is_interactive",
  "supported_prompts",
  "supported_inputs",
  "supported_geometric_outputs",
]);
const COMPUTE_KEYS = new Set(["device", "gpu_memory_mb"]);
const COMPAT_KEYS = new Set(["framework", "format", "runtime_device"]);

const FORMAT_ADAPTER_MEDIA_TYPES = new Set(["image", "video", "lidar"]);
const BUILTIN_FORMAT_IDS = new Set([
  "native_json",
  "coco",
  "yolo",
  "yolo-det",
  "yolo-obb",
  "yolo-seg",
  "label-studio-brush",
  "binary-png",
  "indexed-png",
  "video_json",
  "yolo-frames-det",
  "yolo-frames-seg",
  "coco-frames-seg",
  "davis",
  "youtube-vos",
  "mots",
  "mot",
  "kitti",
  "nuscenes",
  "coco-multicamera",
  "pointmask",
  "voc",
]);
const BUILTIN_FORMAT_GROUPS = new Set(["yolo", "coco", "png-mask", "mot", "native-json"]);
const FORMAT_ADAPTER_STDIO_V1_EXTENSION_KEYS = new Set([
  "format_id",
  "adapter_version",
  "manifest_version",
  "group",
  "group_label",
  "group_description",
  "media_types",
  "import",
  "export",
]);
const FORMAT_ADAPTER_IMPORT_KEYS = new Set(["accept", "options"]);
const FORMAT_ADAPTER_EXPORT_KEYS = new Set(["options", "includes_media"]);
const OPTION_SCHEMA_TOP_KEYS = new Set([
  "type",
  "properties",
  "required",
  "additionalProperties",
  "title",
  "description",
]);
const OPTION_SCHEMA_PROP_KEYS = new Set([
  "type",
  "title",
  "description",
  "default",
  "minLength",
  "maxLength",
  "minimum",
  "maximum",
  "enum",
]);
const OPTION_SCHEMA_SCALAR_TYPES = new Set(["string", "integer", "boolean"]);
const MAX_OPTION_SCHEMA_BYTES = 8192;
const MAX_OPTION_SCHEMA_PROPERTIES = 8;
const MAX_OPTION_SCHEMA_ENUM = 32;

const PLUGIN_ID_RE = /^[a-z0-9]+(?:[._-][a-z0-9]+)*$/;
const FORMAT_ID_RE = /^[a-z][a-z0-9_-]{1,63}$/;
const GROUP_ID_RE = /^[a-z][a-z0-9_-]{0,63}$/;
const ACCEPT_EXT_RE = /^\.[a-zA-Z0-9][a-zA-Z0-9._-]{0,31}$/;
const ACCEPT_MIME_RE = /^[a-z0-9][a-z0-9.+-]*\/(\*|[a-z0-9][a-z0-9.+_-]*)$/;
const OCI_DIGEST_RE =
  /^[a-z0-9]+(?:[._-][a-z0-9]+)*(?::[0-9]+)?(?:\/[a-z0-9]+(?:[._-][a-z0-9]+)*)*(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127})?@sha256:[0-9a-f]{64}$/;
const SHA256_HEX_RE = /^[0-9a-f]{64}$/;
const ENTRYPOINT_HEAD_RE = /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$/;
const NUMERIC_HOST_RE = /^(?:[0-9]+|0[xX][0-9a-fA-F]+)(?:\.(?:[0-9]+|0[xX][0-9a-fA-F]+)){0,3}$/;
const IPV4_RE = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;
const SHELL_EXECUTABLES = new Set(["sh", "bash", "dash", "ash", "zsh", "ksh", "fish"]);

function assertPlainObject(value, label) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${label} must be a JSON object`);
  }
}

function assertAllowedKeys(obj, allowed, label) {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new Error(`${label} contains unexpected key: ${key}`);
    }
  }
}

function hasControlChars(value) {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) {
      return true;
    }
  }
  return false;
}

function validatePrintableText(value, maxLength, label) {
  if (typeof value !== "string") {
    throw new Error(`${label} must be a string`);
  }
  const cleaned = value.trim();
  if (!cleaned || cleaned.length > maxLength || hasControlChars(value)) {
    throw new Error(`${label} must be 1..${maxLength} printable characters`);
  }
}

function isForbiddenIpv4(octets) {
  const [a, b, c] = octets;
  if (a === 0) return true;
  if (a === 10) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  if (a === 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 0 && c === 0) return true;
  if (a === 192 && b === 0 && c === 2) return true;
  if (a === 192 && b === 168) return true;
  if (a === 198 && (b === 18 || b === 19)) return true;
  if (a === 198 && b === 51 && c === 100) return true;
  if (a === 203 && b === 0 && c === 113) return true;
  if (a >= 224) return true;
  return false;
}

function parseIpv6Bytes(raw) {
  const ip = raw.startsWith("[") && raw.endsWith("]") ? raw.slice(1, -1) : raw;
  const parts = ip.split("::");
  if (parts.length > 2) return null;
  const parseSide = (side) => {
    if (!side) return [];
    const tokens = side.split(":");
    const words = [];
    for (let i = 0; i < tokens.length; i += 1) {
      const tok = tokens[i];
      if (tok.includes(".")) {
        if (i !== tokens.length - 1) return null;
        const m = IPV4_RE.exec(tok);
        if (!m) return null;
        const octs = m.slice(1).map((n) => Number(n));
        if (octs.some((n) => n > 255)) return null;
        words.push((octs[0] << 8) | octs[1], (octs[2] << 8) | octs[3]);
      } else {
        if (!/^[0-9a-fA-F]{1,4}$/.test(tok)) return null;
        words.push(parseInt(tok, 16));
      }
    }
    return words;
  };
  const left = parseSide(parts[0]);
  const right = parts.length === 2 ? parseSide(parts[1]) : [];
  if (left === null || right === null) return null;
  if (parts.length === 1 && left.length !== 8) return null;
  if (parts.length === 2 && left.length + right.length >= 8) return null;
  const zeros = parts.length === 2 ? new Array(8 - left.length - right.length).fill(0) : [];
  return [...left, ...zeros, ...right];
}

function isForbiddenPublicHost(hostname) {
  const lowered = hostname.toLowerCase().replace(/\.+$/, "");
  if (!lowered || lowered === "localhost" || lowered.endsWith(".localhost")) {
    return true;
  }
  const m4 = IPV4_RE.exec(lowered);
  if (m4) {
    const octets = m4.slice(1).map((n) => Number(n));
    if (octets.some((n) => n > 255)) return true;
    return isForbiddenIpv4(octets);
  }
  if (NUMERIC_HOST_RE.test(lowered)) {
    return true;
  }
  if (lowered.includes(":")) {
    const words = parseIpv6Bytes(lowered);
    if (!words) return true;
    const isAllZero = words.every((w) => w === 0);
    const isLoopback = words.slice(0, 7).every((w) => w === 0) && words[7] === 1;
    if (isAllZero || isLoopback) return true;
    if (
      words.slice(0, 5).every((w) => w === 0) &&
      words[5] === 0xffff
    ) {
      const octets = [
        (words[6] >> 8) & 0xff,
        words[6] & 0xff,
        (words[7] >> 8) & 0xff,
        words[7] & 0xff,
      ];
      return isForbiddenIpv4(octets);
    }
    if ((words[0] & 0xfe00) === 0xfc00) return true;
    if ((words[0] & 0xffc0) === 0xfe80) return true;
    if ((words[0] & 0xff00) === 0xff00) return true;
    if (words[0] === 0x2001 && words[1] === 0x0db8) return true;
    if (words[0] < 0x2000 || words[0] > 0x3fff) return true;
  }
  return false;
}

function validateHomepage(value) {
  if (value === undefined || value === null) {
    return;
  }
  if (typeof value !== "string" || !value || value !== value.trim() || value.length > 255) {
    throw new Error("homepage must be a valid https:// URL up to 255 ASCII chars");
  }
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x21 || code > 0x7e) {
      throw new Error("homepage must be a valid https:// URL up to 255 ASCII chars");
    }
  }
  if (!value.startsWith("https://")) {
    throw new Error("homepage must be a public https:// URL");
  }
  const authority = value.slice("https://".length).split(/[/?#]/, 1)[0];
  if (!authority || authority.includes("@") || authority.endsWith(":")) {
    throw new Error("homepage must be a public https:// URL without userinfo or empty port");
  }
  let parsed;
  try {
    parsed = new URL(value);
  } catch {
    throw new Error("homepage must be a valid https:// URL");
  }
  if (parsed.protocol !== "https:" || !parsed.hostname || parsed.username || parsed.password) {
    throw new Error("homepage must be a public https:// URL");
  }
  if (parsed.port) {
    const portNum = Number(parsed.port);
    if (!Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      throw new Error("homepage port out of range");
    }
  }
  if (isForbiddenPublicHost(parsed.hostname)) {
    throw new Error("homepage must be a public https:// URL");
  }
}

function validateEntrypoint(entrypoint, point) {
  if (!Array.isArray(entrypoint) || entrypoint.length === 0 || entrypoint.length > 64) {
    throw new Error(`${point} manifest requires entrypoint with 1..64 arguments`);
  }
  for (const arg of entrypoint) {
    if (typeof arg !== "string" || !arg || !arg.trim() || /[\x00\r\n]/.test(arg)) {
      throw new Error("entrypoint arguments must be non-empty single-line strings");
    }
  }
  const head = entrypoint[0];
  if (!ENTRYPOINT_HEAD_RE.test(head) || SHELL_EXECUTABLES.has(head.toLowerCase())) {
    throw new Error("entrypoint must not invoke a shell");
  }
  if (
    head.toLowerCase().startsWith("python") &&
    entrypoint
      .slice(1)
      .some((arg) => arg === "-c" || (arg.startsWith("-") && !arg.startsWith("--") && arg.slice(1).includes("c")))
  ) {
    throw new Error("entrypoint must not invoke python -c");
  }
}

function validateResource(resource, point) {
  if (
    !resource ||
    typeof resource !== "object" ||
    Array.isArray(resource) ||
    Object.keys(resource).some((k) => k !== "memory_mb") ||
    !Number.isInteger(resource.memory_mb) ||
    resource.memory_mb < 16 ||
    resource.memory_mb > 65536
  ) {
    throw new Error(`${point} manifest requires resource.memory_mb in 16..65536`);
  }
}

function validateCanonicalUniqueStrings(values, label, { minLength = 0 } = {}) {
  if (!Array.isArray(values) || values.length < minLength) {
    throw new Error(`${label} must be an array with at least ${minLength} item(s)`);
  }
  const seen = new Set();
  for (const item of values) {
    if (typeof item !== "string" || !item || item.trim() !== item) {
      throw new Error(`${label} must contain nonempty canonical strings`);
    }
    if (seen.has(item)) {
      throw new Error(`${label} must not contain duplicates`);
    }
    seen.add(item);
  }
}

function validateSafeRelativePath(value, label, maxLength = 255) {
  validatePrintableText(value, maxLength, label);
  if (
    value !== value.trim() ||
    value.includes("\\") ||
    value.startsWith("/") ||
    value.startsWith("~") ||
    value.split("/").some((part) => part === "" || part === "." || part === "..")
  ) {
    throw new Error(`${label} must be a canonical relative POSIX path without traversal`);
  }
}

export function validateSafeIconPath(value, fieldName = "icon", maxLength = 128) {
  validatePrintableText(value, maxLength, fieldName);
  if (
    value !== value.trim() ||
    value.includes("\\") ||
    value.includes(":") ||
    value.includes("?") ||
    value.includes("#") ||
    value.startsWith("/") ||
    value.startsWith("~") ||
    value.endsWith("/")
  ) {
    throw new Error(
      `${fieldName} must be a canonical relative POSIX path without scheme, query, fragment, or traversal`,
    );
  }
  const parts = value.split("/");
  if (parts.some((part) => part === "" || part === "." || part === "..")) {
    throw new Error(`${fieldName} must be a canonical relative POSIX path without traversal`);
  }
  const filename = parts[parts.length - 1];
  const dotIndex = filename.lastIndexOf(".");
  if (dotIndex <= 0) {
    throw new Error(
      `${fieldName} must have a non-empty filename stem and .png, .webp, or .svg extension`,
    );
  }
  const stem = filename.slice(0, dotIndex);
  const suffix = filename.slice(dotIndex).toLowerCase();
  if (!stem.trim() || !ALLOWED_ICON_EXTENSION_SET.has(suffix)) {
    throw new Error(
      `${fieldName} must have a non-empty filename stem and .png, .webp, or .svg extension`,
    );
  }
  return value;
}

function validateCatalogWeight(entry, label) {
  assertPlainObject(entry, label);
  assertAllowedKeys(entry, CATALOG_WEIGHT_KEYS, label);
  validatePrintableText(entry.id, 255, `${label}.id`);
  validateSafeRelativePath(entry.path, `${label}.path`);
  if (entry.size_bytes !== undefined && entry.size_bytes !== null) {
    if (!Number.isInteger(entry.size_bytes) || entry.size_bytes < 0) {
      throw new Error(`${label}.size_bytes must be a non-negative integer`);
    }
  }
  if (entry.sha256 !== undefined && entry.sha256 !== null) {
    if (typeof entry.sha256 !== "string" || !SHA256_HEX_RE.test(entry.sha256)) {
      throw new Error(`${label}.sha256 must be a 64-char lowercase hex sha256`);
    }
  }
  const lic = entry.license === undefined ? "Apache-2.0" : entry.license;
  validatePrintableText(lic, 255, `${label}.license`);
  const redist = entry.redistributable === undefined ? true : entry.redistributable;
  if (typeof redist !== "boolean") {
    throw new Error(`${label}.redistributable must be a boolean`);
  }
  if (NON_REDISTRIBUTABLE_LICENSES.has(lic.trim().toLowerCase()) && redist) {
    throw new Error(`${label} with license ${lic} must set redistributable=false`);
  }
  for (const [k, maxLen] of [
    ["auth_scope", 128],
    ["license_terms", 512],
    ["source_url", 512],
    ["acquisition_instructions", 1024],
  ]) {
    if (entry[k] !== undefined && entry[k] !== null) {
      validatePrintableText(entry[k], maxLen, `${label}.${k}`);
    }
  }
}

function validateCatalogTargetArtifact(target, label) {
  assertPlainObject(target, label);
  assertAllowedKeys(target, CATALOG_TARGET_KEYS, label);
  const osName = target.os === undefined ? "linux" : target.os;
  if (!TARGET_OS_VALUES.includes(osName)) {
    throw new Error(`${label}.os unsupported: ${String(osName)}`);
  }
  if (!TARGET_ARCH_VALUES.includes(target.arch)) {
    throw new Error(`${label}.arch unsupported: ${String(target.arch)}`);
  }
  const dev = target.device === undefined ? "cpu" : target.device;
  if (!TARGET_DEVICE_VALUES.includes(dev)) {
    throw new Error(`${label}.device unsupported: ${String(dev)}`);
  }
  const mode = target.execution_mode === undefined ? "container" : target.execution_mode;
  if (!TARGET_EXECUTION_MODES.includes(mode)) {
    throw new Error(`${label}.execution_mode unsupported: ${String(mode)}`);
  }
  if (target.python_version !== undefined && target.python_version !== null) {
    validatePrintableText(target.python_version, 64, `${label}.python_version`);
  }
  if (target.artifact !== undefined && target.artifact !== null) {
    validatePrintableText(target.artifact, 512, `${label}.artifact`);
    if (/\s/.test(target.artifact)) {
      throw new Error(`${label}.artifact must not contain whitespace`);
    }
  }
  if (target.lockfile !== undefined && target.lockfile !== null) {
    validateSafeRelativePath(target.lockfile, `${label}.lockfile`);
  }
  if (target.lockfile_sha256 !== undefined && target.lockfile_sha256 !== null) {
    if (typeof target.lockfile_sha256 !== "string" || !SHA256_HEX_RE.test(target.lockfile_sha256)) {
      throw new Error(`${label}.lockfile_sha256 must be a 64-char lowercase hex sha256`);
    }
    if (!target.lockfile) {
      throw new Error(`${label}.lockfile_sha256 requires lockfile`);
    }
  }
  if (target.entrypoint !== undefined && target.entrypoint !== null) {
    validateEntrypoint(target.entrypoint, label);
  }
  if (target.weights !== undefined) {
    if (!Array.isArray(target.weights)) {
      throw new Error(`${label}.weights must be an array`);
    }
    const seenPaths = new Set();
    for (const w of target.weights) {
      validateCatalogWeight(w, `${label}.weights`);
      if (seenPaths.has(w.path)) {
        throw new Error(`${label}.weights contains duplicate path: ${w.path}`);
      }
      seenPaths.add(w.path);
    }
  }
}

export function validateCatalogArtifacts(payload) {
  assertPlainObject(payload, "catalog artifacts");
  assertAllowedKeys(payload, CATALOG_ARTIFACTS_KEYS, "catalog artifacts");
  if (payload.schema_version !== undefined && payload.schema_version !== 1) {
    throw new Error("catalog artifacts schema_version must be 1");
  }
  if (payload.python_version !== undefined && payload.python_version !== null) {
    validatePrintableText(payload.python_version, 64, "python_version");
  }
  if (payload.lockfile !== undefined && payload.lockfile !== null) {
    validateSafeRelativePath(payload.lockfile, "lockfile");
  }
  if (payload.lockfile_sha256 !== undefined && payload.lockfile_sha256 !== null) {
    if (typeof payload.lockfile_sha256 !== "string" || !SHA256_HEX_RE.test(payload.lockfile_sha256)) {
      throw new Error("lockfile_sha256 must be a 64-char lowercase hex sha256");
    }
    if (!payload.lockfile) {
      throw new Error("lockfile_sha256 requires lockfile");
    }
  }
  if (payload.artifact !== undefined && payload.artifact !== null) {
    validatePrintableText(payload.artifact, 512, "artifact");
    if (/\s/.test(payload.artifact)) {
      throw new Error("artifact must not contain whitespace");
    }
  }
  if (payload.entrypoint !== undefined && payload.entrypoint !== null) {
    validateEntrypoint(payload.entrypoint, "catalog artifacts");
  }
  if (payload.models !== undefined) {
    validateCanonicalUniqueStrings(payload.models, "models");
    if (payload.models.length > 128) {
      throw new Error("models must contain at most 128 entries");
    }
  }
  if (payload.weights !== undefined) {
    if (!Array.isArray(payload.weights)) {
      throw new Error("weights must be an array");
    }
    const seenPaths = new Set();
    for (const w of payload.weights) {
      validateCatalogWeight(w, "weights");
      if (seenPaths.has(w.path)) {
        throw new Error(`weights contains duplicate path: ${w.path}`);
      }
      seenPaths.add(w.path);
    }
  }
  if (!Array.isArray(payload.target_artifacts) || payload.target_artifacts.length === 0 || payload.target_artifacts.length > 64) {
    throw new Error("target_artifacts must contain 1..64 entries");
  }
  const seenTargets = new Set();
  for (const target of payload.target_artifacts) {
    validateCatalogTargetArtifact(target, "target_artifacts");
    const mode = target.execution_mode === undefined ? "container" : target.execution_mode;
    const key = `${target.os ?? "linux"}|${target.arch}|${target.device ?? "cpu"}|${mode}|${target.python_version ?? payload.python_version ?? ""}`;
    if (seenTargets.has(key)) {
      throw new Error(`duplicate target_artifacts entry: ${key}`);
    }
    seenTargets.add(key);
    if (mode === "uv_venv") {
      if (!(target.entrypoint || payload.entrypoint)) {
        throw new Error("uv_venv target requires entrypoint");
      }
      if (!(target.lockfile || payload.lockfile) || !(target.lockfile_sha256 || payload.lockfile_sha256)) {
        throw new Error("uv_venv target requires lockfile and lockfile_sha256");
      }
    } else if (!(target.artifact || payload.artifact)) {
      throw new Error("container target requires artifact");
    }
  }
  return payload;
}

function validateWeightPlanObject(plan, label) {
  assertPlainObject(plan, label);
  assertAllowedKeys(plan, new Set(["weights", "selections"]), label);
  if (
    !Array.isArray(plan.weights) || !plan.weights.length || plan.weights.length > 512 ||
    !Array.isArray(plan.selections) || !plan.selections.length || plan.selections.length > 1024
  ) {
    throw new Error(`invalid ${label}`);
  }
  const weights = new Map();
  const ids = new Set();
  for (const item of plan.weights) {
    validateCatalogWeight(item, `${label}.weights`);
    if (!item.path.startsWith("models/") || !item.sha256 || !item.source_url ||
        !item.auth_scope || !item.license || typeof item.redistributable !== "boolean" ||
        !Number.isSafeInteger(item.size_bytes) || item.size_bytes <= 0 ||
        weights.has(item.path) || ids.has(item.id)) {
      throw new Error(`${label} requires unique, pinned model assets`);
    }
    weights.set(item.path, item);
    ids.add(item.id);
  }
  const referenced = new Set();
  const selected = new Set();
  const selections = new Set();
  for (const selection of plan.selections) {
    assertPlainObject(selection, `${label} selection`);
    assertAllowedKeys(selection, new Set(["model_id", "variants", "asset_free", "assets"]), `${label} selection`);
    assertPlainObject(selection.variants, `${label} variants`);
    const key = serializeCanonicalJson([selection.model_id, selection.variants], label);
    if (typeof selection.model_id !== "string" || !selection.model_id || selection.model_id.length > 128 ||
        selection.model_id.trim() !== selection.model_id || selections.has(key) ||
        Object.entries(selection.variants).flat().some(v => typeof v !== "string" || !v || v !== v.trim()) ||
        selection.asset_free !== false || !Array.isArray(selection.assets) || !selection.assets.length) {
      throw new Error(`invalid ${label} model selection`);
    }
    selections.add(key);
    selected.add(selection.model_id);
    const paths = new Set();
    for (const asset of selection.assets) {
      assertPlainObject(asset, `${label} asset`);
      assertAllowedKeys(asset, new Set(["path", "size_bytes", "sha256"]), `${label} asset`);
      const weight = weights.get(asset.path);
      if (!weight || paths.has(asset.path) || asset.sha256 !== weight.sha256 || asset.size_bytes !== weight.size_bytes) {
        throw new Error(`${label} selection does not match pinned weight`);
      }
      paths.add(asset.path);
      referenced.add(asset.path);
    }
  }
  if (referenced.size !== weights.size) {
    throw new Error(`${label} does not match declared assets`);
  }
  const canonical = serializeCanonicalJson(plan, label, true).replace(/[^\x20-\x7e]/g,
    c => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
  return { modelIds: selected, digest: createHash("sha256").update(canonical).digest("hex") };
}

function validatePlanModels(plan, modelIds, label) {
  if (plan.modelIds.size !== modelIds.size) {
    throw new Error(`${label} does not cover the declared models`);
  }
  for (const id of modelIds) {
    if (!plan.modelIds.has(id)) {
      throw new Error(`${label} does not cover model ${id}`);
    }
  }
}

function validateExtensionWeightPlan(ext, plan, modelIds) {
  if (ext.weights !== undefined) {
    throw new Error("weight_plan and weights cannot both be declared");
  }
  if (ext.execution_mode === "uv_venv") {
    if (ext.asset_manifest_sha256 !== plan.digest) {
      throw new Error("weight_plan requires a matching extension.asset_manifest_sha256 digest");
    }
    validatePlanModels(plan, modelIds, "weight_plan");
    return;
  }
  const needsTargetDigest = ext.asset_manifest_sha256 != null && ext.asset_manifest_sha256 !== plan.digest;
  if (!ext.runtime_targets?.some(target =>
    target.execution_mode === "uv_venv" && (!needsTargetDigest || target.asset_manifest_sha256 === plan.digest)
  )) {
    throw new Error("weight_plan requires a uv_venv runtime target with a matching digest");
  }
}

function validateManagedModelCompatibility(compat, device, label) {
  if (!Array.isArray(compat)) {
    throw new Error(`${label} must be an array`);
  }
  for (const item of compat) {
    assertPlainObject(item, `${label} entry`);
    assertAllowedKeys(item, COMPAT_KEYS, `${label} entry`);
    if (
      typeof item.framework !== "string" ||
      !item.framework ||
      item.framework.length > 64 ||
      item.framework.trim() !== item.framework
    ) {
      throw new Error(`${label}.framework must be canonical`);
    }
    if (!Object.prototype.hasOwnProperty.call(item, "format") || item.format === undefined) {
      throw new Error(`${label}.format is required (use null for native checkpoints)`);
    }
    if (
      item.format !== null &&
      (typeof item.format !== "string" || !item.format || item.format.length > 64 || item.format.trim() !== item.format)
    ) {
      throw new Error(`${label}.format must be null or canonical string`);
    }
    if (item.runtime_device !== device) {
      throw new Error(`${label}.runtime_device must match the declared device (${device})`);
    }
  }
}

function validateRuntimeTarget(target, ext, extensionPlan, seenCaps, baseModelIds, label) {
  assertPlainObject(target, label);
  assertAllowedKeys(target, RUNTIME_TARGET_KEYS, label);
  if (!TARGET_EXECUTION_MODES.includes(target.execution_mode)) {
    throw new Error(`${label}.execution_mode unsupported: ${String(target.execution_mode)}`);
  }
  const osName = target.os === undefined ? "linux" : target.os;
  if (!TARGET_OS_VALUES.includes(osName)) {
    throw new Error(`${label}.os unsupported: ${String(osName)}`);
  }
  if (!TARGET_ARCH_VALUES.includes(target.arch)) {
    throw new Error(`${label}.arch unsupported: ${String(target.arch)}`);
  }
  if (target.device !== "cpu" && target.device !== "cuda" && target.device !== "mps") {
    throw new Error(`${label}.device unsupported: ${String(target.device)}`);
  }
  validateEntrypoint(target.entrypoint, label);
  if (target.resource !== undefined && target.resource !== null) {
    validateResource(target.resource, label);
  }
  const gpuMemoryMb = target.gpu_memory_mb === undefined ? 0 : target.gpu_memory_mb;
  if (!Number.isInteger(gpuMemoryMb) || gpuMemoryMb < 0) {
    throw new Error(`${label}.gpu_memory_mb must be a non-negative integer`);
  }
  if ((target.device === "cpu" || target.device === "mps") && gpuMemoryMb !== 0) {
    throw new Error(`${label} ${target.device} must have gpu_memory_mb == 0`);
  }
  if (target.device === "cuda" && gpuMemoryMb <= 0) {
    throw new Error(`${label} CUDA requires gpu_memory_mb > 0`);
  }
  if (target.extras !== undefined) {
    validateCanonicalUniqueStrings(target.extras, `${label}.extras`);
    if (target.extras.length > 16) {
      throw new Error(`${label}.extras must contain at most 16 entries`);
    }
    if (target.execution_mode === "container" && target.extras.length > 0) {
      throw new Error(`${label} container target must not declare uv extras`);
    }
  }
  if (target.system_dependencies !== undefined) {
    validateCanonicalUniqueStrings(target.system_dependencies, `${label}.system_dependencies`);
    if (target.system_dependencies.length > 64) {
      throw new Error(`${label}.system_dependencies must contain at most 64 entries`);
    }
  }
  if (target.execution_mode === "container" && target.device === "mps") {
    throw new Error(`${label} container target does not support MPS`);
  }
  let effCaps = seenCaps;
  if (target.capabilities !== undefined && target.capabilities !== null) {
    validateCanonicalUniqueStrings(target.capabilities, `${label}.capabilities`, { minLength: 1 });
    if (target.capabilities.length > 16) {
      throw new Error(`${label}.capabilities must contain 1..16 entries`);
    }
    const allowedCaps = CAPABILITIES_BY_POINT.inference;
    effCaps = new Set();
    for (const c of target.capabilities) {
      if (!allowedCaps.has(c)) {
        throw new Error(`${label} unsupported capability: ${c}`);
      }
      effCaps.add(c);
    }
    if (!effCaps.has("inference")) {
      throw new Error(`${label}.capabilities must include 'inference'`);
    }
    if (effCaps.has("managed_evaluation") && !effCaps.has("managed_models")) {
      throw new Error(`${label} managed_evaluation requires managed_models`);
    }
  }
  if (target.managed_model_compatibility != null) {
    validateManagedModelCompatibility(target.managed_model_compatibility, target.device, `${label}.managed_model_compatibility`);
  }
  const effCompat = target.managed_model_compatibility ??
    (target.device === ext.compute.device ? ext.managed_model_compatibility : undefined);
  if (effCaps.has("managed_models") !== Boolean(effCompat?.length)) {
    throw new Error(`${label} managed_models capability and managed_model_compatibility must agree`);
  }
  let effModelIds = baseModelIds;
  if (target.models !== undefined && target.models !== null) {
    if (!Array.isArray(target.models) || target.models.length === 0 || target.models.length > 128) {
      throw new Error(`${label}.models must contain 1..128 entries`);
    }
    effModelIds = new Set();
    for (const model of target.models) {
      assertPlainObject(model, `${label} model`);
      assertAllowedKeys(model, MODEL_KEYS, `${label} model`);
      if (typeof model.id !== "string" || !model.id || model.id.length > 128 || model.id.trim() !== model.id) {
        throw new Error(`${label} model.id must be canonical`);
      }
      if (effModelIds.has(model.id)) {
        throw new Error(`${label} duplicate model id: ${model.id}`);
      }
      effModelIds.add(model.id);
      if (typeof model.task !== "string" || !INFERENCE_TASKS.has(model.task)) {
        throw new Error(`${label} unsupported model task: ${String(model.task)}`);
      }
      if (typeof model.is_interactive !== "boolean") {
        throw new Error(`${label} model.is_interactive must be boolean`);
      }
      validateCanonicalUniqueStrings(model.supported_prompts, `${label} model.supported_prompts`, { minLength: 1 });
      validateCanonicalUniqueStrings(model.supported_inputs, `${label} model.supported_inputs`, { minLength: 1 });
      validateCanonicalUniqueStrings(model.supported_geometric_outputs, `${label} model.supported_geometric_outputs`);
    }
  }
  if (target.asset_manifest_sha256 !== undefined && target.asset_manifest_sha256 !== null) {
    if (typeof target.asset_manifest_sha256 !== "string" || !SHA256_HEX_RE.test(target.asset_manifest_sha256)) {
      throw new Error(`${label}.asset_manifest_sha256 must be a 64-char lowercase hex sha256`);
    }
  }
  if (target.execution_mode === "uv_venv") {
    const plan = target.weight_plan == null
      ? extensionPlan
      : validateWeightPlanObject(target.weight_plan, `${label}.weight_plan`);
    if (plan) {
      if (target.asset_manifest_sha256 != null && target.asset_manifest_sha256 !== plan.digest) {
        throw new Error(`${label}.weight_plan digest mismatch`);
      }
      validatePlanModels(plan, effModelIds, `${label}.weight_plan`);
    }
  } else if (target.weight_plan != null) {
    throw new Error(`${label}.weight_plan is only supported for uv_venv`);
  }
}

function validateInferenceExtension(ext, manifest, seenCaps) {
  assertPlainObject(ext, "inference extension");
  assertAllowedKeys(ext, INFERENCE_EXTENSION_KEYS, "inference extension");

  const executionMode = ext.execution_mode;
  if (!INFERENCE_EXECUTION_MODES.includes(executionMode)) {
    throw new Error(`unsupported inference execution_mode: ${String(executionMode)}`);
  }

  if (!Array.isArray(ext.models) || ext.models.length === 0 || ext.models.length > 128) {
    throw new Error("inference extension.models must contain 1..128 entries");
  }
  const modelIds = new Set();
  for (const model of ext.models) {
    assertPlainObject(model, "inference model");
    assertAllowedKeys(model, MODEL_KEYS, "inference model");
    if (typeof model.id !== "string" || !model.id || model.id.length > 128 || model.id.trim() !== model.id) {
      throw new Error("model.id must be a canonical string (1..128)");
    }
    if (modelIds.has(model.id)) {
      throw new Error(`duplicate model id: ${model.id}`);
    }
    modelIds.add(model.id);
    if (typeof model.task !== "string" || !INFERENCE_TASKS.has(model.task)) {
      throw new Error(`unsupported inference model task: ${String(model.task)}`);
    }
    if (typeof model.is_interactive !== "boolean") {
      throw new Error("model.is_interactive must be a boolean");
    }
    validateCanonicalUniqueStrings(model.supported_prompts, "model.supported_prompts", { minLength: 1 });
    validateCanonicalUniqueStrings(model.supported_inputs, "model.supported_inputs", { minLength: 1 });
    validateCanonicalUniqueStrings(model.supported_geometric_outputs, "model.supported_geometric_outputs");
  }

  assertPlainObject(ext.pools, "inference extension.pools");
  const poolKeys = Object.keys(ext.pools);
  if (poolKeys.length === 0 || poolKeys.length > 128) {
    throw new Error("inference extension.pools must contain 1..128 pools");
  }
  for (const poolId of poolKeys) {
    if (!poolId || poolId.length > 128 || poolId.trim() !== poolId) {
      throw new Error("pool ids must be nonempty and canonical");
    }
    const pool = ext.pools[poolId];
    assertPlainObject(pool, `pool ${poolId}`);
    if (Object.keys(pool).some((k) => k !== "cap") || !Number.isInteger(pool.cap) || pool.cap <= 0) {
      throw new Error(`pool ${poolId} requires positive integer cap`);
    }
  }

  assertPlainObject(ext.compute, "inference extension.compute");
  assertAllowedKeys(ext.compute, COMPUTE_KEYS, "inference extension.compute");
  if (ext.compute.device !== "cpu" && ext.compute.device !== "cuda" && ext.compute.device !== "mps") {
    throw new Error("inference extension.compute.device must be 'cpu', 'cuda', or 'mps'");
  }
  const gpuMemoryMb = ext.compute.gpu_memory_mb === undefined ? 0 : ext.compute.gpu_memory_mb;
  if (!Number.isInteger(gpuMemoryMb) || gpuMemoryMb < 0) {
    throw new Error("inference extension.compute.gpu_memory_mb must be a non-negative integer");
  }
  if (ext.compute.device === "cpu" && gpuMemoryMb !== 0) {
    throw new Error("CPU compute must have gpu_memory_mb == 0");
  }
  if (ext.compute.device === "mps" && gpuMemoryMb !== 0) {
    throw new Error("MPS compute uses unified memory and must have gpu_memory_mb == 0");
  }

  if (ext.sdk_compatibility !== undefined && ext.sdk_compatibility !== null) {
    if (typeof ext.sdk_compatibility !== "string" || !ext.sdk_compatibility.trim() || ext.sdk_compatibility.length > 255) {
      throw new Error("sdk_compatibility must be a nonempty string up to 255 chars");
    }
  }
  if (ext.asset_manifest_sha256 !== undefined && ext.asset_manifest_sha256 !== null) {
    if (typeof ext.asset_manifest_sha256 !== "string" || !SHA256_HEX_RE.test(ext.asset_manifest_sha256)) {
      throw new Error("asset_manifest_sha256 must be a 64-char lowercase hex sha256");
    }
  }
  if (ext.allowed_asset_sources !== undefined) {
    if (!Array.isArray(ext.allowed_asset_sources)) {
      throw new Error("allowed_asset_sources must be an array");
    }
    for (const src of ext.allowed_asset_sources) {
      if (typeof src !== "string" || !src.trim()) {
        throw new Error("allowed_asset_sources must not contain blank entries");
      }
    }
  }
  const compat = ext.managed_model_compatibility;
  if (compat !== undefined) {
    validateManagedModelCompatibility(compat, ext.compute.device, "managed_model_compatibility");
  }

  if (!seenCaps.has("inference")) {
    throw new Error("inference manifest must include 'inference' capability");
  }
  if (seenCaps.has("managed_models") !== Boolean(compat?.length)) {
    throw new Error("managed_models capability and managed_model_compatibility declarations must agree");
  }
  if (seenCaps.has("managed_evaluation") && !seenCaps.has("managed_models")) {
    throw new Error("managed_evaluation capability requires managed_models capability");
  }

  if (ext.python_version !== undefined && ext.python_version !== null) {
    validatePrintableText(ext.python_version, 64, "extension.python_version");
  }
  if (ext.lockfile !== undefined && ext.lockfile !== null) {
    validateSafeRelativePath(ext.lockfile, "extension.lockfile");
  }
  if (ext.lockfile_sha256 !== undefined && ext.lockfile_sha256 !== null) {
    if (typeof ext.lockfile_sha256 !== "string" || !SHA256_HEX_RE.test(ext.lockfile_sha256)) {
      throw new Error("extension.lockfile_sha256 must be a 64-char lowercase hex sha256");
    }
  }
  if (ext.target_artifacts !== undefined) {
    if (!Array.isArray(ext.target_artifacts)) {
      throw new Error("extension.target_artifacts must be an array");
    }
    for (const target of ext.target_artifacts) {
      validateCatalogTargetArtifact(target, "extension.target_artifacts");
    }
  }
  const extensionPlan = ext.weight_plan === undefined
    ? undefined
    : validateWeightPlanObject(ext.weight_plan, "weight_plan");
  if (ext.runtime_targets !== undefined) {
    if (!Array.isArray(ext.runtime_targets) || ext.runtime_targets.length > 64) {
      throw new Error("extension.runtime_targets must be an array with at most 64 entries");
    }
    const seenRuntimeTargets = new Set();
    for (const target of ext.runtime_targets) {
      validateRuntimeTarget(target, ext, extensionPlan, seenCaps, modelIds, "extension.runtime_targets");
      const rtKey = `${target.execution_mode}|${target.os ?? "linux"}|${target.arch}|${target.device}`;
      if (seenRuntimeTargets.has(rtKey)) {
        throw new Error(`duplicate runtime_targets entry: ${rtKey}`);
      }
      seenRuntimeTargets.add(rtKey);
    }
  }
  if (ext.weights !== undefined) {
    if (!Array.isArray(ext.weights)) {
      throw new Error("extension.weights must be an array");
    }
    for (const weight of ext.weights) {
      validateCatalogWeight(weight, "extension.weights");
    }
  }

  if (extensionPlan) {
    validateExtensionWeightPlan(ext, extensionPlan, modelIds);
  }

  if (executionMode === "container") {
    validateEntrypoint(manifest.entrypoint, "container inference");
    validateResource(manifest.resource, "container inference");
    if (typeof ext.asset_manifest_sha256 !== "string") {
      throw new Error("container inference manifest requires extension.asset_manifest_sha256");
    }
    if (ext.compute.device === "cuda" && gpuMemoryMb <= 0) {
      throw new Error("container CUDA inference manifest requires extension.compute.gpu_memory_mb > 0");
    }
  } else if (executionMode === "uv_venv") {
    // Source packages carry per-target entrypoints. Deployment pins their actual uv.lock.
    const sourceTarget = ext.runtime_targets?.some((target) => target.execution_mode === "uv_venv");
    if (!sourceTarget || manifest.entrypoint != null) {
      validateEntrypoint(manifest.entrypoint, "uv_venv inference");
    }
    if (!sourceTarget && typeof ext.lockfile_sha256 !== "string") {
      throw new Error("uv_venv inference manifest requires extension.lockfile_sha256");
    }
    if (ext.compute.device === "cuda" && gpuMemoryMb <= 0) {
      throw new Error("uv_venv CUDA inference manifest requires extension.compute.gpu_memory_mb > 0");
    }
    if (manifest.artifact !== undefined && manifest.artifact !== null) {
      throw new Error("uv_venv inference manifest must not carry an OCI artifact");
    }
    if (manifest.resource !== undefined && manifest.resource !== null) {
      validateResource(manifest.resource, "uv_venv inference");
    }
  } else {
    if (manifest.artifact !== undefined && manifest.artifact !== null) {
      throw new Error("direct inference manifest must not carry an OCI artifact");
    }
    if (manifest.entrypoint !== undefined && manifest.entrypoint !== null) {
      validateEntrypoint(manifest.entrypoint, "direct inference");
    }
    if (manifest.resource !== undefined && manifest.resource !== null) {
      validateResource(manifest.resource, "direct inference");
    }
  }
}

function serializeCanonicalJson(value, label, omitNullFields = false) {
  if (value === null || typeof value === "boolean" || typeof value === "string") {
    return JSON.stringify(value);
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new Error(`${label} must contain finite JSON numbers`);
    }
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    const items = [];
    for (let i = 0; i < value.length; i += 1) {
      if (!(i in value)) {
        throw new Error(`${label} must not contain sparse arrays`);
      }
      items.push(serializeCanonicalJson(value[i], label, omitNullFields));
    }
    return `[${items.join(",")}]`;
  }
  if (typeof value === "object") {
    const proto = Object.getPrototypeOf(value);
    if (proto !== Object.prototype && proto !== null) {
      throw new Error(`${label} must contain plain JSON values`);
    }
    const parts = [];
    for (const key of Object.keys(value).sort()) {
      if (omitNullFields && value[key] === null) continue;
      parts.push(`${JSON.stringify(key)}:${serializeCanonicalJson(value[key], label, omitNullFields)}`);
    }
    return `{${parts.join(",")}}`;
  }
  throw new Error(`${label} contains unsupported JSON value`);
}

function validateOptionSchema(schema, label) {
  assertPlainObject(schema, label);
  if (Object.keys(schema).length === 0) {
    return;
  }
  const encodedBytes = Buffer.byteLength(serializeCanonicalJson(schema, label), "utf8");
  if (encodedBytes > MAX_OPTION_SCHEMA_BYTES) {
    throw new Error(`${label} exceeds 8 KiB`);
  }
  assertAllowedKeys(schema, OPTION_SCHEMA_TOP_KEYS, label);
  if (schema.type !== "object") {
    throw new Error(`${label}.type must be 'object'`);
  }
  if (schema.additionalProperties !== false) {
    throw new Error(`${label}.additionalProperties must be false`);
  }
  assertPlainObject(schema.properties, `${label}.properties`);
  const propEntries = Object.entries(schema.properties);
  if (propEntries.length > MAX_OPTION_SCHEMA_PROPERTIES) {
    throw new Error(`${label}.properties must contain at most ${MAX_OPTION_SCHEMA_PROPERTIES} keys`);
  }
  for (const [propName, propSpec] of propEntries) {
    if (!propName || propName.length > 64) {
      throw new Error(`${label} property names must be 1..64 chars`);
    }
    if (propName === "overwrite") {
      throw new Error(`${label} property 'overwrite' is reserved`);
    }
    assertPlainObject(propSpec, `${label}.properties.${propName}`);
    assertAllowedKeys(propSpec, OPTION_SCHEMA_PROP_KEYS, `${label}.properties.${propName}`);
    if (typeof propSpec.type !== "string" || !OPTION_SCHEMA_SCALAR_TYPES.has(propSpec.type)) {
      throw new Error(
        `${label}.properties.${propName} type must be string, integer, or boolean`,
      );
    }
    if (Object.prototype.hasOwnProperty.call(propSpec, "enum")) {
      if (
        !Array.isArray(propSpec.enum) ||
        propSpec.enum.length === 0 ||
        propSpec.enum.length > MAX_OPTION_SCHEMA_ENUM
      ) {
        throw new Error(`${label}.properties.${propName} enum must have 1..32 values`);
      }
    }
  }
  if (schema.required !== undefined) {
    if (
      !Array.isArray(schema.required) ||
      schema.required.some(
        (item) =>
          typeof item !== "string" ||
          !Object.prototype.hasOwnProperty.call(schema.properties, item),
      )
    ) {
      throw new Error(`${label}.required must reference declared properties`);
    }
  }
}

function validateAcceptEntry(value) {
  if (typeof value !== "string" || !value || value.length > 128) {
    throw new Error("accept entries must be 1..128 printable ASCII characters");
  }
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (code < 0x20 || code > 0x7e) {
      throw new Error("accept entries must be 1..128 printable ASCII characters");
    }
  }
  if (!ACCEPT_EXT_RE.test(value) && !ACCEPT_MIME_RE.test(value)) {
    throw new Error(`invalid accept entry: ${value}`);
  }
}

function validateFormatAdapterExtension(ext, manifest, seenCaps) {
  assertPlainObject(ext, "format_adapter extension");
  assertAllowedKeys(ext, FORMAT_ADAPTER_STDIO_V1_EXTENSION_KEYS, "format_adapter extension");
  if (typeof ext.format_id !== "string" || !FORMAT_ID_RE.test(ext.format_id)) {
    throw new Error("extension.format_id must match ^[a-z][a-z0-9_-]{1,63}$");
  }
  if (BUILTIN_FORMAT_IDS.has(ext.format_id)) {
    throw new Error(`extension.format_id ${ext.format_id} collides with a built-in format`);
  }
  validatePrintableText(ext.adapter_version, 64, "extension.adapter_version");
  if (ext.manifest_version !== undefined) {
    validatePrintableText(ext.manifest_version, 32, "extension.manifest_version");
  }
  if (!Array.isArray(ext.media_types) || ext.media_types.length === 0 || ext.media_types.length > 3) {
    throw new Error("extension.media_types must contain 1..3 entries");
  }
  const seenMedia = new Set();
  for (const mediaType of ext.media_types) {
    if (typeof mediaType !== "string" || !FORMAT_ADAPTER_MEDIA_TYPES.has(mediaType)) {
      throw new Error(`unsupported format_adapter media_type: ${String(mediaType)}`);
    }
    if (seenMedia.has(mediaType)) {
      throw new Error("extension.media_types must not contain duplicates");
    }
    seenMedia.add(mediaType);
  }
  if (ext.group !== undefined && ext.group !== null) {
    if (typeof ext.group !== "string" || !GROUP_ID_RE.test(ext.group)) {
      throw new Error("extension.group must match ^[a-z][a-z0-9_-]{0,63}$");
    }
    if (BUILTIN_FORMAT_GROUPS.has(ext.group)) {
      throw new Error(`extension.group ${ext.group} collides with a built-in format group`);
    }
  }
  if (ext.group_label !== undefined && ext.group_label !== null) {
    validatePrintableText(ext.group_label, 64, "extension.group_label");
  }
  if (ext.group_description !== undefined && ext.group_description !== null) {
    validatePrintableText(ext.group_description, 280, "extension.group_description");
  }
  if (
    (ext.group === undefined || ext.group === null) &&
    ((ext.group_label !== undefined && ext.group_label !== null) ||
      (ext.group_description !== undefined && ext.group_description !== null))
  ) {
    throw new Error("extension.group_label and extension.group_description require extension.group");
  }
  if (ext.import !== undefined && ext.import !== null) {
    if (!seenCaps.has("import")) {
      throw new Error("format_adapter extension.import requires 'import' capability");
    }
    assertPlainObject(ext.import, "extension.import");
    assertAllowedKeys(ext.import, FORMAT_ADAPTER_IMPORT_KEYS, "extension.import");
    if (ext.import.accept !== undefined) {
      if (!Array.isArray(ext.import.accept) || ext.import.accept.length > 16) {
        throw new Error("extension.import.accept must be an array with at most 16 entries");
      }
      const seenAccept = new Set();
      for (const entry of ext.import.accept) {
        validateAcceptEntry(entry);
        if (seenAccept.has(entry)) {
          throw new Error("extension.import.accept must not contain duplicates");
        }
        seenAccept.add(entry);
      }
    }
    if (ext.import.options !== undefined) {
      validateOptionSchema(ext.import.options, "extension.import.options");
    }
  }
  if (ext.export !== undefined && ext.export !== null) {
    if (!seenCaps.has("export")) {
      throw new Error("format_adapter extension.export requires 'export' capability");
    }
    assertPlainObject(ext.export, "extension.export");
    assertAllowedKeys(ext.export, FORMAT_ADAPTER_EXPORT_KEYS, "extension.export");
    if (ext.export.options !== undefined) {
      validateOptionSchema(ext.export.options, "extension.export.options");
    }
    if (
      ext.export.includes_media !== undefined &&
      typeof ext.export.includes_media !== "boolean"
    ) {
      throw new Error("extension.export.includes_media must be a boolean");
    }
  }
}

const CONTAINER_BINDING_KEYS = new Set(["execution_mode", "image_digest"]);
const UV_BINDING_KEYS = new Set(["execution_mode", "source_tree_sha256", "lockfile_sha256"]);

export function validateBackendArtifact(artifact) {
  assertPlainObject(artifact, "backend_artifact");
  if (artifact.execution_mode === "container") {
    assertAllowedKeys(artifact, CONTAINER_BINDING_KEYS, "backend_artifact");
    if (typeof artifact.image_digest !== "string" || !OCI_DIGEST_RE.test(artifact.image_digest)) {
      throw new Error("backend_artifact.image_digest must be a digest-pinned OCI reference");
    }
  } else if (artifact.execution_mode === "uv_venv") {
    assertAllowedKeys(artifact, UV_BINDING_KEYS, "backend_artifact");
    for (const key of ["source_tree_sha256", "lockfile_sha256"]) {
      if (typeof artifact[key] !== "string" || !SHA256_HEX_RE.test(artifact[key])) {
        throw new Error(`backend_artifact.${key} must be a 64-char lowercase hex sha256`);
      }
    }
  } else {
    throw new Error("backend_artifact.execution_mode must be 'container' or 'uv_venv'");
  }
}

export function validateManifest(manifest) {
  assertPlainObject(manifest, "manifest");
  for (const key of Object.keys(manifest)) {
    if (LEGACY_FLAT_INFERENCE_KEYS.has(key)) {
      throw new Error(
        `legacy flat inference manifest is unsupported; use layered ${EXTENSION_MANIFEST_SCHEMA} (manifest.json)`,
      );
    }
  }
  if (manifest.manifest_schema !== EXTENSION_MANIFEST_SCHEMA) {
    throw new Error(`manifest_schema must be ${EXTENSION_MANIFEST_SCHEMA}`);
  }
  assertAllowedKeys(manifest, TOP_LEVEL_MANIFEST_KEYS, "manifest");
  const point = manifest.extension_point;
  if (!Object.prototype.hasOwnProperty.call(PROTOCOLS_BY_POINT, point)) {
    throw new Error(`unsupported extension_point: ${String(point)}`);
  }
  if (
    typeof manifest.plugin_id !== "string" ||
    manifest.plugin_id.length > 128 ||
    !PLUGIN_ID_RE.test(manifest.plugin_id)
  ) {
    throw new Error("plugin_id must match ^[a-z0-9]+(?:[._-][a-z0-9]+)*$ (1..128)");
  }
  validatePrintableText(manifest.version, 128, "version");
  validatePrintableText(manifest.publisher, 255, "publisher");
  validatePrintableText(manifest.license, 255, "license");
  if (manifest.display_name !== undefined && manifest.display_name !== null) {
    validatePrintableText(manifest.display_name, 64, "display_name");
  }
  if (manifest.description !== undefined && manifest.description !== null) {
    validatePrintableText(manifest.description, 280, "description");
  }
  validateHomepage(manifest.homepage);
  const allowedProtocols = PROTOCOLS_BY_POINT[point];
  if (!allowedProtocols.includes(manifest.protocol_version)) {
    const expected =
      allowedProtocols.length === 1
        ? allowedProtocols[0]
        : allowedProtocols.join(" or ");
    throw new Error(`extension_point ${point} requires protocol_version ${expected}`);
  }
  if (manifest.artifact !== undefined && manifest.artifact !== null) {
    if (typeof manifest.artifact !== "string" || !OCI_DIGEST_RE.test(manifest.artifact)) {
      throw new Error("artifact must be a digest-pinned OCI reference (@sha256:...)");
    }
  }
  if (manifest.icon !== undefined && manifest.icon !== null) {
    validateSafeIconPath(manifest.icon, "icon", 128);
  }
  if (
    !Array.isArray(manifest.capabilities) ||
    manifest.capabilities.length === 0 ||
    manifest.capabilities.length > 16
  ) {
    throw new Error("capabilities must be an array with 1..16 entries");
  }
  const allowedCaps = CAPABILITIES_BY_POINT[point];
  const seenCaps = new Set();
  for (const cap of manifest.capabilities) {
    if (typeof cap !== "string" || !allowedCaps.has(cap)) {
      throw new Error(`unsupported capability ${String(cap)} for ${point}`);
    }
    if (seenCaps.has(cap)) {
      throw new Error(`duplicate capability: ${cap}`);
    }
    seenCaps.add(cap);
  }
  if (manifest.extension !== undefined) {
    assertPlainObject(manifest.extension, "extension");
    if (Object.prototype.hasOwnProperty.call(manifest.extension, "source_tier")) {
      throw new Error("manifest must not self-declare source_tier");
    }
  }
  if (manifest.ui !== undefined && manifest.ui !== null) {
    if (point !== "inference" && point !== "workbench") {
      throw new Error(
        `ui declaration is only supported for extension_point='inference' or 'workbench', not '${point}'`,
      );
    }
    if (point === "inference" && manifest.extension?.execution_mode === "direct") {
      throw new Error("direct inference manifest must not declare ui panels or RPC methods");
    }
    validatePluginUiManifest(manifest.ui, "ui");
    if (point === "inference") {
      for (const panel of manifest.ui.panels) {
        if (panel.renderer === "webview" && panel.sandbox?.data_source !== "backend_rpc") {
          throw new Error(`inference webview panel '${panel.id}' must use sandbox.data_source='backend_rpc'`);
        }
      }
    }
  }
  if (point === "inference") {
    validateInferenceExtension(manifest.extension, manifest, seenCaps);
  } else if (point === "workbench") {
    if (!manifest.ui) {
      throw new Error("workbench manifest requires a ui declaration");
    }
    if (manifest.artifact !== undefined && manifest.artifact !== null) {
      throw new Error("workbench manifest must not carry an OCI artifact");
    }
    if (manifest.entrypoint !== undefined && manifest.entrypoint !== null) {
      throw new Error("workbench manifest must not carry an entrypoint");
    }
    if (manifest.resource !== undefined && manifest.resource !== null) {
      throw new Error("workbench manifest must not carry resource limits");
    }
    for (const panel of manifest.ui.panels) {
      if (panel.renderer !== "webview" || panel.sandbox?.data_source !== "task_summary") {
        throw new Error(`workbench panel '${panel.id}' must be a task_summary webview panel`);
      }
    }
  } else if (point === "format_adapter") {
    validateEntrypoint(manifest.entrypoint, point);
    if (manifest.artifact !== undefined && manifest.artifact !== null) {
      throw new Error("format_adapter manifest must not carry an OCI artifact");
    }
    if (manifest.resource !== undefined && manifest.resource !== null) {
      validateResource(manifest.resource, point);
    }
    validateFormatAdapterExtension(manifest.extension, manifest, seenCaps);
  } else if (point === "theme") {
    if (manifest.artifact !== undefined && manifest.artifact !== null) {
      throw new Error("theme manifest must not carry an OCI artifact");
    }
    if (manifest.entrypoint !== undefined && manifest.entrypoint !== null) {
      validateEntrypoint(manifest.entrypoint, "theme");
    }
    if (manifest.resource !== undefined && manifest.resource !== null) {
      validateResource(manifest.resource, "theme");
    }
  } else {
    validateEntrypoint(manifest.entrypoint, point);
    validateResource(manifest.resource, point);
  }
  return manifest;
}

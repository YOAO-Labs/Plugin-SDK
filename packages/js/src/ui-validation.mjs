export const PLUGIN_UI_IDENTIFIER_RE = /^[a-z0-9]+(?:[._-][a-z0-9]+)*$/;

export class UiViewValidationError extends Error {
  constructor(path, reason) {
    super(path ? `${path}: ${reason}` : reason);
    this.name = "UiViewValidationError";
    this.path = path;
    this.reason = reason;
  }
}

export function isPlainObject(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

export function assertAllowedKeys(obj, allowed, path) {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new UiViewValidationError(path ? `${path}.${key}` : key, "unexpected field");
    }
  }
}

export function hasControlChars(value, allowMultiline = false) {
  for (let i = 0; i < value.length; i += 1) {
    const code = value.charCodeAt(i);
    if (allowMultiline && (code === 0x0a || code === 0x09)) continue;
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

export function validateCanonicalText(value, maxLength, path, allowMultiline = false) {
  if (
    typeof value !== "string" ||
    !value ||
    value !== value.trim() ||
    value.length > maxLength ||
    hasControlChars(value, allowMultiline)
  ) {
    throw new UiViewValidationError(
      path,
      `must be 1..${maxLength} trimmed printable characters`,
    );
  }
  return value;
}

export function validatePluginUiIdentifier(value, path = "identifier") {
  if (
    typeof value !== "string" ||
    value.length < 1 ||
    value.length > 64 ||
    hasControlChars(value) ||
    !PLUGIN_UI_IDENTIFIER_RE.test(value)
  ) {
    throw new UiViewValidationError(
      path,
      "must be a single-segment controlled identifier matching ^[a-z0-9]+(?:[._-][a-z0-9]+)*$",
    );
  }
  return value;
}

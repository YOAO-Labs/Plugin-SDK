import {
  UiViewValidationError,
  assertAllowedKeys,
  isPlainObject,
  validateCanonicalText,
  validatePluginUiIdentifier,
} from "./ui-validation.mjs";

export const PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL = "yoao-image-analysis/v1";
export const PLUGIN_UI_IMAGE_ANALYSIS_OUTPUT_TYPES = Object.freeze(["heatmap_2d"]);
export const PLUGIN_UI_IMAGE_ANALYSIS_MAX_TIMEOUT_MS = 30_000;
export const PLUGIN_UI_IMAGE_ANALYSIS_MAX_MODELS = 16;
export const PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTION_GROUPS = 8;
export const PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTIONS = 256;
export const PLUGIN_UI_HEATMAP_COLORMAPS = Object.freeze([
  "inferno", "viridis", "turbo", "magma", "jet", "grayscale",
]);

const SPEC_KEYS = new Set(["protocol", "method", "output_types", "models"]);
const MODEL_KEYS = new Set([
  "model_id", "display_name", "output_types", "target_groups", "supported_colormaps",
  "default_colormap", "default_opacity",
]);
const GROUP_KEYS = new Set(["key", "label", "required", "default", "options"]);
const OPTION_KEYS = new Set(["value", "label", "description"]);
const MODEL_ID_RE = /^[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}$/;
const URI_RE = /(?:https?|data|file|ftp|ws|wss|javascript|blob|yoao-asset)\s*:|:\/\//i;

function validateText(value, maxLength, path) {
  validateCanonicalText(value, maxLength, path);
  if (URI_RE.test(value)) {
    throw new UiViewValidationError(path, "must not contain URLs or URI schemes");
  }
}

function validateObject(value, keys, path) {
  if (!isPlainObject(value)) throw new UiViewValidationError(path, "must be an object");
  assertAllowedKeys(value, keys, path);
}

function validateList(items, min, max, path) {
  if (!Array.isArray(items) || items.length < min || items.length > max) {
    throw new UiViewValidationError(path, `must contain ${min}..${max} entries`);
  }
}

function validateChoices(items, allowed, path) {
  validateList(items, 1, allowed.length, path);
  const seen = new Set();
  for (const item of items) {
    if (!allowed.includes(item) || seen.has(item)) {
      throw new UiViewValidationError(path, `unsupported or duplicate value ${String(item)}`);
    }
    seen.add(item);
  }
}

function validateGroup(group, path) {
  validateObject(group, GROUP_KEYS, path);
  validatePluginUiIdentifier(group.key, `${path}.key`);
  validateText(group.label, 64, `${path}.label`);
  if (group.required !== undefined && typeof group.required !== "boolean") {
    throw new UiViewValidationError(`${path}.required`, "must be a boolean");
  }
  validateList(group.options, 1, PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTIONS, `${path}.options`);
  const values = new Set();
  for (const [i, option] of group.options.entries()) {
    const op = `${path}.options[${i}]`;
    validateObject(option, OPTION_KEYS, op);
    validateText(option.value, 128, `${op}.value`);
    if (values.has(option.value)) throw new UiViewValidationError(`${op}.value`, "duplicate option");
    values.add(option.value);
    validateText(option.label, 80, `${op}.label`);
    if (option.description != null) validateText(option.description, 160, `${op}.description`);
  }
  if (group.default != null && !values.has(group.default)) {
    throw new UiViewValidationError(`${path}.default`, "must exist in options");
  }
}

function validateModel(model, outputTypes, path) {
  validateObject(model, MODEL_KEYS, path);
  validateText(model.model_id, 128, `${path}.model_id`);
  if (!MODEL_ID_RE.test(model.model_id)) {
    throw new UiViewValidationError(`${path}.model_id`, "must be a controlled model identifier");
  }
  if (model.display_name != null) validateText(model.display_name, 80, `${path}.display_name`);
  const {
    output_types = PLUGIN_UI_IMAGE_ANALYSIS_OUTPUT_TYPES,
    supported_colormaps = PLUGIN_UI_HEATMAP_COLORMAPS,
    default_colormap = "inferno",
    default_opacity = 0.55,
  } = model;
  validateChoices(output_types, outputTypes, `${path}.output_types`);
  validateChoices(supported_colormaps, PLUGIN_UI_HEATMAP_COLORMAPS, `${path}.supported_colormaps`);
  if (!supported_colormaps.includes(default_colormap)) {
    throw new UiViewValidationError(`${path}.default_colormap`, "must be listed in supported_colormaps");
  }
  if (!Number.isFinite(default_opacity) || default_opacity < 0 || default_opacity > 1) {
    throw new UiViewValidationError(`${path}.default_opacity`, "must be a finite number in [0, 1]");
  }
  if (model.target_groups !== undefined) {
    validateList(model.target_groups, 0, PLUGIN_UI_IMAGE_ANALYSIS_MAX_OPTION_GROUPS, `${path}.target_groups`);
    const keys = new Set();
    for (const [i, group] of model.target_groups.entries()) {
      const gp = `${path}.target_groups[${i}]`;
      validateGroup(group, gp);
      if (keys.has(group.key)) throw new UiViewValidationError(`${gp}.key`, "duplicate group key");
      keys.add(group.key);
    }
  }
}

export function validateImageAnalysisSpec(spec, path) {
  validateObject(spec, SPEC_KEYS, path);
  validatePluginUiIdentifier(spec.method, `${path}.method`);
  if (spec.protocol !== undefined && spec.protocol !== PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL) {
    throw new UiViewValidationError(`${path}.protocol`, `must be '${PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL}'`);
  }
  const { output_types = PLUGIN_UI_IMAGE_ANALYSIS_OUTPUT_TYPES } = spec;
  validateChoices(output_types, PLUGIN_UI_IMAGE_ANALYSIS_OUTPUT_TYPES, `${path}.output_types`);
  validateList(spec.models, 1, PLUGIN_UI_IMAGE_ANALYSIS_MAX_MODELS, `${path}.models`);
  const ids = new Set();
  for (const [i, model] of spec.models.entries()) {
    const mp = `${path}.models[${i}]`;
    validateModel(model, output_types, mp);
    if (ids.has(model.model_id)) throw new UiViewValidationError(`${mp}.model_id`, "duplicate model id");
    ids.add(model.model_id);
  }
}

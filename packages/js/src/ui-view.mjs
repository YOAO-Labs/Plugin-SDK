import {
  PLUGIN_UI_IMAGE_ANALYSIS_MAX_TIMEOUT_MS,
  PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL,
  validateImageAnalysisSpec,
} from "./image-analysis.mjs";
import {
  PLUGIN_UI_SANDBOX_IMAGE_ANALYSIS_CAPABILITIES,
  validateSandboxSpec,
} from "./sandbox-bridge.mjs";
import {
  UiViewValidationError,
  assertAllowedKeys,
  hasControlChars,
  isPlainObject,
  validateCanonicalText,
  validatePluginUiIdentifier,
} from "./ui-validation.mjs";

export const PLUGIN_UI_VIEW_PROTOCOL = "yoao-ui-view/v1";
export const PLUGIN_UI_PROPOSAL_PROTOCOL = "yoao-ui-proposal/v1";
export const PLUGIN_UI_SLOTS = Object.freeze(["workbench.inspector"]);
export const PLUGIN_UI_RENDERERS = Object.freeze(["declarative", "webview"]);
export const PLUGIN_UI_CONTEXTS = Object.freeze([
  "annotate:image",
  "annotate:video",
  "review:image",
  "review:video",
]);
export const PLUGIN_UI_RPC_OUTPUT_KINDS = Object.freeze([
  "ui_view",
  "proposal_bundle",
  "image_analysis_heatmap",
]);
export const PLUGIN_UI_NODE_TYPES = Object.freeze([
  "section",
  "kv_list",
  "table",
  "metric_row",
  "form",
  "action_bar",
  "alert",
  "markdown",
]);
export const PLUGIN_UI_ACTION_KINDS = Object.freeze([
  "focus_annotation",
  "seek_frame",
  "invoke_rpc",
]);
export const PLUGIN_UI_TONES = Object.freeze([
  "neutral",
  "info",
  "positive",
  "caution",
  "danger",
]);
const ALERT_TONES = new Set(["info", "positive", "caution", "danger"]);
const TONE_SET = new Set(PLUGIN_UI_TONES);
const ALIGN_SET = new Set(["left", "right", "center"]);
const ACTION_STYLE_SET = new Set(["default", "primary", "ghost"]);
const SLOT_SET = new Set(PLUGIN_UI_SLOTS);
const RENDERER_SET = new Set(PLUGIN_UI_RENDERERS);
const CONTEXT_SET = new Set(PLUGIN_UI_CONTEXTS);
const OUTPUT_KIND_SET = new Set(PLUGIN_UI_RPC_OUTPUT_KINDS);

export const PLUGIN_UI_MAX_PANELS = 4;
export const PLUGIN_UI_MAX_PANEL_TITLE_LEN = 32;
export const PLUGIN_UI_MAX_RPC_METHODS = 16;
export const PLUGIN_UI_MAX_TIMEOUT_MS = 15_000;
export const PLUGIN_UI_MAX_PAYLOAD_BYTES = 262_144;
export const PLUGIN_UI_MAX_INPUT_SCHEMA_BYTES = 16_384;
export const PLUGIN_UI_MAX_INPUT_SCHEMA_PROPERTIES = 32;
export const PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH = 4;
export const PLUGIN_UI_VIEW_MAX_DEPTH = 4;
export const PLUGIN_UI_VIEW_MAX_NODES = 200;

const FORBIDDEN_SCHEMA_KEYS = new Set([
  "$ref",
  "$dynamicRef",
  "$recursiveRef",
  "$id",
  "$schema",
  "$defs",
  "definitions",
  "allOf",
  "anyOf",
  "oneOf",
  "not",
  "if",
  "then",
  "else",
  "patternProperties",
  "dependentSchemas",
  "externalDocs",
]);
const ALLOWED_SCHEMA_TYPES = new Set([
  "string",
  "integer",
  "number",
  "boolean",
  "array",
  "object",
]);
const ALLOWED_SCHEMA_KEYS = new Set([
  "type",
  "title",
  "description",
  "default",
  "enum",
  "minimum",
  "maximum",
  "exclusiveMinimum",
  "exclusiveMaximum",
  "multipleOf",
  "minLength",
  "maxLength",
  "pattern",
  "items",
  "minItems",
  "maxItems",
  "uniqueItems",
  "properties",
  "required",
  "additionalProperties",
  "readOnly",
]);

function validateJsonValueBounds(value, depth, maxDepth, path) {
  if (depth > maxDepth) {
    throw new UiViewValidationError(path, `exceeds maximum nesting depth of ${maxDepth}`);
  }
  if (value === null || typeof value === "boolean") return;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new UiViewValidationError(path, "must be a finite number");
    }
    return;
  }
  if (typeof value === "string") {
    if (hasControlChars(value, true)) {
      throw new UiViewValidationError(path, "contains disallowed control characters");
    }
    return;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      validateJsonValueBounds(value[i], depth + 1, maxDepth, `${path}[${i}]`);
    }
    return;
  }
  if (isPlainObject(value)) {
    for (const [key, item] of Object.entries(value)) {
      if (hasControlChars(key)) {
        throw new UiViewValidationError(path, "contains invalid key");
      }
      validateJsonValueBounds(item, depth + 1, maxDepth, `${path}.${key}`);
    }
    return;
  }
  throw new UiViewValidationError(path, "contains non-JSON value");
}

function validateSchemaNode(schema, depth, path, requireObject = false) {
  if (!isPlainObject(schema)) {
    throw new UiViewValidationError(path, "must be a JSON Schema object");
  }
  if (depth > PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH) {
    throw new UiViewValidationError(
      path,
      `exceeds maximum schema depth of ${PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH}`,
    );
  }
  const out = {};
  for (const [key, value] of Object.entries(schema)) {
    if (FORBIDDEN_SCHEMA_KEYS.has(key)) {
      throw new UiViewValidationError(`${path}.${key}`, "is not allowed in bounded input_schema");
    }
    if (!ALLOWED_SCHEMA_KEYS.has(key) && !key.startsWith("x-ui-")) {
      throw new UiViewValidationError(`${path}.${key}`, "is not an allowed input_schema keyword");
    }
    out[key] = value;
  }
  const schemaType = out.type;
  if (requireObject) {
    if (schemaType !== "object") {
      throw new UiViewValidationError(`${path}.type`, "must be 'object'");
    }
  } else if (!ALLOWED_SCHEMA_TYPES.has(schemaType)) {
    throw new UiViewValidationError(`${path}.type`, "unsupported schema type");
  }
  if (Object.prototype.hasOwnProperty.call(out, "additionalProperties") && out.additionalProperties !== false) {
    throw new UiViewValidationError(
      `${path}.additionalProperties`,
      "must be false when specified",
    );
  }
  if (out.title !== undefined) {
    validateCanonicalText(out.title, 80, `${path}.title`);
  }
  if (out.description !== undefined) {
    validateCanonicalText(out.description, 240, `${path}.description`);
  }
  if (out.enum !== undefined) {
    if (!Array.isArray(out.enum) || out.enum.length < 1 || out.enum.length > 64) {
      throw new UiViewValidationError(`${path}.enum`, "must be a non-empty array of <= 64 values");
    }
    for (let i = 0; i < out.enum.length; i += 1) {
      const item = out.enum[i];
      if (
        typeof item !== "string" &&
        typeof item !== "boolean" &&
        !(typeof item === "number" && Number.isFinite(item))
      ) {
        throw new UiViewValidationError(`${path}.enum[${i}]`, "must be a finite scalar value");
      }
    }
  }
  for (const numKey of ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"]) {
    if (out[numKey] !== undefined && (typeof out[numKey] !== "number" || !Number.isFinite(out[numKey]))) {
      throw new UiViewValidationError(`${path}.${numKey}`, "must be a finite number");
    }
  }
  for (const intKey of ["minLength", "maxLength", "minItems", "maxItems"]) {
    if (out[intKey] !== undefined && (!Number.isInteger(out[intKey]) || out[intKey] < 0)) {
      throw new UiViewValidationError(`${path}.${intKey}`, "must be a non-negative integer");
    }
  }
  if (out.pattern !== undefined) {
    if (typeof out.pattern !== "string" || out.pattern.length > 128 || hasControlChars(out.pattern)) {
      throw new UiViewValidationError(`${path}.pattern`, "must be a valid regex <= 128 chars");
    }
    try {
      new RegExp(out.pattern);
    } catch {
      throw new UiViewValidationError(`${path}.pattern`, "is not a valid regex");
    }
  }
  if (out.default !== undefined) {
    validateJsonValueBounds(out.default, 1, PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH, `${path}.default`);
  }
  if (schemaType === "object") {
    const rawProps = out.properties === undefined ? {} : out.properties;
    if (!isPlainObject(rawProps)) {
      throw new UiViewValidationError(`${path}.properties`, "must be an object");
    }
    const propKeys = Object.keys(rawProps);
    if (propKeys.length > PLUGIN_UI_MAX_INPUT_SCHEMA_PROPERTIES) {
      throw new UiViewValidationError(
        `${path}.properties`,
        `exceeds maximum of ${PLUGIN_UI_MAX_INPUT_SCHEMA_PROPERTIES} keys`,
      );
    }
    const validatedProps = {};
    for (const propName of propKeys) {
      if (
        propName.length < 1 ||
        propName.length > 64 ||
        propName !== propName.trim() ||
        hasControlChars(propName)
      ) {
        throw new UiViewValidationError(
          `${path}.properties.${propName}`,
          "property key must be 1..64 canonical chars",
        );
      }
      validatedProps[propName] = validateSchemaNode(
        rawProps[propName],
        depth + 1,
        `${path}.properties.${propName}`,
      );
    }
    out.properties = validatedProps;
    if (out.required !== undefined) {
      if (
        !Array.isArray(out.required) ||
        new Set(out.required).size !== out.required.length ||
        out.required.some(
          (item) => typeof item !== "string" || !Object.prototype.hasOwnProperty.call(validatedProps, item),
        )
      ) {
        throw new UiViewValidationError(
          `${path}.required`,
          "must be an array of unique declared property names",
        );
      }
    }
  } else if (schemaType === "array") {
    if (out.items === undefined) {
      throw new UiViewValidationError(`${path}.items`, "is required for array schema");
    }
    out.items = validateSchemaNode(out.items, depth + 1, `${path}.items`);
  }
  return out;
}

export function validateBoundedInputSchema(schema, path = "input_schema") {
  const validated = validateSchemaNode(schema, 1, path, true);
  const bytes = Buffer.byteLength(JSON.stringify(validated), "utf8");
  if (bytes > PLUGIN_UI_MAX_INPUT_SCHEMA_BYTES) {
    throw new UiViewValidationError(
      path,
      `exceeds maximum serialized size of ${PLUGIN_UI_MAX_INPUT_SCHEMA_BYTES} bytes`,
    );
  }
  return validated;
}

const UI_MANIFEST_KEYS = new Set(["panels", "rpc_methods"]);
const UI_PANEL_KEYS = new Set([
  "id",
  "title",
  "description",
  "slot",
  "renderer",
  "view_protocol",
  "contexts",
  "methods",
  "proposal_methods",
  "initial_method",
  "sandbox",
  "image_analysis",
]);
const UI_RPC_METHOD_KEYS = new Set([
  "name",
  "description",
  "read_only",
  "output_kind",
  "view_protocol",
  "proposal_protocol",
  "analysis_protocol",
  "timeout_ms",
  "input_schema",
]);

function validatePanelAnalysis(panel, sandbox, methodMap, path) {
  const { image_analysis: spec, contexts, methods } = panel;
  const caps = sandbox.required_capabilities;
  const canAnalyze = sandbox.allowed_actions.includes("analyze_image");
  if (spec == null) {
    if (canAnalyze || PLUGIN_UI_SANDBOX_IMAGE_ANALYSIS_CAPABILITIES.some((cap) => caps.includes(cap))) {
      throw new UiViewValidationError(`${path}.image_analysis`, "required for image analysis capabilities or actions");
    }
    return;
  }

  validateImageAnalysisSpec(spec, `${path}.image_analysis`);
  if (!contexts.some((ctx) => ctx.endsWith(":image"))) {
    throw new UiViewValidationError(`${path}.contexts`, "image_analysis requires at least one image context");
  }
  if (!methods?.length && contexts.some((ctx) => ctx.endsWith(":video"))) {
    throw new UiViewValidationError(`${path}.contexts`, "image_analysis-only panels cannot declare video contexts");
  }
  for (const cap of PLUGIN_UI_SANDBOX_IMAGE_ANALYSIS_CAPABILITIES) {
    if (!caps.includes(cap)) {
      throw new UiViewValidationError(`${path}.sandbox.required_capabilities`, `must include '${cap}'`);
    }
  }
  if (!canAnalyze) {
    throw new UiViewValidationError(`${path}.sandbox.allowed_actions`, "must include 'analyze_image'");
  }
  if (methods?.includes(spec.method) || panel.initial_method === spec.method) {
    throw new UiViewValidationError(`${path}.image_analysis.method`, "must not be in methods or used as initial_method");
  }
  if (methodMap.get(spec.method) !== "image_analysis_heatmap") {
    throw new UiViewValidationError(
      `${path}.image_analysis.method`,
      "must reference a declared read_only=true image_analysis_heatmap RPC method",
    );
  }
}

export function validatePluginUiManifest(ui, path = "ui") {
  if (!isPlainObject(ui)) {
    throw new UiViewValidationError(path, "must be an object");
  }
  assertAllowedKeys(ui, UI_MANIFEST_KEYS, path);
  if (!Array.isArray(ui.panels) || ui.panels.length < 1 || ui.panels.length > PLUGIN_UI_MAX_PANELS) {
    throw new UiViewValidationError(`${path}.panels`, `must contain 1..${PLUGIN_UI_MAX_PANELS} panels`);
  }
  const rawRpcMethods = ui.rpc_methods === undefined ? [] : ui.rpc_methods;
  if (!Array.isArray(rawRpcMethods) || rawRpcMethods.length > PLUGIN_UI_MAX_RPC_METHODS) {
    throw new UiViewValidationError(
      `${path}.rpc_methods`,
      `must contain 0..${PLUGIN_UI_MAX_RPC_METHODS} methods`,
    );
  }
  const methodMap = new Map();
  for (let i = 0; i < rawRpcMethods.length; i += 1) {
    const m = rawRpcMethods[i];
    const mPath = `${path}.rpc_methods[${i}]`;
    if (!isPlainObject(m)) {
      throw new UiViewValidationError(mPath, "must be an object");
    }
    assertAllowedKeys(m, UI_RPC_METHOD_KEYS, mPath);
    const name = validatePluginUiIdentifier(m.name, `${mPath}.name`);
    if (methodMap.has(name)) {
      throw new UiViewValidationError(`${mPath}.name`, `duplicate RPC method ${name}`);
    }
    if (m.description !== undefined && m.description !== null) {
      validateCanonicalText(m.description, 160, `${mPath}.description`);
    }
    if (typeof m.read_only !== "boolean") {
      throw new UiViewValidationError(`${mPath}.read_only`, "must be a boolean");
    }
    const outputKind = m.output_kind === undefined ? "ui_view" : m.output_kind;
    if (!OUTPUT_KIND_SET.has(outputKind)) {
      throw new UiViewValidationError(`${mPath}.output_kind`, `must be one of ${PLUGIN_UI_RPC_OUTPUT_KINDS.join(", ")}`);
    }
    const isAnalysis = outputKind === "image_analysis_heatmap";
    if (m.read_only && outputKind === "proposal_bundle") {
      throw new UiViewValidationError(`${mPath}.output_kind`, "read_only=true must use 'ui_view' or 'image_analysis_heatmap'");
    }
    if (m.read_only === false && outputKind !== "proposal_bundle") {
      throw new UiViewValidationError(`${mPath}.output_kind`, "read_only=false must use 'proposal_bundle'");
    }
    const viewProtocol = m.view_protocol === undefined ? PLUGIN_UI_VIEW_PROTOCOL : m.view_protocol;
    if (viewProtocol !== PLUGIN_UI_VIEW_PROTOCOL && !(viewProtocol === null && outputKind !== "ui_view")) {
      throw new UiViewValidationError(`${mPath}.view_protocol`, `must be '${PLUGIN_UI_VIEW_PROTOCOL}'`);
    }
    if (m.analysis_protocol != null) {
      if (!isAnalysis) {
        throw new UiViewValidationError(`${mPath}.analysis_protocol`, "only allowed on image_analysis_heatmap methods");
      }
      if (m.analysis_protocol !== PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL) {
        throw new UiViewValidationError(`${mPath}.analysis_protocol`, `must be '${PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL}'`);
      }
    }
    if (m.proposal_protocol !== undefined && m.proposal_protocol !== null) {
      if (m.read_only === true) {
        throw new UiViewValidationError(`${mPath}.proposal_protocol`, "not allowed on read_only=true method");
      }
      if (m.proposal_protocol !== PLUGIN_UI_PROPOSAL_PROTOCOL) {
        throw new UiViewValidationError(`${mPath}.proposal_protocol`, `must be '${PLUGIN_UI_PROPOSAL_PROTOCOL}'`);
      }
    }
    const timeoutMs = m.timeout_ms === undefined ? 5000 : m.timeout_ms;
    const maxTimeout = isAnalysis ? PLUGIN_UI_IMAGE_ANALYSIS_MAX_TIMEOUT_MS : PLUGIN_UI_MAX_TIMEOUT_MS;
    if (!Number.isInteger(timeoutMs) || timeoutMs <= 0 || timeoutMs > maxTimeout) {
      throw new UiViewValidationError(`${mPath}.timeout_ms`, `must be an integer in 1..${maxTimeout}`);
    }
    if (m.input_schema !== undefined) {
      validateBoundedInputSchema(m.input_schema, `${mPath}.input_schema`);
    }
    methodMap.set(name, outputKind);
  }

  const seenPanelIds = new Set();
  for (let i = 0; i < ui.panels.length; i += 1) {
    const p = ui.panels[i];
    const pPath = `${path}.panels[${i}]`;
    if (!isPlainObject(p)) {
      throw new UiViewValidationError(pPath, "must be an object");
    }
    assertAllowedKeys(p, UI_PANEL_KEYS, pPath);
    const id = validatePluginUiIdentifier(p.id, `${pPath}.id`);
    if (seenPanelIds.has(id)) {
      throw new UiViewValidationError(`${pPath}.id`, `duplicate panel id ${id}`);
    }
    seenPanelIds.add(id);
    validateCanonicalText(p.title, PLUGIN_UI_MAX_PANEL_TITLE_LEN, `${pPath}.title`);
    if (p.description !== undefined && p.description !== null) {
      validateCanonicalText(p.description, 160, `${pPath}.description`);
    }
    const slot = p.slot === undefined ? "workbench.inspector" : p.slot;
    if (!SLOT_SET.has(slot)) {
      throw new UiViewValidationError(`${pPath}.slot`, "must be 'workbench.inspector'");
    }
    const renderer = p.renderer === undefined ? "declarative" : p.renderer;
    if (!RENDERER_SET.has(renderer)) {
      throw new UiViewValidationError(`${pPath}.renderer`, "must be 'declarative' or 'webview'");
    }
    if (!Array.isArray(p.contexts) || p.contexts.length < 1 || p.contexts.length > 4) {
      throw new UiViewValidationError(`${pPath}.contexts`, "must be a non-empty array");
    }
    const seenContexts = new Set();
    for (let c = 0; c < p.contexts.length; c += 1) {
      const ctx = p.contexts[c];
      if (!CONTEXT_SET.has(ctx)) {
        throw new UiViewValidationError(`${pPath}.contexts[${c}]`, `unsupported context ${String(ctx)}`);
      }
      if (seenContexts.has(ctx)) {
        throw new UiViewValidationError(`${pPath}.contexts[${c}]`, `duplicate context ${ctx}`);
      }
      seenContexts.add(ctx);
    }

    for (const key of ["methods", "proposal_methods"]) {
      if (p[key] !== undefined && (!Array.isArray(p[key]) || p[key].length > PLUGIN_UI_MAX_RPC_METHODS)) {
        throw new UiViewValidationError(`${pPath}.${key}`, `must be an array of <= ${PLUGIN_UI_MAX_RPC_METHODS} methods`);
      }
    }
    if (p.image_analysis != null && (renderer !== "webview" || p.sandbox?.data_source !== "backend_rpc")) {
      throw new UiViewValidationError(`${pPath}.image_analysis`, "only allowed on backend_rpc webview panels");
    }
    if (renderer === "webview") {
      if (p.sandbox === undefined || p.sandbox === null) {
        throw new UiViewValidationError(`${pPath}.sandbox`, "is required when renderer='webview'");
      }
      let validatedSandbox;
      try {
        validatedSandbox = validateSandboxSpec(p.sandbox, `${pPath}.sandbox`);
      } catch (err) {
        throw new UiViewValidationError(`${pPath}.sandbox`, err.message);
      }
      if (p.proposal_methods?.length) {
        throw new UiViewValidationError(
          `${pPath}.proposal_methods`,
          "webview panels are read-only and must not declare proposal_methods",
        );
      }
      if (validatedSandbox.data_source === "task_summary") {
        if (p.methods?.length || p.initial_method != null) {
          throw new UiViewValidationError(
            pPath,
            "task_summary webview panels must not declare methods or initial_method",
          );
        }
        if (p.view_protocol !== undefined && p.view_protocol !== null) {
          throw new UiViewValidationError(
            `${pPath}.view_protocol`,
            "task_summary webview panels must not declare view_protocol",
          );
        }
        continue;
      }
      validatePanelAnalysis(p, validatedSandbox, methodMap, pPath);
      if (p.image_analysis != null && !p.methods?.length) {
        if (p.initial_method != null || p.view_protocol != null) {
          throw new UiViewValidationError(pPath, "image_analysis-only panels must not declare initial_method or view_protocol");
        }
        continue;
      }
    } else if (p.sandbox != null) {
      throw new UiViewValidationError(`${pPath}.sandbox`, "is only allowed when renderer='webview'");
    }

    if (p.view_protocol != null && p.view_protocol !== PLUGIN_UI_VIEW_PROTOCOL) {
      throw new UiViewValidationError(`${pPath}.view_protocol`, `must be '${PLUGIN_UI_VIEW_PROTOCOL}'`);
    }
    if (!p.methods?.length) {
      throw new UiViewValidationError(`${pPath}.methods`, "must be a non-empty array");
    }
    const seenMethods = new Set();
    for (let m = 0; m < p.methods.length; m += 1) {
      const methodName = validatePluginUiIdentifier(p.methods[m], `${pPath}.methods[${m}]`);
      if (seenMethods.has(methodName)) {
        throw new UiViewValidationError(`${pPath}.methods[${m}]`, `duplicate method ${methodName}`);
      }
      if (!methodMap.has(methodName)) {
        throw new UiViewValidationError(
          `${pPath}.methods[${m}]`,
          `references undeclared RPC method ${methodName}`,
        );
      }
      if (methodMap.get(methodName) !== "ui_view") {
        throw new UiViewValidationError(
          `${pPath}.methods[${m}]`,
          `panel read-only method ${methodName} must be read_only=true ui_view`,
        );
      }
      seenMethods.add(methodName);
    }
    if (p.proposal_methods !== undefined) {
      const seenProposalMethods = new Set();
      for (let pm = 0; pm < p.proposal_methods.length; pm += 1) {
        const pmName = validatePluginUiIdentifier(
          p.proposal_methods[pm],
          `${pPath}.proposal_methods[${pm}]`,
        );
        if (seenProposalMethods.has(pmName)) {
          throw new UiViewValidationError(`${pPath}.proposal_methods[${pm}]`, `duplicate proposal method ${pmName}`);
        }
        if (seenMethods.has(pmName)) {
          throw new UiViewValidationError(
            `${pPath}.proposal_methods[${pm}]`,
            `must not overlap with read-only methods (${pmName})`,
          );
        }
        const pmInfo = methodMap.get(pmName);
        if (!pmInfo) {
          throw new UiViewValidationError(
            `${pPath}.proposal_methods[${pm}]`,
            `references undeclared proposal method ${pmName}`,
          );
        }
        if (pmInfo !== "proposal_bundle") {
          throw new UiViewValidationError(
            `${pPath}.proposal_methods[${pm}]`,
            `proposal method ${pmName} must be read_only=false proposal_bundle`,
          );
        }
        seenProposalMethods.add(pmName);
      }
    }
    const initialMethod = validatePluginUiIdentifier(p.initial_method, `${pPath}.initial_method`);
    if (!seenMethods.has(initialMethod)) {
      throw new UiViewValidationError(
        `${pPath}.initial_method`,
        `initial_method ${initialMethod} must be listed in methods`,
      );
    }
  }
  const hasBackendPanel = ui.panels.some(
    (p) => (p.renderer ?? "declarative") === "declarative" || p.sandbox?.data_source === "backend_rpc",
  );
  if (hasBackendPanel && rawRpcMethods.length === 0) {
    throw new UiViewValidationError(`${path}.rpc_methods`, "must declare at least one method for backend panels");
  }
  if (!hasBackendPanel && rawRpcMethods.length > 0) {
    throw new UiViewValidationError(`${path}.rpc_methods`, "pure-frontend task_summary panels must not declare rpc_methods");
  }
  return ui;
}

const ACTION_FOCUS_KEYS = new Set(["kind", "label", "annotation_id", "frame_index"]);
const ACTION_SEEK_KEYS = new Set(["kind", "label", "frame_index"]);
const ACTION_RPC_KEYS = new Set(["kind", "label", "method", "input", "style"]);

function normalizeAction(raw, path, allowedMethods) {
  if (!isPlainObject(raw)) {
    throw new UiViewValidationError(path, "action must be an object");
  }
  const { kind } = raw;
  if (kind === "focus_annotation") {
    assertAllowedKeys(raw, ACTION_FOCUS_KEYS, path);
    const label = validateCanonicalText(raw.label, 64, `${path}.label`);
    const annotationId = validateCanonicalText(raw.annotation_id, 128, `${path}.annotation_id`);
    const out = { kind: "focus_annotation", label, annotation_id: annotationId };
    if (raw.frame_index !== undefined && raw.frame_index !== null) {
      if (!Number.isInteger(raw.frame_index) || raw.frame_index < 0) {
        throw new UiViewValidationError(`${path}.frame_index`, "must be a non-negative integer");
      }
      out.frame_index = raw.frame_index;
    }
    return out;
  }
  if (kind === "seek_frame") {
    assertAllowedKeys(raw, ACTION_SEEK_KEYS, path);
    const label = validateCanonicalText(raw.label, 64, `${path}.label`);
    if (!Number.isInteger(raw.frame_index) || raw.frame_index < 0) {
      throw new UiViewValidationError(`${path}.frame_index`, "must be a non-negative integer");
    }
    return { kind: "seek_frame", label, frame_index: raw.frame_index };
  }
  if (kind === "invoke_rpc") {
    assertAllowedKeys(raw, ACTION_RPC_KEYS, path);
    const label = validateCanonicalText(raw.label, 64, `${path}.label`);
    const method = validatePluginUiIdentifier(raw.method, `${path}.method`);
    if (allowedMethods && !allowedMethods.has(method)) {
      throw new UiViewValidationError(`${path}.method`, `undeclared RPC method '${method}'`);
    }
    const input = raw.input === undefined ? {} : raw.input;
    if (!isPlainObject(input)) {
      throw new UiViewValidationError(`${path}.input`, "must be an object");
    }
    validateJsonValueBounds(input, 1, PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH, `${path}.input`);
    const style = raw.style === undefined ? "default" : raw.style;
    if (!ACTION_STYLE_SET.has(style)) {
      throw new UiViewValidationError(`${path}.style`, `unsupported style '${String(style)}'`);
    }
    return { kind: "invoke_rpc", label, method, input: { ...input }, style };
  }
  throw new UiViewValidationError(`${path}.kind`, `unsupported read-only action kind '${String(kind)}'`);
}

const METRIC_ITEM_KEYS = new Set(["label", "value", "unit", "tone"]);
const METRIC_ROW_KEYS = new Set(["type", "items"]);
const KV_ITEM_KEYS = new Set(["key", "value", "mono", "tone"]);
const KV_LIST_KEYS = new Set(["type", "title", "items"]);
const TABLE_COL_KEYS = new Set(["key", "label", "align", "mono"]);
const TABLE_ROW_KEYS = new Set(["id", "cells", "action", "tone"]);
const TABLE_KEYS = new Set(["type", "title", "columns", "rows", "empty_text"]);
const FORM_KEYS = new Set(["type", "title", "submit_label", "method", "schema", "initial_values"]);
const ACTION_BAR_KEYS = new Set(["type", "actions"]);
const ALERT_KEYS = new Set(["type", "tone", "title", "message"]);
const MARKDOWN_KEYS = new Set(["type", "content"]);
const SECTION_KEYS = new Set(["type", "title", "description", "collapsible", "default_open", "children"]);
const VIEW_KEYS = new Set(["protocol", "title", "summary", "nodes"]);

function normalizeNode(raw, depth, counter, path, allowedMethods) {
  if (depth > PLUGIN_UI_VIEW_MAX_DEPTH) {
    throw new UiViewValidationError(
      path,
      `exceeds maximum nesting depth of ${PLUGIN_UI_VIEW_MAX_DEPTH}`,
    );
  }
  counter.count += 1;
  if (counter.count > PLUGIN_UI_VIEW_MAX_NODES) {
    throw new UiViewValidationError(
      path,
      `exceeds maximum total node count of ${PLUGIN_UI_VIEW_MAX_NODES}`,
    );
  }
  if (!isPlainObject(raw)) {
    throw new UiViewValidationError(path, "node must be an object");
  }
  const { type } = raw;
  if (type === "metric_row") {
    assertAllowedKeys(raw, METRIC_ROW_KEYS, path);
    if (!Array.isArray(raw.items) || raw.items.length < 1 || raw.items.length > 12) {
      throw new UiViewValidationError(`${path}.items`, "must contain 1..12 items");
    }
    const items = raw.items.map((item, idx) => {
      const iPath = `${path}.items[${idx}]`;
      if (!isPlainObject(item)) throw new UiViewValidationError(iPath, "must be an object");
      assertAllowedKeys(item, METRIC_ITEM_KEYS, iPath);
      const label = validateCanonicalText(item.label, 48, `${iPath}.label`);
      let value = item.value;
      if (typeof value === "string") {
        value = validateCanonicalText(value, 64, `${iPath}.value`);
      } else if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new UiViewValidationError(`${iPath}.value`, "must be a string or finite number");
      }
      const tone = item.tone === undefined ? "neutral" : item.tone;
      if (!TONE_SET.has(tone)) {
        throw new UiViewValidationError(`${iPath}.tone`, `unsupported tone '${String(tone)}'`);
      }
      const out = { label, value, tone };
      if (item.unit !== undefined && item.unit !== null) {
        out.unit = validateCanonicalText(item.unit, 16, `${iPath}.unit`);
      }
      return out;
    });
    return { type: "metric_row", items };
  }
  if (type === "kv_list") {
    assertAllowedKeys(raw, KV_LIST_KEYS, path);
    if (!Array.isArray(raw.items) || raw.items.length < 1 || raw.items.length > 64) {
      throw new UiViewValidationError(`${path}.items`, "must contain 1..64 items");
    }
    const items = raw.items.map((item, idx) => {
      const iPath = `${path}.items[${idx}]`;
      if (!isPlainObject(item)) throw new UiViewValidationError(iPath, "must be an object");
      assertAllowedKeys(item, KV_ITEM_KEYS, iPath);
      const key = validateCanonicalText(item.key, 64, `${iPath}.key`);
      let value = item.value;
      if (typeof value === "string") {
        value = validateCanonicalText(value, 256, `${iPath}.value`);
      } else if (typeof value !== "boolean" && (typeof value !== "number" || !Number.isFinite(value))) {
        throw new UiViewValidationError(`${iPath}.value`, "must be a string, boolean, or finite number");
      }
      const mono = item.mono === undefined ? false : item.mono;
      if (typeof mono !== "boolean") throw new UiViewValidationError(`${iPath}.mono`, "must be a boolean");
      const tone = item.tone === undefined ? "neutral" : item.tone;
      if (!TONE_SET.has(tone)) throw new UiViewValidationError(`${iPath}.tone`, "unsupported tone");
      return { key, value, mono, tone };
    });
    const out = { type: "kv_list", items };
    if (raw.title !== undefined && raw.title !== null) {
      out.title = validateCanonicalText(raw.title, 80, `${path}.title`);
    }
    return out;
  }
  if (type === "table") {
    assertAllowedKeys(raw, TABLE_KEYS, path);
    if (!Array.isArray(raw.columns) || raw.columns.length < 1 || raw.columns.length > 12) {
      throw new UiViewValidationError(`${path}.columns`, "must contain 1..12 columns");
    }
    const colKeys = new Set();
    const columns = raw.columns.map((col, idx) => {
      const cPath = `${path}.columns[${idx}]`;
      if (!isPlainObject(col)) throw new UiViewValidationError(cPath, "must be an object");
      assertAllowedKeys(col, TABLE_COL_KEYS, cPath);
      const key = validateCanonicalText(col.key, 64, `${cPath}.key`);
      if (colKeys.has(key)) throw new UiViewValidationError(`${cPath}.key`, `duplicate column key '${key}'`);
      colKeys.add(key);
      const label = validateCanonicalText(col.label, 64, `${cPath}.label`);
      const align = col.align === undefined ? "left" : col.align;
      if (!ALIGN_SET.has(align)) throw new UiViewValidationError(`${cPath}.align`, "unsupported align");
      const mono = col.mono === undefined ? false : col.mono;
      if (typeof mono !== "boolean") throw new UiViewValidationError(`${cPath}.mono`, "must be a boolean");
      return { key, label, align, mono };
    });
    const rawRows = raw.rows === undefined ? [] : raw.rows;
    if (!Array.isArray(rawRows) || rawRows.length > 200) {
      throw new UiViewValidationError(`${path}.rows`, "must contain 0..200 rows");
    }
    const rowIds = new Set();
    const rows = rawRows.map((row, idx) => {
      const rPath = `${path}.rows[${idx}]`;
      if (!isPlainObject(row)) throw new UiViewValidationError(rPath, "must be an object");
      assertAllowedKeys(row, TABLE_ROW_KEYS, rPath);
      const id = validateCanonicalText(row.id, 128, `${rPath}.id`);
      if (rowIds.has(id)) throw new UiViewValidationError(`${rPath}.id`, `duplicate row id '${id}'`);
      rowIds.add(id);
      if (!isPlainObject(row.cells)) throw new UiViewValidationError(`${rPath}.cells`, "must be an object");
      const cells = {};
      for (const [ck, cv] of Object.entries(row.cells)) {
        if (!colKeys.has(ck)) {
          throw new UiViewValidationError(`${rPath}.cells.${ck}`, "undeclared column");
        }
        if (cv === null) {
          cells[ck] = null;
        } else if (typeof cv === "string") {
          if (cv.length > 256 || hasControlChars(cv)) {
            throw new UiViewValidationError(`${rPath}.cells.${ck}`, "must be <= 256 printable chars");
          }
          cells[ck] = cv;
        } else if (typeof cv === "boolean" || (typeof cv === "number" && Number.isFinite(cv))) {
          cells[ck] = cv;
        } else {
          throw new UiViewValidationError(`${rPath}.cells.${ck}`, "must be a scalar JSON value or null");
        }
      }
      const tone = row.tone === undefined ? "neutral" : row.tone;
      if (!TONE_SET.has(tone)) throw new UiViewValidationError(`${rPath}.tone`, "unsupported tone");
      const out = { id, cells, tone };
      if (row.action !== undefined && row.action !== null) {
        out.action = normalizeAction(row.action, `${rPath}.action`, allowedMethods);
      }
      return out;
    });
    const out = { type: "table", columns, rows };
    if (raw.title !== undefined && raw.title !== null) {
      out.title = validateCanonicalText(raw.title, 80, `${path}.title`);
    }
    if (raw.empty_text !== undefined && raw.empty_text !== null) {
      out.empty_text = validateCanonicalText(raw.empty_text, 160, `${path}.empty_text`);
    }
    return out;
  }
  if (type === "form") {
    assertAllowedKeys(raw, FORM_KEYS, path);
    const submitLabel = validateCanonicalText(raw.submit_label, 40, `${path}.submit_label`);
    const method = validatePluginUiIdentifier(raw.method, `${path}.method`);
    if (allowedMethods && !allowedMethods.has(method)) {
      throw new UiViewValidationError(`${path}.method`, `undeclared RPC method '${method}'`);
    }
    const schema = validateBoundedInputSchema(raw.schema, `${path}.schema`);
    const initialValues = raw.initial_values === undefined ? {} : raw.initial_values;
    if (!isPlainObject(initialValues)) {
      throw new UiViewValidationError(`${path}.initial_values`, "must be an object");
    }
    validateJsonValueBounds(
      initialValues,
      1,
      PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH,
      `${path}.initial_values`,
    );
    const out = {
      type: "form",
      submit_label: submitLabel,
      method,
      schema,
      initial_values: { ...initialValues },
    };
    if (raw.title !== undefined && raw.title !== null) {
      out.title = validateCanonicalText(raw.title, 80, `${path}.title`);
    }
    return out;
  }
  if (type === "action_bar") {
    assertAllowedKeys(raw, ACTION_BAR_KEYS, path);
    if (!Array.isArray(raw.actions) || raw.actions.length < 1 || raw.actions.length > 8) {
      throw new UiViewValidationError(`${path}.actions`, "must contain 1..8 actions");
    }
    const actions = raw.actions.map((a, idx) =>
      normalizeAction(a, `${path}.actions[${idx}]`, allowedMethods),
    );
    return { type: "action_bar", actions };
  }
  if (type === "alert") {
    assertAllowedKeys(raw, ALERT_KEYS, path);
    const tone = raw.tone === undefined ? "info" : raw.tone;
    if (!ALERT_TONES.has(tone)) {
      throw new UiViewValidationError(`${path}.tone`, `unsupported alert tone '${String(tone)}'`);
    }
    const title = validateCanonicalText(raw.title, 80, `${path}.title`);
    const out = { type: "alert", tone, title };
    if (raw.message !== undefined && raw.message !== null) {
      out.message = validateCanonicalText(raw.message, 500, `${path}.message`, true);
    }
    return out;
  }
  if (type === "markdown") {
    assertAllowedKeys(raw, MARKDOWN_KEYS, path);
    if (
      typeof raw.content !== "string" ||
      !raw.content.trim() ||
      raw.content.length > 8192 ||
      hasControlChars(raw.content, true)
    ) {
      throw new UiViewValidationError(`${path}.content`, "must be 1..8192 printable characters");
    }
    return { type: "markdown", content: raw.content };
  }
  if (type === "section") {
    assertAllowedKeys(raw, SECTION_KEYS, path);
    const title = validateCanonicalText(raw.title, 80, `${path}.title`);
    const collapsible = raw.collapsible === undefined ? false : raw.collapsible;
    const defaultOpen = raw.default_open === undefined ? true : raw.default_open;
    if (typeof collapsible !== "boolean") {
      throw new UiViewValidationError(`${path}.collapsible`, "must be a boolean");
    }
    if (typeof defaultOpen !== "boolean") {
      throw new UiViewValidationError(`${path}.default_open`, "must be a boolean");
    }
    if (!Array.isArray(raw.children) || raw.children.length < 1 || raw.children.length > 64) {
      throw new UiViewValidationError(`${path}.children`, "must contain 1..64 child nodes");
    }
    const children = raw.children.map((child, idx) =>
      normalizeNode(child, depth + 1, counter, `${path}.children[${idx}]`, allowedMethods),
    );
    const out = {
      type: "section",
      title,
      collapsible,
      default_open: defaultOpen,
      children,
    };
    if (raw.description !== undefined && raw.description !== null) {
      out.description = validateCanonicalText(raw.description, 240, `${path}.description`);
    }
    return out;
  }
  throw new UiViewValidationError(`${path}.type`, `unsupported node type '${String(type)}'`);
}

export function validateUiView(payload, options = {}) {
  if (!isPlainObject(payload)) {
    throw new UiViewValidationError("", "view must be an object");
  }
  assertAllowedKeys(payload, VIEW_KEYS, "");
  const protocol = payload.protocol === undefined ? PLUGIN_UI_VIEW_PROTOCOL : payload.protocol;
  if (protocol !== PLUGIN_UI_VIEW_PROTOCOL) {
    throw new UiViewValidationError("protocol", `must be '${PLUGIN_UI_VIEW_PROTOCOL}'`);
  }
  if (!Array.isArray(payload.nodes) || payload.nodes.length < 1 || payload.nodes.length > PLUGIN_UI_VIEW_MAX_NODES) {
    throw new UiViewValidationError("nodes", `must contain 1..${PLUGIN_UI_VIEW_MAX_NODES} nodes`);
  }
  const allowedMethods = options.allowedMethods ? new Set(options.allowedMethods) : null;
  const counter = { count: 0 };
  const nodes = payload.nodes.map((node, idx) =>
    normalizeNode(node, 1, counter, `nodes[${idx}]`, allowedMethods),
  );
  const out = { protocol: PLUGIN_UI_VIEW_PROTOCOL, nodes };
  if (payload.title !== undefined && payload.title !== null) {
    out.title = validateCanonicalText(payload.title, 64, "title");
  }
  if (payload.summary !== undefined && payload.summary !== null) {
    out.summary = validateCanonicalText(payload.summary, 240, "summary");
  }
  const bytes = Buffer.byteLength(JSON.stringify(out), "utf8");
  if (bytes > PLUGIN_UI_MAX_PAYLOAD_BYTES) {
    throw new UiViewValidationError(
      "",
      `serialized view exceeds maximum size of ${PLUGIN_UI_MAX_PAYLOAD_BYTES} bytes`,
    );
  }
  return out;
}

// ---------------------------------------------------------------------------
// Author-facing builders (byte-identical JSON parity with Python SDK)
// ---------------------------------------------------------------------------

export function focusAnnotation(label, annotationId, options = {}) {
  return normalizeAction(
    {
      kind: "focus_annotation",
      label,
      annotation_id: annotationId,
      ...(options.frameIndex !== undefined ? { frame_index: options.frameIndex } : {}),
    },
    "action",
    null,
  );
}

export function seekFrame(label, frameIndex) {
  return normalizeAction({ kind: "seek_frame", label, frame_index: frameIndex }, "action", null);
}

export function invokeRpc(label, method, options = {}) {
  return normalizeAction(
    {
      kind: "invoke_rpc",
      label,
      method,
      input: options.input ?? {},
      style: options.style ?? "default",
    },
    "action",
    null,
  );
}

export function metricItem(label, value, options = {}) {
  const out = { label, value, tone: options.tone ?? "neutral" };
  if (options.unit !== undefined && options.unit !== null) out.unit = options.unit;
  return out;
}

export function metricRow(items) {
  return normalizeNode({ type: "metric_row", items }, 1, { count: 0 }, "node", null);
}

export function kvItem(key, value, options = {}) {
  return { key, value, mono: options.mono ?? false, tone: options.tone ?? "neutral" };
}

export function kvList(items, options = {}) {
  return normalizeNode(
    {
      type: "kv_list",
      items,
      ...(options.title !== undefined ? { title: options.title } : {}),
    },
    1,
    { count: 0 },
    "node",
    null,
  );
}

export function tableColumn(key, label, options = {}) {
  return { key, label, align: options.align ?? "left", mono: options.mono ?? false };
}

export function tableRow(id, cells, options = {}) {
  const out = { id, cells, tone: options.tone ?? "neutral" };
  if (options.action !== undefined && options.action !== null) out.action = options.action;
  return out;
}

export function table(columns, rows = [], options = {}) {
  return normalizeNode(
    {
      type: "table",
      columns,
      rows,
      ...(options.title !== undefined ? { title: options.title } : {}),
      ...(options.emptyText !== undefined ? { empty_text: options.emptyText } : {}),
    },
    1,
    { count: 0 },
    "node",
    null,
  );
}

export function form(method, schema, options) {
  return normalizeNode(
    {
      type: "form",
      method,
      schema,
      submit_label: options.submitLabel,
      initial_values: options.initialValues ?? {},
      ...(options.title !== undefined ? { title: options.title } : {}),
    },
    1,
    { count: 0 },
    "node",
    null,
  );
}

export function actionBar(actions) {
  return normalizeNode({ type: "action_bar", actions }, 1, { count: 0 }, "node", null);
}

export function alert(title, options = {}) {
  return normalizeNode(
    {
      type: "alert",
      title,
      tone: options.tone ?? "info",
      ...(options.message !== undefined ? { message: options.message } : {}),
    },
    1,
    { count: 0 },
    "node",
    null,
  );
}

export function markdown(content) {
  return normalizeNode({ type: "markdown", content }, 1, { count: 0 }, "node", null);
}

export function section(title, children, options = {}) {
  return normalizeNode(
    {
      type: "section",
      title,
      children,
      collapsible: options.collapsible ?? false,
      default_open: options.defaultOpen ?? true,
      ...(options.description !== undefined ? { description: options.description } : {}),
    },
    1,
    { count: 0 },
    "node",
    null,
  );
}

export function uiView(nodes, options = {}) {
  const payload = {
    protocol: PLUGIN_UI_VIEW_PROTOCOL,
    nodes,
    ...(options.title !== undefined ? { title: options.title } : {}),
    ...(options.summary !== undefined ? { summary: options.summary } : {}),
  };
  return validateUiView(payload, { allowedMethods: options.allowedMethods });
}

export const EXTENSION_MANIFEST_SCHEMA: "yoao-extension-manifest/v1";
export const INFERENCE_PROTOCOL_VERSION: "yoao-inference/v2";
export const INFERENCE_WIRE_PROTOCOL_VERSION: "2.0";
export const FORMAT_ADAPTER_PROTOCOL_VERSION: "yoao-format-adapter/stdio-v1";
export const ALLOWED_ICON_EXTENSIONS: readonly [".png", ".webp", ".svg"];
export const MAX_ICON_BYTES: 65536;
export const INFERENCE_EXECUTION_MODES: readonly ["container", "direct", "uv_venv"];
export const TARGET_OS_VALUES: readonly ["linux", "darwin", "windows"];
export const TARGET_ARCH_VALUES: readonly ["amd64", "arm64"];
export const TARGET_DEVICE_VALUES: readonly ["cpu", "cuda", "mps", "rocm"];
export const TARGET_EXECUTION_MODES: readonly ["container", "uv_venv"];
export const INFERENCE_TASK_VALUES: readonly [
  "detect",
  "segment",
  "classify",
  "pose",
  "obb",
  "ocr",
  "doc_layout",
  "tracker",
  "interactive_seg",
];
export const INFERENCE_CAPABILITIES: readonly [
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
];
export const TRAINER_PROTOCOL_VERSION: "yoao-trainer/v1";
export const SHA256_PATTERN: "^[0-9a-f]{64}$";
export const PREVIEW_SEED_MAX: number;
export const PREVIEW_MAX_SOURCES: number;
export const PREVIEW_MAX_OUTPUTS: number;
export const PREVIEW_MAX_EDGE: number;
export const PREVIEW_MAX_SOURCE_BYTES: number;
export const PREVIEW_MAX_POOL_BYTES: number;
export const PREVIEW_MAX_SOURCE_PIXELS: number;
export const PREVIEW_MAX_POOL_PIXELS: number;
export const PREVIEW_MAX_SOURCE_BOXES: number;
export const PREVIEW_MAX_POOL_BOXES: number;
export const PREVIEW_MAX_OUTPUT_BOXES: number;
export const PREVIEW_MAX_OUTPUT_BYTES: number;

export type ExtensionPoint =
  | "inference"
  | "format_adapter"
  | "trainer"
  | "theme";

export type InferenceExecutionMode = "container" | "direct" | "uv_venv";
export type TargetOs = "linux" | "darwin" | "windows";
export type TargetArch = "amd64" | "arm64";
export type TargetDevice = "cpu" | "cuda" | "mps" | "rocm";
export type TargetExecutionMode = "container" | "uv_venv";
export type InferenceTask =
  | "detect"
  | "segment"
  | "classify"
  | "pose"
  | "obb"
  | "ocr"
  | "doc_layout"
  | "tracker"
  | "interactive_seg";
export type InferenceCapability =
  | "inference"
  | "detection"
  | "segmentation"
  | "interactive"
  | "video_tracking"
  | "ocr"
  | "classification"
  | "obb"
  | "pose"
  | "doc_layout"
  | "managed_models"
  | "managed_evaluation";

export interface InferenceComputeV1 {
  device: "cpu" | "cuda" | "mps";
  gpu_memory_mb?: number;
}

export interface InferenceModelCapabilityV1 {
  id: string;
  task: InferenceTask;
  is_interactive: boolean;
  supported_prompts: string[];
  supported_inputs: string[];
  supported_geometric_outputs: string[];
}

export interface InferencePoolTopologyV1 {
  cap: number;
}

export interface InferenceManagedModelCompatibilityV1 {
  framework: string;
  format: string | null;
  runtime_device: "cpu" | "cuda" | "mps";
}

export interface CatalogWeightAssetV1 {
  id: string;
  path: string;
  size_bytes?: number | null;
  sha256?: string | null;
  license?: string;
  redistributable?: boolean;
  auth_scope?: string | null;
  license_terms?: string | null;
  source_url?: string | null;
  acquisition_instructions?: string | null;
}

export interface CatalogTargetArtifactV1 {
  os?: TargetOs;
  arch: TargetArch;
  device?: TargetDevice;
  execution_mode?: TargetExecutionMode;
  python_version?: string | null;
  artifact?: string | null;
  lockfile?: string | null;
  lockfile_sha256?: string | null;
  entrypoint?: string[] | null;
  weights?: CatalogWeightAssetV1[];
}

export interface CatalogArtifactsManifestV1 {
  schema_version?: 1;
  python_version?: string | null;
  lockfile?: string | null;
  lockfile_sha256?: string | null;
  artifact?: string | null;
  entrypoint?: string[] | null;
  models?: string[];
  weights?: CatalogWeightAssetV1[];
  target_artifacts: CatalogTargetArtifactV1[];
}

export interface InferenceRuntimeTargetV1 {
  execution_mode: TargetExecutionMode;
  os?: TargetOs;
  arch: TargetArch;
  device: "cpu" | "cuda" | "mps";
  entrypoint: string[];
  resource?: { memory_mb: number } | null;
  gpu_memory_mb?: number;
  extras?: string[];
  system_dependencies?: string[];
  capabilities?: InferenceCapability[] | null;
  models?: InferenceModelCapabilityV1[] | null;
  managed_model_compatibility?: InferenceManagedModelCompatibilityV1[] | null;
  asset_manifest_sha256?: string | null;
  weight_plan?: InferenceExtensionV1["weight_plan"];
}

export interface InferenceExtensionV1 {
  execution_mode: InferenceExecutionMode;
  models: InferenceModelCapabilityV1[];
  pools: Record<string, InferencePoolTopologyV1>;
  compute: InferenceComputeV1;
  runtime_targets?: InferenceRuntimeTargetV1[];
  sdk_compatibility?: string | null;
  asset_manifest_sha256?: string | null;
  allowed_asset_sources?: string[];
  managed_model_compatibility?: InferenceManagedModelCompatibilityV1[];
  python_version?: string | null;
  lockfile?: string | null;
  lockfile_sha256?: string | null;
  target_artifacts?: CatalogTargetArtifactV1[];
  weights?: CatalogWeightAssetV1[];
  weight_plan?: {
    weights: Array<CatalogWeightAssetV1 & {
      sha256: string;
      size_bytes: number;
      license: string;
      auth_scope: string;
      redistributable: boolean;
      source_url: string;
    }>;
    selections: Array<{
      model_id: string;
      variants: Record<string, string>;
      asset_free: false;
      assets: Array<{ path: string; size_bytes: number; sha256: string }>;
    }>;
  };
}

export type TrainerCapability = "train" | "evaluate" | "preview" | "export_weights";
export type FormatAdapterCapability = "import" | "export";
export type FormatAdapterMediaType = "image" | "video" | "lidar";
export type ThemeCapability = "light" | "dark" | "theme.light" | "theme.dark" | "wcag-aa";

export interface FormatAdapterImportSpecV1 {
  accept?: string[];
  options?: Record<string, unknown>;
}

export interface FormatAdapterExportSpecV1 {
  options?: Record<string, unknown>;
  includes_media?: boolean;
}

export interface FormatAdapterExtensionStdioV1 {
  format_id: string;
  adapter_version: string;
  manifest_version?: string;
  group?: string | null;
  group_label?: string | null;
  group_description?: string | null;
  media_types: FormatAdapterMediaType[];
  import?: FormatAdapterImportSpecV1 | null;
  export?: FormatAdapterExportSpecV1 | null;
}

export interface ExtensionManifestBaseV1 {
  manifest_schema: "yoao-extension-manifest/v1";
  plugin_id: string;
  version: string;
  display_name?: string | null;
  description?: string | null;
  homepage?: string | null;
  publisher: string;
  license: string;
  artifact?: string | null;
  icon?: string | null;
}

export interface InferenceExtensionManifestV1 extends ExtensionManifestBaseV1 {
  extension_point: "inference";
  protocol_version: "yoao-inference/v2";
  capabilities: InferenceCapability[];
  entrypoint?: string[] | null;
  resource?: { memory_mb: number } | null;
  extension: InferenceExtensionV1;
  ui?: PluginUiManifestV1 | null;
}

export interface TrainerExtensionManifestV1 extends ExtensionManifestBaseV1 {
  extension_point: "trainer";
  protocol_version: "yoao-trainer/v1";
  capabilities: TrainerCapability[];
  entrypoint: string[];
  resource: { memory_mb: number };
  extension?: Record<string, unknown>;
}

export interface FormatAdapterExtensionManifestV1 extends ExtensionManifestBaseV1 {
  extension_point: "format_adapter";
  protocol_version: "yoao-format-adapter/stdio-v1";
  capabilities: FormatAdapterCapability[];
  entrypoint: string[];
  resource?: { memory_mb: number } | null;
  artifact?: null;
  extension: FormatAdapterExtensionStdioV1;
}

export interface ThemeExtensionManifestV1 extends ExtensionManifestBaseV1 {
  extension_point: "theme";
  protocol_version: "yoao-theme/v1";
  capabilities: ThemeCapability[];
  entrypoint?: string[] | null;
  resource?: { memory_mb: number } | null;
  artifact?: null;
  extension?: Record<string, unknown>;
}

export type ExtensionManifestV1 =
  | InferenceExtensionManifestV1
  | TrainerExtensionManifestV1
  | FormatAdapterExtensionManifestV1
  | ThemeExtensionManifestV1;

export interface ThemeTokensDocument {
  light?: Record<string, string>;
  dark?: Record<string, string>;
}

export interface ServingCompatibilityV1 {
  framework: string;
  format: string | null;
  training_runtime?: Record<string, unknown>;
  compatible_serving_runtimes?: Array<Record<string, unknown>>;
}

export interface TrainerArchitectureV1 {
  id: string;
  family: string;
  tasks: string[];
  end2end?: boolean;
  base_asset_filename?: string | null;
  base_asset_sha256?: string | null;
}

export interface TrainerCapabilitiesV1 {
  protocol_version: "yoao-trainer/v1";
  framework_id: string;
  framework_version: string;
  runtime_versions?: Record<string, string>;
  supported_tasks: string[];
  supported_dataset_contracts: string[];
  architectures: TrainerArchitectureV1[];
  parameter_schema?: Record<string, unknown>;
  evaluator_descriptors?: Record<string, Record<string, unknown>>;
  policy_digests?: Record<string, string>;
  serving_compatibility?: ServingCompatibilityV1[];
}

export interface ValidationIssueV1 {
  code: string;
  message: string;
  field?: string | null;
}

export interface ValidateConfigValidResultV1 {
  protocol_version: "yoao-trainer/v1";
  valid: true;
  schema_id: string;
  schema_digest: string;
  resolved_config?: Record<string, unknown>;
  effective_values?: Record<string, unknown>;
  origins?: Record<string, string>;
  inactive?: Record<string, string>;
  issues?: readonly [];
}

export interface ValidateConfigInvalidResultV1 {
  protocol_version: "yoao-trainer/v1";
  valid: false;
  schema_id?: string | null;
  schema_digest?: string | null;
  resolved_config?: Record<string, unknown>;
  effective_values?: Record<string, unknown>;
  origins?: Record<string, string>;
  inactive?: Record<string, string>;
  issues: [ValidationIssueV1, ...ValidationIssueV1[]];
}

export type ValidateConfigResultV1 =
  | ValidateConfigValidResultV1
  | ValidateConfigInvalidResultV1;

export interface TrainSpecV1 {
  protocol_version: "yoao-trainer/v1";
  run_id: string;
  attempt_id: string;
  framework_id: string;
  task: string;
  architecture_id: string;
  dataset_contract: string;
  dataset_dir: string;
  dataset_snapshot_digest: string;
  config_digest: string;
  classes_digest: string;
  schema_id?: string | null;
  schema_digest?: string | null;
  parameters?: Record<string, unknown>;
  base_weights_path?: string | null;
  resume_checkpoint_path?: string | null;
  init_weights_path?: string | null;
  native_budget?: Record<string, unknown> | null;
}

export interface TrainEventBaseV1 {
  seq: number;
  total_epochs?: number | null;
  metrics?: Record<string, unknown>;
  detail?: Record<string, unknown>;
}

export interface TrainPhaseEventV1 extends TrainEventBaseV1 {
  kind: "phase";
  phase: string;
  epoch?: number | null;
  progress?: number | null;
}

export interface TrainEpochEventV1 extends TrainEventBaseV1 {
  kind: "epoch";
  epoch: number;
  phase?: string | null;
  progress?: number | null;
}

export interface TrainProgressEventV1 extends TrainEventBaseV1 {
  kind: "progress";
  progress: number;
  phase?: string | null;
  epoch?: number | null;
}

export interface TrainCheckpointEventV1 extends TrainEventBaseV1 {
  kind: "checkpoint";
  epoch: number;
  phase?: string | null;
  progress?: number | null;
}

export interface TrainWarningEventV1 extends TrainEventBaseV1 {
  kind: "warning";
  phase?: string | null;
  epoch?: number | null;
  progress?: number | null;
  detail: Record<string, unknown>;
}

export type TrainEventV1 =
  | TrainPhaseEventV1
  | TrainEpochEventV1
  | TrainProgressEventV1
  | TrainCheckpointEventV1
  | TrainWarningEventV1;

export interface TrainArtifactV1 {
  role: "weights" | "checkpoint" | "metrics" | "config" | "input_membership" | "extra";
  filename: string;
  sha256: string;
  size_bytes: number;
}

export interface TrainReceiptBaseV1 {
  protocol_version: "yoao-trainer/v1";
  artifacts?: TrainArtifactV1[];
  serving_compatibility?: ServingCompatibilityV1 | null;
}

export interface TrainSucceededReceiptV1 extends TrainReceiptBaseV1 {
  status: "succeeded";
  failure_code?: null;
  failure_message?: null;
}

export interface TrainFailedReceiptV1 extends TrainReceiptBaseV1 {
  status: "failed";
  failure_code: string;
  failure_message?: string | null;
}

export interface TrainCancelledReceiptV1 extends TrainReceiptBaseV1 {
  status: "cancelled";
  failure_code?: string | null;
  failure_message?: string | null;
}

export type TrainReceiptV1 =
  | TrainSucceededReceiptV1
  | TrainFailedReceiptV1
  | TrainCancelledReceiptV1;

export interface PreviewSourceV1 {
  task_id: string;
  filename: string;
  sha256: string;
  width: number;
  height: number;
  size_bytes: number;
  box_count: number;
  label_path?: string | null;
  label_sha256?: string | null;
}

export interface PreviewSpecV1 {
  protocol_version: "yoao-trainer/v1";
  preview_id: string;
  framework_id: string;
  task: string;
  architecture_id: string;
  input_digest: string;
  config_digest: string;
  dataset_snapshot_digest: string;
  policy_digest: string;
  seed: number;
  epoch: number;
  count: number;
  sources: PreviewSourceV1[];
  parameters?: Record<string, unknown>;
  native_values?: Record<string, unknown>;
  pool_summary?: Record<string, unknown>;
}

export interface PreviewOutputV1 {
  filename: string;
  sha256: string;
  size_bytes: number;
  width: number;
  height: number;
  box_count: number;
  metadata?: Record<string, unknown>;
}

export interface PreviewReportBaseV1 {
  protocol_version: "yoao-trainer/v1";
  input_digest: string;
  policy_digest: string;
  warnings?: string[];
  runtime?: Record<string, unknown>;
  details?: Record<string, unknown>;
}

export interface PreviewSucceededReportV1 extends PreviewReportBaseV1 {
  status: "succeeded";
  cuda_initialized?: false;
  outputs: [PreviewOutputV1, ...PreviewOutputV1[]];
  failure_code?: null;
  failure_message?: null;
}

export interface PreviewFailedReportV1 extends PreviewReportBaseV1 {
  status: "failed";
  cuda_initialized?: boolean;
  outputs?: PreviewOutputV1[];
  failure_code: string;
  failure_message?: string | null;
}

export type PreviewReportV1 =
  | PreviewSucceededReportV1
  | PreviewFailedReportV1;

export function validateManifest(manifest: unknown): ExtensionManifestV1;
export function validateSafeIconPath(
  value: unknown,
  fieldName?: string,
  maxLength?: number,
): string;
export function validateCatalogArtifacts(payload: unknown): CatalogArtifactsManifestV1;
export function validateThemeTokens(themeDoc: unknown): ThemeTokensDocument;
export function readSecret(
  env: Record<string, string | undefined> | undefined,
  valueKey: string,
  fileKey: string,
): string;
export function verifyBearerToken(
  authorizationHeader: string | undefined,
  expectedToken: string,
): boolean;
export function canonicalJsonDigest(payload: object): string;
export function trainerEntrypointDigest(entrypoint: readonly string[]): string;
export function validateServingCompatibility(payload: unknown): ServingCompatibilityV1;
export function validateTrainerCapabilities(payload: unknown): TrainerCapabilitiesV1;
export function validateConfigResult(payload: unknown): ValidateConfigResultV1;
export function validateTrainSpec(payload: unknown): TrainSpecV1;
export function validateTrainEvent(payload: unknown): TrainEventV1;
export function validateTrainReceipt(payload: unknown): TrainReceiptV1;
export function validatePreviewSpec(payload: unknown): PreviewSpecV1;
export function validatePreviewReport(payload: unknown): PreviewReportV1;

export type PluginUiContext =
  | "annotate:image"
  | "annotate:video"
  | "review:image"
  | "review:video";
export type PluginUiTone = "neutral" | "info" | "positive" | "caution" | "danger";
export type PluginUiAlertTone = "info" | "positive" | "caution" | "danger";

export type PluginUiRpcMethodV1 =
  | {
      name: string;
      description?: string | null;
      read_only: true;
      output_kind?: "ui_view";
      view_protocol?: "yoao-ui-view/v1";
      timeout_ms?: number;
      input_schema?: Record<string, unknown>;
    }
  | {
      name: string;
      description?: string | null;
      read_only: false;
      output_kind: "proposal_bundle";
      proposal_protocol?: "yoao-ui-proposal/v1";
      timeout_ms?: number;
      input_schema?: Record<string, unknown>;
    };

export interface PluginUiPanelV1 {
  id: string;
  title: string;
  description?: string | null;
  slot?: "workbench.inspector";
  renderer?: "declarative";
  view_protocol?: "yoao-ui-view/v1";
  contexts: PluginUiContext[];
  methods: string[];
  proposal_methods?: string[];
  initial_method: string;
}

export interface PluginUiManifestV1 {
  panels: PluginUiPanelV1[];
  rpc_methods: PluginUiRpcMethodV1[];
}

export type PluginUiActionV1 =
  | { kind: "focus_annotation"; label: string; annotation_id: string; frame_index?: number }
  | { kind: "seek_frame"; label: string; frame_index: number }
  | {
      kind: "invoke_rpc";
      label: string;
      method: string;
      input?: Record<string, unknown>;
      style?: "default" | "primary" | "ghost";
    };

export interface UiMetricItemV1 {
  label: string;
  value: string | number;
  unit?: string;
  tone?: PluginUiTone;
}

export interface UiKvItemV1 {
  key: string;
  value: string | number | boolean;
  mono?: boolean;
  tone?: PluginUiTone;
}

export interface UiTableColumnV1 {
  key: string;
  label: string;
  align?: "left" | "right" | "center";
  mono?: boolean;
}

export interface UiTableRowV1 {
  id: string;
  cells: Record<string, string | number | boolean | null>;
  action?: PluginUiActionV1;
  tone?: PluginUiTone;
}

export type PluginUiNodeV1 =
  | { type: "metric_row"; items: UiMetricItemV1[] }
  | { type: "kv_list"; title?: string; items: UiKvItemV1[] }
  | {
      type: "table";
      title?: string;
      columns: UiTableColumnV1[];
      rows?: UiTableRowV1[];
      empty_text?: string;
    }
  | {
      type: "form";
      title?: string;
      submit_label: string;
      method: string;
      schema: Record<string, unknown>;
      initial_values?: Record<string, unknown>;
    }
  | { type: "action_bar"; actions: PluginUiActionV1[] }
  | { type: "alert"; tone?: PluginUiAlertTone; title: string; message?: string }
  | { type: "markdown"; content: string }
  | {
      type: "section";
      title: string;
      description?: string;
      collapsible?: boolean;
      default_open?: boolean;
      children: PluginUiNodeV1[];
    };

export interface PluginUiViewV1 {
  protocol: "yoao-ui-view/v1";
  title?: string;
  summary?: string;
  nodes: PluginUiNodeV1[];
}

export class UiViewValidationError extends Error {
  readonly path: string;
  readonly reason: string;
  constructor(path: string, reason: string);
}

export function validatePluginUiIdentifier(value: unknown, path?: string): string;
export function validateBoundedInputSchema(schema: unknown, path?: string): Record<string, unknown>;
export function validatePluginUiManifest(ui: unknown, path?: string): PluginUiManifestV1;
export function validateUiView(
  payload: unknown,
  options?: { allowedMethods?: readonly string[] },
): PluginUiViewV1;
export function focusAnnotation(
  label: string,
  annotationId: string,
  options?: { frameIndex?: number },
): Extract<PluginUiActionV1, { kind: "focus_annotation" }>;
export function seekFrame(
  label: string,
  frameIndex: number,
): Extract<PluginUiActionV1, { kind: "seek_frame" }>;
export function invokeRpc(
  label: string,
  method: string,
  options?: { input?: Record<string, unknown>; style?: "default" | "primary" | "ghost" },
): Extract<PluginUiActionV1, { kind: "invoke_rpc" }>;
export function metricItem(
  label: string,
  value: string | number,
  options?: { unit?: string; tone?: PluginUiTone },
): UiMetricItemV1;
export function metricRow(items: UiMetricItemV1[]): Extract<PluginUiNodeV1, { type: "metric_row" }>;
export function kvItem(
  key: string,
  value: string | number | boolean,
  options?: { mono?: boolean; tone?: PluginUiTone },
): UiKvItemV1;
export function kvList(
  items: UiKvItemV1[],
  options?: { title?: string },
): Extract<PluginUiNodeV1, { type: "kv_list" }>;
export function tableColumn(
  key: string,
  label: string,
  options?: { align?: "left" | "right" | "center"; mono?: boolean },
): UiTableColumnV1;
export function tableRow(
  id: string,
  cells: Record<string, string | number | boolean | null>,
  options?: { action?: PluginUiActionV1; tone?: PluginUiTone },
): UiTableRowV1;
export function table(
  columns: UiTableColumnV1[],
  rows?: UiTableRowV1[],
  options?: { title?: string; emptyText?: string },
): Extract<PluginUiNodeV1, { type: "table" }>;
export function form(
  method: string,
  schema: Record<string, unknown>,
  options: { submitLabel: string; title?: string; initialValues?: Record<string, unknown> },
): Extract<PluginUiNodeV1, { type: "form" }>;
export function actionBar(
  actions: PluginUiActionV1[],
): Extract<PluginUiNodeV1, { type: "action_bar" }>;
export function alert(
  title: string,
  options?: { tone?: PluginUiAlertTone; message?: string },
): Extract<PluginUiNodeV1, { type: "alert" }>;
export function markdown(content: string): Extract<PluginUiNodeV1, { type: "markdown" }>;
export function section(
  title: string,
  children: PluginUiNodeV1[],
  options?: { description?: string; collapsible?: boolean; defaultOpen?: boolean },
): Extract<PluginUiNodeV1, { type: "section" }>;
export function uiView(
  nodes: PluginUiNodeV1[],
  options?: { title?: string; summary?: string; allowedMethods?: readonly string[] },
): PluginUiViewV1;

export const PLUGIN_UI_PROPOSAL_PROTOCOL: "yoao-ui-proposal/v1";
export const PLUGIN_UI_PROPOSAL_MAX_CANDIDATES: 500;
export const PLUGIN_UI_PROPOSAL_MAX_POLYGON_POINTS: 512;
export const FORBIDDEN_ATTRIBUTE_PATCH_KEYS: ReadonlySet<string>;

export type ProposalCandidateGeometryV1 =
  | { type: "bbox"; x: number; y: number; w: number; h: number }
  | { type: "polygon"; points: [number, number][] };

export interface ProposalCandidateV1 {
  id: string;
  label: string;
  geometry: ProposalCandidateGeometryV1;
  score?: number;
  attributes?: Record<string, unknown>;
  frame_index?: number;
  summary?: string;
}

export interface ProposalAttributePatchV1 {
  annotation_id: string;
  expected_version: number;
  attributes: Record<string, unknown>;
  reason?: string;
}

export type ProposalBundleV1 =
  | {
      protocol: "yoao-ui-proposal/v1";
      kind: "propose_candidates";
      request_id: string;
      source_revision: string;
      title?: string;
      summary?: string;
      candidates: ProposalCandidateV1[];
    }
  | {
      protocol: "yoao-ui-proposal/v1";
      kind: "patch_selected_attributes";
      request_id: string;
      source_revision: string;
      title?: string;
      summary?: string;
      patch: ProposalAttributePatchV1;
    };

export function bboxCandidate(params: {
  id: string;
  label: string;
  x: number;
  y: number;
  w: number;
  h: number;
  score?: number;
  attributes?: Record<string, unknown>;
  frame_index?: number;
  summary?: string;
}): ProposalCandidateV1;

export function polygonCandidate(params: {
  id: string;
  label: string;
  points: readonly (readonly [number, number])[];
  score?: number;
  attributes?: Record<string, unknown>;
  frame_index?: number;
  summary?: string;
}): ProposalCandidateV1;

export function proposeCandidatesBundle(params: {
  candidates: readonly ProposalCandidateV1[];
  request_id: string;
  source_revision: string;
  title?: string;
  summary?: string;
}): Extract<ProposalBundleV1, { kind: "propose_candidates" }>;

export function patchSelectedAttributesBundle(params: {
  annotation_id: string;
  expected_version: number;
  attributes: Record<string, unknown>;
  request_id: string;
  source_revision: string;
  reason?: string;
  title?: string;
  summary?: string;
}): Extract<ProposalBundleV1, { kind: "patch_selected_attributes" }>;

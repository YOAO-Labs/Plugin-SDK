import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { generateKeyPairSync } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import * as sdk from "@yoao/plugin-sdk";
const {
  EXTENSION_MANIFEST_SCHEMA,
  FORMAT_ADAPTER_PROTOCOL_VERSION,
  INFERENCE_CAPABILITIES,
  INFERENCE_EXECUTION_MODES,
  INFERENCE_PROTOCOL_VERSION,
  INFERENCE_TASK_VALUES,
  INFERENCE_WIRE_PROTOCOL_VERSION,
  PREVIEW_MAX_POOL_BYTES,
  PREVIEW_MAX_SOURCE_BYTES,
  SHA256_PATTERN,
  TRAINER_PROTOCOL_VERSION,
  bboxCandidate,
  buildPluginSignaturePayload,
  canonicalJsonDigest,
  patchSelectedAttributesBundle,
  polygonCandidate,
  proposeCandidatesBundle,
  readSecret,
  signPluginManifest,
  trainerEntrypointDigest,
  validateCatalogArtifacts,
  validateConfigResult,
  validateManifest,
  validatePluginUiManifest,
  validatePreviewReport,
  validatePreviewSpec,
  validateSafeIconPath,
  validateServingCompatibility,
  validateThemeTokens,
  validateTrainEvent,
  validateTrainReceipt,
  validateTrainSpec,
  validateTrainerCapabilities,
  verifyBearerToken,
  verifyPluginSignature,
} = sdk;

const sdkMetadata = new URL("../package.json", import.meta.resolve("@yoao/plugin-sdk"));
const legacySdk = JSON.parse(fs.readFileSync(sdkMetadata, "utf8")).version.startsWith("0.3.");

const DIGEST_A = "a".repeat(64);
const DIGEST_B = "b".repeat(64);
const DIGEST_C = "c".repeat(64);
const DIGEST_D = "d".repeat(64);
const DIGEST_E = "e".repeat(64);

test("validateManifest accepts theme and trainer manifests and rejects shell/source_tier", () => {
  const themeManifest = validateManifest({
    manifest_schema: EXTENSION_MANIFEST_SCHEMA,
    extension_point: "theme",
    plugin_id: "yoao.theme.midnight",
    version: "1.0.0",
    display_name: "Midnight",
    publisher: "YOAO Official",
    license: "MIT",
    protocol_version: "yoao-theme/v1",
    capabilities: ["dark"],
    extension: { theme_id: "midnight", tokens_file: "tokens.json" },
  });
  assert.equal(themeManifest.extension_point, "theme");

  const trainerManifest = validateManifest({
    manifest_schema: EXTENSION_MANIFEST_SCHEMA,
    extension_point: "trainer",
    plugin_id: "yoao.trainer.example",
    version: "1.0.0",
    display_name: "Example Trainer",
    publisher: "YOAO Official",
    license: "MIT",
    protocol_version: TRAINER_PROTOCOL_VERSION,
    entrypoint: ["yoao-trainer-example"],
    capabilities: ["train", "evaluate", "preview", "export_weights"],
    resource: { memory_mb: 8192 },
    extension: { framework_id: "example" },
  });
  assert.equal(trainerManifest.extension_point, "trainer");

  assert.throws(
    () =>
      validateManifest({
        manifest_schema: EXTENSION_MANIFEST_SCHEMA,
        extension_point: "format_adapter",
        plugin_id: "bad.shell",
        version: "1.0.0",
        publisher: "Test",
        license: "MIT",
        protocol_version: FORMAT_ADAPTER_PROTOCOL_VERSION,
        entrypoint: ["sh", "-c", "id"],
        capabilities: ["import"],
        extension: {},
      }),
    /shell/,
  );

  assert.throws(
    () =>
      validateManifest({
        manifest_schema: EXTENSION_MANIFEST_SCHEMA,
        extension_point: "format_adapter",
        plugin_id: "bad.python",
        version: "1.0.0",
        publisher: "Test",
        license: "MIT",
        protocol_version: FORMAT_ADAPTER_PROTOCOL_VERSION,
        entrypoint: ["python3", "-c", "print(1)"],
        capabilities: ["import"],
        extension: {},
      }),
    /python -c/,
  );

  assert.throws(
    () =>
      validateManifest({
        manifest_schema: EXTENSION_MANIFEST_SCHEMA,
        extension_point: "theme",
        plugin_id: "spoof.tier",
        version: "1.0.0",
        publisher: "Test",
        license: "MIT",
        protocol_version: "yoao-theme/v1",
        capabilities: ["dark"],
        extension: { source_tier: "official" },
      }),
    /source_tier/,
  );

  assert.equal(INFERENCE_PROTOCOL_VERSION, "yoao-inference/v2");
  assert.equal(INFERENCE_WIRE_PROTOCOL_VERSION, "2.0");
  assert.ok(INFERENCE_EXECUTION_MODES.includes("direct"));
  assert.ok(INFERENCE_TASK_VALUES.includes("pose"));
  assert.ok(INFERENCE_TASK_VALUES.includes("doc_layout"));
  assert.ok(!INFERENCE_CAPABILITIES.includes("train"));

  const inferenceContainer = validateManifest({
    manifest_schema: EXTENSION_MANIFEST_SCHEMA,
    extension_point: "inference",
    plugin_id: "yoao.inference.yolo",
    version: "1.0.0",
    publisher: "YOAO Official",
    license: "AGPL-3.0",
    protocol_version: INFERENCE_PROTOCOL_VERSION,
    entrypoint: ["yoao-yolo", "serve", "--port", "8000"],
    capabilities: ["inference", "segmentation", "managed_models", "managed_evaluation"],
    resource: { memory_mb: 2048 },
    extension: {
      execution_mode: "container",
      models: [
        {
          id: "seg",
          task: "segment",
          is_interactive: false,
          supported_prompts: ["none"],
          supported_inputs: ["full_image"],
          supported_geometric_outputs: ["polygon"],
        },
      ],
      pools: { seg: { cap: 2 } },
      compute: { device: "cuda", gpu_memory_mb: 2048 },
      asset_manifest_sha256: DIGEST_A,
      managed_model_compatibility: [
        { framework: "ultralytics", format: null, runtime_device: "cuda" },
      ],
    },
  });
  assert.equal(inferenceContainer.extension_point, "inference");
  const missingMode = structuredClone(inferenceContainer);
  delete missingMode.extension.execution_mode;
  assert.throws(() => validateManifest(missingMode), /execution_mode/);

  const inferenceDirect = validateManifest({
    manifest_schema: EXTENSION_MANIFEST_SCHEMA,
    extension_point: "inference",
    plugin_id: "custom.inference.ocr",
    version: "0.1.0",
    publisher: "Team",
    license: "MIT",
    protocol_version: INFERENCE_PROTOCOL_VERSION,
    capabilities: ["inference", "ocr", "pose"],
    extension: {
      execution_mode: "direct",
      models: [
        {
          id: "ocr",
          task: "ocr",
          is_interactive: false,
          supported_prompts: ["none"],
          supported_inputs: ["full_image"],
          supported_geometric_outputs: ["polygon"],
        },
      ],
      pools: { ocr: { cap: 1 } },
      compute: { device: "cuda", gpu_memory_mb: 0 },
    },
  });
  assert.equal(inferenceDirect.extension.execution_mode, "direct");

  assert.throws(
    () =>
      validateManifest({
        ...inferenceDirect,
        capabilities: ["inference", "train"],
      }),
    /unsupported capability/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...inferenceDirect,
        capabilities: ["inference", "managed_evaluation"],
      }),
    /managed_models/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...inferenceDirect,
        artifact: `ghcr.io/yoao/ocr@sha256:${DIGEST_B}`,
      }),
    /direct inference manifest must not carry an OCI artifact/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...inferenceContainer,
        extension: {
          ...inferenceContainer.extension,
          compute: { device: "cuda", gpu_memory_mb: 0 },
        },
      }),
    /gpu_memory_mb > 0/,
  );
  assert.throws(
    () => validateManifest({ ...inferenceDirect, source_tier: "official" }),
    /unexpected key: source_tier/,
  );
  assert.throws(
    () => validateManifest({ ...inferenceDirect, unexpected: 1 }),
    /unexpected key: unexpected/,
  );
  for (const badHomepage of [
    "http://example.com",
    "https://127.0.0.1/x",
    "https://169.254.169.254/latest",
    "https://[::ffff:127.0.0.1]/x",
    "https://2130706433/x",
    "https://example.com:99999/x",
    "https://example.com:/x",
    "javascript:alert(1)",
    12345,
  ]) {
    assert.throws(
      () => validateManifest({ ...inferenceDirect, homepage: badHomepage }),
      /homepage/,
    );
  }
  assert.throws(
    () => validateManifest({ ...inferenceDirect, display_name: "ok\nname" }),
    /display_name/,
  );
  assert.throws(
    () => validateManifest({ ...inferenceDirect, description: "a".repeat(281) }),
    /description/,
  );
  assert.throws(
    () => validateManifest({ ...inferenceDirect, version: "   " }),
    /version/,
  );
  assert.throws(
    () => validateManifest({ ...inferenceDirect, plugin_id: "a".repeat(129) }),
    /plugin_id/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...inferenceContainer,
        entrypoint: ["yoao-yolo", "   "],
      }),
    /entrypoint/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...inferenceContainer,
        extension: {
          ...inferenceContainer.extension,
          managed_model_compatibility: [{ framework: "ultralytics", runtime_device: "cuda" }],
        },
      }),
    /format is required/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...themeManifest,
        entrypoint: ["bash", "-c", "id"],
      }),
    /shell/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...themeManifest,
        extension: [],
      }),
    /extension must be a JSON object/,
  );

  assert.throws(
    () =>
      validateManifest({
        manifest_schema: EXTENSION_MANIFEST_SCHEMA,
        extension_point: "notification_channel",
        plugin_id: "legacy.notification.feishu",
        version: "1.0.0",
        publisher: "Legacy Publisher",
        license: "MIT",
        protocol_version: "yoao-notification-channel/v1",
        entrypoint: ["python", "-m", "plugin.server"],
        capabilities: ["deliver", "verify_address"],
        resource: { memory_mb: 128 },
        extension: { channel_id: "feishu_dm" },
      }),
    /unsupported extension_point: notification_channel/,
  );

  assert.throws(
    () =>
      validateManifest({
        ...trainerManifest,
        protocol_version: "yoao-notification-channel/v1",
      }),
    /requires protocol_version yoao-trainer\/v1/,
  );
});

test("validateManifest accepts format_adapter stdio-v1 manifests and rejects legacy v1/v2", () => {
  assert.equal(FORMAT_ADAPTER_PROTOCOL_VERSION, "yoao-format-adapter/stdio-v1");
  const longMime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
  const baseFormatAdapter = {
    manifest_schema: EXTENSION_MANIFEST_SCHEMA,
    extension_point: "format_adapter",
    plugin_id: "yoao.format.labelme-json",
    version: "2.0.0",
    display_name: "LabelMe JSON",
    publisher: "YOAO Official",
    license: "MIT",
    protocol_version: FORMAT_ADAPTER_PROTOCOL_VERSION,
    entrypoint: ["python", "-m", "labelme_json.adapter"],
    capabilities: ["import", "export"],
  };
  const validExt = {
    format_id: "labelme-json",
    adapter_version: "2.0.0",
    manifest_version: "1",
    group: "labelme",
    group_label: "LabelMe",
    group_description: "LabelMe JSON desktop annotation format.",
    media_types: ["image"],
    import: {
      accept: [".json", longMime],
      options: {
        type: "object",
        additionalProperties: false,
        properties: {
          ignore_unsupported_shapes: { type: "boolean", default: true },
        },
      },
    },
    export: {
      options: {
        type: "object",
        additionalProperties: false,
        properties: {
          include_images: { type: "boolean", default: false },
        },
      },
      includes_media: false,
    },
  };

  // Valid without resource and without artifact.
  const stdioManifest = validateManifest({
    ...baseFormatAdapter,
    extension: validExt,
  });
  assert.equal(stdioManifest.protocol_version, "yoao-format-adapter/stdio-v1");

  // Optional resource is accepted when valid, rejected when invalid.
  const withResource = validateManifest({
    ...baseFormatAdapter,
    resource: { memory_mb: 256 },
    extension: validExt,
  });
  assert.equal(withResource.resource.memory_mb, 256);
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        resource: { memory_mb: 8 },
        extension: validExt,
      }),
    /memory_mb/,
  );

  // Rejects legacy HTTP v1, v2, and unknown protocols.
  for (const legacyProtocol of [
    "yoao-format-adapter/v1",
    "yoao-format-adapter/v2",
    "yoao-format-adapter/v3",
  ]) {
    assert.throws(
      () =>
        validateManifest({
          ...baseFormatAdapter,
          protocol_version: legacyProtocol,
          extension: validExt,
        }),
      /yoao-format-adapter\/stdio-v1/,
    );
  }

  // Rejects OCI artifact on format_adapter.
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        artifact: `ghcr.io/yoao/labelme@sha256:${DIGEST_A}`,
        extension: validExt,
      }),
    /must not carry an OCI artifact/,
  );

  // Rejects forbidden legacy extension keys.
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        extension: { ...validExt, option_schema: {} },
      }),
    /unexpected key: option_schema/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        extension: { ...validExt, allowed_egress_hosts: [] },
      }),
    /unexpected key: allowed_egress_hosts/,
  );

  // Capability consistency.
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        capabilities: ["export"],
        extension: validExt,
      }),
    /requires 'import' capability/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        capabilities: ["import"],
        extension: validExt,
      }),
    /requires 'export' capability/,
  );

  // Built-in format_id and group collision checks.
  for (const group of ["yolo", "coco", "png-mask", "mot", "native-json"]) {
    assert.throws(
      () =>
        validateManifest({
          ...baseFormatAdapter,
          extension: { ...validExt, group },
        }),
      /collides with a built-in format group/,
    );
  }
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        extension: { ...validExt, format_id: "coco" },
      }),
    /collides with a built-in format/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        extension: { ...validExt, group: null, group_description: null },
      }),
    /require extension\.group/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        extension: {
          ...validExt,
          import: { accept: ["application/" + "a".repeat(117)], options: {} },
        },
      }),
    /1\.\.128 printable ASCII/,
  );
  assert.throws(
    () =>
      validateManifest({
        ...baseFormatAdapter,
        extension: {
          ...validExt,
          export: {
            options: {
              type: "object",
              additionalProperties: false,
              properties: { overwrite: { type: "boolean" } },
            },
          },
        },
      }),
    /'overwrite' is reserved/,
  );
});

test("validateThemeTokens enforces --sc-* semantic tokens and blocks CSS injection", () => {
  const ok = validateThemeTokens({
    light: { "--sc-bg": "#ffffff", "--sc-accent": "oklch(0.62 0.21 255)" },
    dark: { "--sc-bg": "#0b1120", "--sc-radius": "6px" },
  });
  assert.equal(ok.dark["--sc-bg"], "#0b1120");

  assert.throws(
    () => validateThemeTokens({ dark: { "--color-bg": "#000" } }),
    /must start with --sc-/,
  );
  assert.throws(
    () => validateThemeTokens({ dark: { "--sc-bg": "url(https://evil.example/x)" } }),
    /forbidden CSS construct/,
  );
});

test("auth helpers validate bearer tokens and *_FILE secrets", () => {
  const tmpFile = path.join(os.tmpdir(), `yoao-sdk-secret-${Date.now()}.txt`);
  fs.writeFileSync(tmpFile, "  tok-123  \n", "utf8");
  try {
    assert.equal(readSecret({ TOK_FILE: tmpFile }, "TOK", "TOK_FILE"), "tok-123");
    assert.equal(verifyBearerToken("Bearer tok-123", "tok-123"), true);
    assert.equal(verifyBearerToken("Bearer wrong", "tok-123"), false);
  } finally {
    fs.unlinkSync(tmpFile);
  }
});

test("yoao-trainer/v1 validators and canonicalJsonDigest enforce frozen contract invariants", () => {
  assert.equal(TRAINER_PROTOCOL_VERSION, "yoao-trainer/v1");
  assert.equal(SHA256_PATTERN, "^[0-9a-f]{64}$");

  const compat = validateServingCompatibility({
    framework: "example-trainer",
    format: null,
    training_runtime: { python: "3.12" },
    compatible_serving_runtimes: [{ device: "cpu" }],
  });
  assert.equal(compat.format, null);
  assert.throws(() => validateServingCompatibility({ framework: "demo" }), /format/);
  assert.throws(() => validateServingCompatibility({ framework: "demo", format: "" }), /format/);
  assert.throws(
    () => validateServingCompatibility({ framework: "demo", format: null, extra: 1 }),
    /unexpected field/,
  );

  const caps = validateTrainerCapabilities({
    protocol_version: TRAINER_PROTOCOL_VERSION,
    framework_id: "example-trainer",
    framework_version: "1.0.0",
    runtime_versions: { python: "3.12" },
    supported_tasks: ["detect"],
    supported_dataset_contracts: ["bbox-v1"],
    architectures: [
      {
        id: "demo-n",
        family: "demo",
        tasks: ["detect"],
        base_asset_filename: "demo-n.pt",
        base_asset_sha256: DIGEST_A,
      },
    ],
    policy_digests: { budget: DIGEST_B },
    serving_compatibility: [compat],
  });
  assert.equal(caps.framework_id, "example-trainer");
  assert.throws(
    () =>
      validateTrainerCapabilities({
        ...caps,
        architectures: [{ id: "demo-n", family: "demo", tasks: ["segment"] }],
      }),
    /unsupported task/,
  );

  assert.equal(
    validateConfigResult({
      protocol_version: TRAINER_PROTOCOL_VERSION,
      valid: true,
      schema_id: "example-1",
      schema_digest: DIGEST_A,
      effective_values: { epochs: 10 },
    }).valid,
    true,
  );
  assert.throws(
    () => validateConfigResult({ protocol_version: TRAINER_PROTOCOL_VERSION, valid: false }),
    /at least one validation issue/,
  );
  assert.throws(
    () =>
      validateConfigResult({
        protocol_version: TRAINER_PROTOCOL_VERSION,
        valid: true,
        schema_id: "example-1",
        schema_digest: DIGEST_A,
        issues: null,
      }),
    /issues must be an array/,
  );

  const spec = validateTrainSpec({
    protocol_version: TRAINER_PROTOCOL_VERSION,
    run_id: "run-1",
    attempt_id: "attempt-1",
    framework_id: "example-trainer",
    task: "detect",
    architecture_id: "demo-n",
    dataset_contract: "bbox-v1",
    dataset_dir: "/work/input/dataset",
    dataset_snapshot_digest: DIGEST_A,
    config_digest: DIGEST_B,
    classes_digest: DIGEST_C,
  });
  assert.equal(spec.run_id, "run-1");
  assert.throws(
    () =>
      validateTrainSpec({
        ...spec,
        resume_checkpoint_path: "/work/input/a.pt",
        init_weights_path: "/work/input/b.pt",
      }),
    /mutually exclusive/,
  );

  assert.equal(
    validateTrainEvent({ seq: 1, kind: "epoch", epoch: 1, total_epochs: 10, progress: 0.1 }).seq,
    1,
  );
  assert.throws(
    () => validateTrainEvent({ seq: 1, kind: "epoch", epoch: 11, total_epochs: 10 }),
    /epoch cannot exceed/,
  );
  assert.throws(
    () => validateTrainEvent({ seq: 1, kind: "phase", metrics: new Date() }),
    /metrics must be an object/,
  );
  assert.throws(
    () => validateTrainEvent({ seq: 1, kind: "phase" }),
    /kind='phase' requires phase/,
  );
  assert.throws(
    () => validateTrainEvent({ seq: 1, kind: "epoch" }),
    /kind='epoch' requires epoch/,
  );
  assert.throws(
    () => validateTrainEvent({ seq: 1, kind: "progress" }),
    /kind='progress' requires progress/,
  );
  assert.throws(
    () => validateTrainEvent({ seq: 1, kind: "checkpoint" }),
    /kind='checkpoint' requires epoch/,
  );
  assert.throws(
    () => validateTrainEvent({ seq: 1, kind: "warning" }),
    /kind='warning' requires non-empty detail/,
  );

  const receipt = validateTrainReceipt({
    protocol_version: TRAINER_PROTOCOL_VERSION,
    status: "succeeded",
    artifacts: [{ role: "weights", filename: "best.pt", sha256: DIGEST_A, size_bytes: 100 }],
    serving_compatibility: compat,
  });
  assert.equal(receipt.status, "succeeded");
  assert.throws(
    () => validateTrainReceipt({ protocol_version: TRAINER_PROTOCOL_VERSION, status: "failed" }),
    /requires failure_code/,
  );
  assert.throws(
    () =>
      validateTrainReceipt({
        protocol_version: TRAINER_PROTOCOL_VERSION,
        status: "cancelled",
        artifacts: null,
      }),
    /artifacts must be an array/,
  );
  assert.throws(
    () =>
      validateTrainReceipt({
        protocol_version: TRAINER_PROTOCOL_VERSION,
        status: "succeeded",
        artifacts: [{ role: "weights", filename: "../bad.pt", sha256: DIGEST_A, size_bytes: 1 }],
      }),
    /safe filename/,
  );

  const previewSpec = validatePreviewSpec({
    protocol_version: TRAINER_PROTOCOL_VERSION,
    preview_id: "preview-1",
    framework_id: "example-trainer",
    task: "detect",
    architecture_id: "demo-n",
    input_digest: DIGEST_E,
    config_digest: DIGEST_A,
    dataset_snapshot_digest: DIGEST_B,
    policy_digest: DIGEST_C,
    seed: 42,
    epoch: 1,
    count: 2,
    sources: [
      {
        task_id: "task-1",
        filename: "images/a.jpg",
        sha256: DIGEST_D,
        width: 640,
        height: 480,
        size_bytes: 1024,
        box_count: 2,
        label_path: "labels/a.txt",
        label_sha256: DIGEST_A,
      },
    ],
  });
  assert.equal(previewSpec.input_digest, DIGEST_E);
  assert.throws(
    () =>
      validatePreviewSpec({
        ...previewSpec,
        sources: Array.from(
          { length: PREVIEW_MAX_POOL_BYTES / PREVIEW_MAX_SOURCE_BYTES + 1 },
          (_, idx) => ({
            task_id: `t-${idx}`,
            filename: `images/${idx}.jpg`,
            sha256: DIGEST_D,
            width: 100,
            height: 100,
            size_bytes: PREVIEW_MAX_SOURCE_BYTES,
            box_count: 0,
          }),
        ),
      }),
    /pool bytes exceed/,
  );

  assert.equal(
    canonicalJsonDigest({ b: 1, a: { y: null, x: "测试" }, c: [0.25, true], z: -0 }),
    canonicalJsonDigest({ z: 0, c: [0.25, true], a: { x: "测试", y: null }, b: 1 }),
  );
  assert.throws(() => canonicalJsonDigest({ bad: Number.NaN }), /NaN/);
  assert.throws(() => canonicalJsonDigest(new Date()), /plain JSON object/);
  assert.throws(() => canonicalJsonDigest({ bad: new Map() }), /unsupported value type/);
  const sparse = [];
  sparse[1] = 1;
  assert.throws(() => canonicalJsonDigest({ arr: sparse }), /sparse array hole/);

  const report = validatePreviewReport({
    protocol_version: TRAINER_PROTOCOL_VERSION,
    status: "succeeded",
    input_digest: previewSpec.input_digest,
    policy_digest: DIGEST_C,
    cuda_initialized: false,
    outputs: [
      {
        filename: "preview-0.png",
        sha256: DIGEST_A,
        size_bytes: 2048,
        width: 640,
        height: 640,
        box_count: 2,
        metadata: { clipped: 0 },
      },
    ],
    runtime: { cpu_only: true },
    details: { mosaic_closed: false },
  });
  assert.equal(report.cuda_initialized, false);
  assert.throws(
    () => validatePreviewReport({ ...report, cuda_initialized: true }),
    /must not initialize CUDA/,
  );
  assert.throws(
    () => validatePreviewReport({ ...report, cuda_initialized: null }),
    /cuda_initialized must be a boolean/,
  );
  assert.throws(
    () =>
      validatePreviewReport({
        protocol_version: TRAINER_PROTOCOL_VERSION,
        status: "failed",
        input_digest: previewSpec.input_digest,
        policy_digest: DIGEST_C,
        failure_code: "err",
        outputs: null,
      }),
    /outputs must be an array/,
  );
});

function uvInferenceManifest() {
  return {
    manifest_schema: EXTENSION_MANIFEST_SCHEMA,
    extension_point: "inference",
    plugin_id: "yoao.rapidocr",
    version: "0.1.0",
    publisher: "YOAO Official",
    license: "Apache-2.0",
    protocol_version: INFERENCE_PROTOCOL_VERSION,
    entrypoint: ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0"],
    capabilities: ["inference", "ocr"],
    icon: "icon.png",
    extension: {
      execution_mode: "uv_venv",
      python_version: ">=3.10",
      lockfile: "uv.lock",
      lockfile_sha256: DIGEST_A,
      models: [
        {
          id: "ocr-e2e",
          task: "ocr",
          is_interactive: false,
          supported_prompts: ["none"],
          supported_inputs: ["full_image"],
          supported_geometric_outputs: ["polygon"],
        },
      ],
      pools: { ocr: { cap: 3 } },
      compute: { device: "cpu", gpu_memory_mb: 0 },
    },
  };
}

function analysisManifest(mixed = false) {
  const manifest = uvInferenceManifest();
  manifest.ui = {
    panels: [{
      id: "attribution",
      title: "Attribution",
      renderer: "webview",
      contexts: ["annotate:image", "review:image"],
      sandbox: {
        entry: "panel.worker.js",
        sha256: DIGEST_C,
        size_bytes: 1024,
        targets: ["web", "desktop"],
        bridge_version: "1.1",
        data_source: "backend_rpc",
        required_capabilities: ["image.analyze_read_only", "overlay.heatmap_2d"],
        allowed_actions: ["analyze_image"],
      },
      image_analysis: {
        protocol: "yoao-image-analysis/v1",
        method: "analyze_heatmap",
        output_types: ["heatmap_2d"],
        models: [{
          model_id: "ocr-e2e",
          display_name: "OCR",
          target_groups: [{
            key: "layer",
            label: "Layer",
            default: "encoder",
            options: [{ value: "encoder", label: "Encoder" }, { value: "decoder", label: "Decoder" }],
          }],
          supported_colormaps: ["inferno", "turbo"],
          default_opacity: 0.55,
        }],
      },
    }],
    rpc_methods: [{
      name: "analyze_heatmap",
      read_only: true,
      output_kind: "image_analysis_heatmap",
      analysis_protocol: "yoao-image-analysis/v1",
      timeout_ms: 30_000,
    }],
  };
  if (mixed) {
    const panel = manifest.ui.panels[0];
    panel.contexts.push("review:video");
    panel.sandbox.required_capabilities.push("rpc.read_only");
    panel.methods = ["inspect"];
    panel.initial_method = "inspect";
    manifest.ui.rpc_methods.push({ name: "inspect", read_only: true });
  }
  return manifest;
}

const analysisArtifact = {
  execution_mode: "uv_venv",
  source_tree_sha256: DIGEST_B,
  lockfile_sha256: DIGEST_A,
};

if (legacySdk) {
  test("declarative SDK rejects analysis-only and mixed panels instead of ignoring their permissions", () => {
    for (const mixed of [false, true]) {
      const manifest = analysisManifest(mixed);
      assert.throws(() => validateManifest(manifest), /analysis_protocol/);
      delete manifest.ui.rpc_methods[0].analysis_protocol;
      assert.throws(() => validateManifest(manifest), /output_kind/);
    }
  });
} else {
  test("analysis bridge advertises the protocol and both permissions", () => {
    const panel = analysisManifest().ui.panels[0];
    assert.equal(sdk.PLUGIN_UI_IMAGE_ANALYSIS_PROTOCOL, panel.image_analysis.protocol);
    assert.deepEqual(sdk.PLUGIN_UI_SANDBOX_IMAGE_ANALYSIS_CAPABILITIES, panel.sandbox.required_capabilities);
  });

  test("image analysis and mixed panels pass CLI validation and sign the exact authored manifest", (t) => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-analysis-"));
    t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
    const cli = fileURLToPath(new URL("./cli.mjs", import.meta.resolve("@yoao/plugin-sdk")));
    const manifestPath = path.join(dir, "manifest.json");
    const validate = (manifest) => {
      fs.writeFileSync(manifestPath, JSON.stringify(manifest));
      return spawnSync(process.execPath, [cli, "validate", manifestPath], { encoding: "utf8" });
    };
    const { privateKey } = generateKeyPairSync("ed25519");
    const options = { keyId: "author", privateKeyPem: privateKey, backendArtifact: analysisArtifact };
    for (const mixed of [false, true]) {
      const authored = analysisManifest(mixed);
      const result = validate(authored);
      assert.equal(result.status, 0, result.stderr);
      assert.equal(JSON.parse(result.stdout).plugin_id, authored.plugin_id);
      const manifest = validateManifest(JSON.parse(fs.readFileSync(manifestPath, "utf8")));
      const payload = buildPluginSignaturePayload(manifest, analysisArtifact);
      assert.equal(payload.manifest_sha256, canonicalJsonDigest(authored));
      assert.deepEqual(payload.panels[0].methods, mixed ? ["inspect"] : []);
      assert.deepEqual(payload.panels[0].sandbox.allowed_actions, ["analyze_image"]);
      const signature = signPluginManifest(manifest, options);
      assert.equal(signature.payload_sha256, canonicalJsonDigest(payload));
      assert.equal(verifyPluginSignature(authored, signature, options), true);
      authored.ui.panels[0].image_analysis.models[0].target_groups[0].default = "decoder";
      assert.equal(verifyPluginSignature(authored, signature, options), false);
    }

    const invalid = analysisManifest();
    invalid.ui.panels[0].contexts.push("review:video");
    const result = validate(invalid);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /video contexts/);
    assert.throws(() => buildPluginSignaturePayload(invalid, analysisArtifact), /video contexts/);
    assert.throws(() => signPluginManifest(invalid, options), /video contexts/);
    assert.throws(() => signPluginManifest(analysisManifest(), { ...options, backendArtifact: null }), /backend_artifact/);
    assert.throws(() => buildPluginSignaturePayload(analysisManifest(), {
      ...analysisArtifact, lockfile_sha256: "unbound",
    }), /lockfile_sha256/);
  });

  test("image analysis remains a distinct opt-in method, never an ordinary RPC or initial view", () => {
    const check = (change, error) => {
      const manifest = analysisManifest(true);
      change(manifest.ui.panels[0], ...manifest.ui.rpc_methods);
      assert.throws(() => validateManifest(manifest), error);
    };
    check((panel) => { panel.renderer = "declarative"; }, /backend_rpc webview/);
    check((panel) => { panel.sandbox.data_source = "task_summary"; }, /backend_rpc webview/);
    check((panel) => { panel.contexts = ["review:video"]; }, /image context/);
    check((panel) => { delete panel.image_analysis; }, /image_analysis/);
    check((panel) => { panel.sandbox.required_capabilities.splice(1, 1); }, /overlay.heatmap_2d/);
    check((panel) => { panel.sandbox.allowed_actions = []; }, /analyze_image/);
    check((panel) => { panel.image_analysis.method = "missing"; }, /image_analysis.method/);
    check((panel) => { panel.initial_method = "analyze_heatmap"; }, /image_analysis.method/);
    check((panel) => { panel.methods.push("analyze_heatmap"); }, /image_analysis.method/);
    check((_, method) => { method.output_kind = "ui_view"; }, /analysis_protocol/);
    check((_, method) => { method.read_only = false; }, /read_only=false/);
    check((_, method) => { method.analysis_protocol = "other/v1"; }, /analysis_protocol/);
    check((_, method) => { method.proposal_protocol = "yoao-ui-proposal/v1"; }, /proposal_protocol/);
    check((_, method) => { method.timeout_ms = 30_001; }, /timeout_ms/);
    check((_, _method, view) => { view.timeout_ms = 15_001; }, /timeout_ms/);

    const minimal = analysisManifest();
    const panel = minimal.ui.panels[0];
    panel.methods = [];
    panel.initial_method = null;
    panel.image_analysis = { method: "analyze_heatmap", models: [{ model_id: "ocr-e2e" }] };
    delete minimal.ui.rpc_methods[0].analysis_protocol;
    minimal.ui.rpc_methods[0].view_protocol = null;
    validateManifest(minimal);
    panel.view_protocol = "yoao-ui-view/v1";
    assert.throws(() => validateManifest(minimal), /view_protocol/);
  });

  test("image analysis declarations bound models, choices, target text and display defaults", () => {
    const check = (change, error) => {
      const { ui } = analysisManifest();
      const spec = ui.panels[0].image_analysis;
      const model = spec.models[0];
      change(spec, model, model.target_groups[0]);
      assert.throws(() => validatePluginUiManifest(ui), error);
    };
    check((spec) => { spec.protocol = "other/v1"; }, /protocol/);
    check((spec) => { spec.output_types = ["heatmap_3d"]; }, /output_types/);
    check((spec) => { spec.models = []; }, /models/);
    check((spec, model) => { spec.models.push(model); }, /duplicate model/);
    check((_, model) => { model.model_id = "https://host/model"; }, /model_id/);
    check((_, model) => { model.source = "raw"; }, /unexpected field/);
    check((_, model) => { model.default_colormap = "jet"; }, /default_colormap/);
    check((_, model) => { model.default_opacity = NaN; }, /default_opacity/);
    check((_, model) => { model.supported_colormaps = ["inferno", "inferno"]; }, /duplicate/);
    check((_, model, group) => { model.target_groups.push(group); }, /duplicate group/);
    check((_, _model, group) => { group.default = "other"; }, /default/);
    check((_, _model, group) => { group.options[0].value = "data:raw"; }, /URLs/);
    check((_, _model, group) => { group.options.push(group.options[0]); }, /duplicate option/);
    check((_, _model, group) => { group.options = Array(257).fill(group.options[0]); }, /256/);
  });
}

function ocrWeightPlan() {
  const asset = { path: "models/ocr.bin", size_bytes: 1, sha256: DIGEST_A };
  return {
    weights: [{ ...asset, id: "ocr", license: "Apache-2.0", auth_scope: "public",
      redistributable: true, source_url: "https://example.com/ocr.bin" }],
    selections: [{ model_id: "ocr-e2e", variants: {}, asset_free: false, assets: [asset] }],
  };
}

function withRuntimeTarget(manifest, overrides) {
  const target = {
    execution_mode: "uv_venv",
    arch: "amd64",
    device: "cpu",
    entrypoint: manifest.entrypoint,
    ...overrides,
  };
  return { ...manifest, extension: { ...manifest.extension, runtime_targets: [target] } };
}

test("top-level uv_venv weight plans require a matching digest", () => {
  const portable = uvInferenceManifest();
  const plan = ocrWeightPlan();
  portable.extension.weight_plan = plan;
  assert.throws(() => validateManifest(portable), /digest/);
  portable.extension.asset_manifest_sha256 = null;
  assert.throws(() => validateManifest(portable), /digest/);
  portable.extension.asset_manifest_sha256 = DIGEST_B;
  assert.throws(() => validateManifest(portable), /digest/);
  portable.extension.asset_manifest_sha256 = canonicalJsonDigest(plan);
  plan.weights[0].license_terms = null;
  const asset = plan.selections[0].assets[0];
  assert.equal(validateManifest(portable).extension.weight_plan.weights[0].path, asset.path);
  asset.sha256 = DIGEST_B;
  assert.throws(() => validateManifest(portable), /pinned weight/);
});

test("uv runtime targets can omit a local or inherited plan digest but cannot contradict it", () => {
  const plan = ocrWeightPlan();
  const digest = canonicalJsonDigest(plan);
  const inherited = uvInferenceManifest();
  inherited.extension.weight_plan = plan;
  inherited.extension.asset_manifest_sha256 = digest;
  for (const [manifest, target] of [[uvInferenceManifest(), { weight_plan: plan }], [inherited, {}]]) {
    validateManifest(withRuntimeTarget(manifest, target));
    validateManifest(withRuntimeTarget(manifest, { ...target, asset_manifest_sha256: null }));
    assert.throws(
      () => validateManifest(withRuntimeTarget(manifest, { ...target, asset_manifest_sha256: DIGEST_B })),
      /digest/,
    );
  }

  const models = [{ ...inherited.extension.models[0], id: "other" }];
  assert.throws(() => validateManifest(withRuntimeTarget(inherited, { models })), /model/);
  const local = ocrWeightPlan();
  local.selections[0].model_id = "other";
  validateManifest(withRuntimeTarget(inherited, { models, weight_plan: local }));

  inherited.extension.execution_mode = "container";
  inherited.resource = { memory_mb: 2048 };
  inherited.extension.asset_manifest_sha256 = DIGEST_B;
  assert.throws(() => validateManifest(withRuntimeTarget(inherited, {})), /digest/);
  validateManifest(withRuntimeTarget(inherited, { asset_manifest_sha256: digest }));
});

test("runtime targets validate managed model entries against their own device", () => {
  const manifest = uvInferenceManifest();
  const entry = { framework: "onnxruntime", format: "onnx", runtime_device: "cpu" };
  const check = (entries) => validateManifest(withRuntimeTarget(manifest, {
    capabilities: ["inference", "managed_models"],
    managed_model_compatibility: entries,
  }));
  check([entry]);
  assert.throws(() => check([{ ...entry, runtime_device: "cuda" }]), /runtime_device/);
  assert.throws(() => check(undefined), /managed_models/);
  assert.throws(() => check(entry), /array/);
  assert.throws(() => check([{ ...entry, unexpected: true }]), /unexpected key/);
  assert.throws(() => check([{ ...entry, framework: " ort" }]), /framework/);
  assert.throws(() => check([{ ...entry, format: " " }]), /format/);
  assert.throws(() => check([{ framework: "ort", runtime_device: "cpu" }]), /format is required/);
});

test("runtime targets inherit capabilities across devices but compatibility only on the same device", () => {
  const manifest = uvInferenceManifest();
  const entry = { framework: "torch", format: null, runtime_device: "cpu" };
  const check = (overrides) => validateManifest(withRuntimeTarget(manifest, overrides));
  assert.throws(() => check({ managed_model_compatibility: [entry] }), /managed_models/);
  manifest.capabilities.push("managed_models");
  manifest.extension.managed_model_compatibility = [entry];
  check({});
  check({ capabilities: null, managed_model_compatibility: null });
  assert.throws(() => check({ managed_model_compatibility: [] }), /managed_models/);
  assert.throws(() => check({ capabilities: ["inference"] }), /managed_models/);
  check({ capabilities: ["inference"], managed_model_compatibility: [] });

  const cuda = { device: "cuda", gpu_memory_mb: 1024 };
  assert.throws(() => check(cuda), /managed_models/);
  check({ ...cuda, capabilities: ["inference"] });
  check({ ...cuda, managed_model_compatibility: [{ ...entry, runtime_device: "cuda" }] });
});

test("UV sources use a validated per-target entrypoint before the deployer pins uv.lock", () => {
  const source = withRuntimeTarget(uvInferenceManifest());
  delete source.entrypoint;
  delete source.extension.lockfile;
  delete source.extension.lockfile_sha256;
  const target = source.extension.runtime_targets[0];
  assert.throws(() => validateManifest(withRuntimeTarget(source, { ...target, execution_mode: "container" })), /entrypoint/);
  if (legacySdk) {
    assert.throws(() => validateManifest(source), /requires entrypoint/);
    source.entrypoint = ["python", "-m", "uvicorn", "main:app"];
    assert.throws(() => validateManifest(source), /requires extension.lockfile_sha256/);
    source.extension.lockfile = "uv.lock";
    source.extension.lockfile_sha256 = DIGEST_A;
  }
  assert.equal(validateManifest(source).extension.runtime_targets[0].entrypoint[0], "python");
  assert.throws(() => validateManifest(withRuntimeTarget(source, { ...target, entrypoint: [] })), /entrypoint/);
});

test("uv_venv manifest, target catalog matrix, and trainerEntrypointDigest", () => {
  assert.ok(INFERENCE_EXECUTION_MODES.includes("uv_venv"));

  const uvManifest = validateManifest(uvInferenceManifest());
  assert.equal(uvManifest.extension.execution_mode, "uv_venv");

  assert.throws(
    () =>
      validateManifest({
        ...uvManifest,
        extension: { ...uvManifest.extension, lockfile_sha256: null },
      }),
    /lockfile_sha256/,
  );

  const catalog = validateCatalogArtifacts({
    schema_version: 1,
    python_version: ">=3.10",
    lockfile: "uv.lock",
    lockfile_sha256: DIGEST_A,
    entrypoint: ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0"],
    weights: [
      {
        id: "det.onnx",
        path: "models/det.onnx",
        size_bytes: 1024,
        sha256: DIGEST_B,
        license: "Apache-2.0",
        redistributable: true,
        auth_scope: "public",
      },
    ],
    target_artifacts: [
      {
        os: "linux",
        arch: "amd64",
        device: "cpu",
        execution_mode: "container",
        artifact: "ghcr.io/yoao-labs/plugin-rapidocr:cpu",
      },
      {
        os: "linux",
        arch: "amd64",
        device: "cpu",
        execution_mode: "uv_venv",
      },
    ],
  });
  assert.equal(catalog.target_artifacts.length, 2);

  for (const forbidden of [
    { plugin_id: "rapidocr" },
    { version: "0.1.0" },
    { protocol_version: INFERENCE_PROTOCOL_VERSION },
  ]) {
    assert.throws(
      () => validateCatalogArtifacts({ ...catalog, ...forbidden }),
      /unexpected key/,
    );
  }

  assert.throws(
    () =>
      validateManifest({
        plugin_id: "legacy.flat",
        version: "1.0.0",
        publisher: "Test",
        license: "MIT",
        capabilities: ["inference"],
        models: [],
        pools: { models: { cap: 1 } },
      }),
    /legacy flat inference manifest/,
  );

  assert.throws(
    () =>
      validateManifest({
        extension_point: "theme",
        plugin_id: "missing.schema",
        version: "1.0.0",
        publisher: "Test",
        license: "MIT",
        protocol_version: "yoao-theme/v1",
        capabilities: ["dark"],
      }),
    /manifest_schema must be/,
  );

  for (const restrictedLic of ["unverified", " proprietary ", " restricted "]) {
    assert.throws(
      () =>
        validateCatalogArtifacts({
          ...catalog,
          weights: [
            {
              id: "bad",
              path: "models/bad.pt",
              sha256: DIGEST_C,
              license: restrictedLic,
              redistributable: true,
            },
          ],
        }),
      /redistributable=false/,
    );
  }

  const ep = ["yoao-trainer-ultralytics"];
  assert.equal(trainerEntrypointDigest(ep), canonicalJsonDigest({ entrypoint: ep }));
  assert.throws(() => trainerEntrypointDigest([]), /non-empty array/);

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "yoao-js-cli-"));
  try {
    const cliPath = fileURLToPath(new URL("./cli.mjs", import.meta.resolve("@yoao/plugin-sdk")));
    const manifestPath = path.join(tmpDir, "manifest.json");
    const legacyPath = path.join(tmpDir, "yoao-plugin.json");
    fs.writeFileSync(manifestPath, JSON.stringify(uvManifest), "utf8");
    fs.writeFileSync(legacyPath, JSON.stringify(uvManifest), "utf8");

    const ok = spawnSync(process.execPath, [cliPath, "validate", manifestPath], {
      encoding: "utf8",
    });
    assert.equal(ok.status, 0);

    const rejected = spawnSync(process.execPath, [cliPath, "validate", legacyPath], {
      encoding: "utf8",
    });
    assert.equal(rejected.status, 1);
    assert.match(rejected.stderr, /yoao-plugin\.json/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("validateSafeIconPath and validateManifest enforce icon path contract across all 4 extension points", () => {
  const baseByPoint = {
    inference: {
      manifest_schema: EXTENSION_MANIFEST_SCHEMA,
      extension_point: "inference",
      plugin_id: "yoao.icon.inference",
      version: "1.0.0",
      publisher: "YOAO Official",
      license: "MIT",
      protocol_version: INFERENCE_PROTOCOL_VERSION,
      capabilities: ["inference", "ocr"],
      extension: {
        execution_mode: "direct",
        models: [
          {
            id: "ocr",
            task: "ocr",
            is_interactive: false,
            supported_prompts: ["none"],
            supported_inputs: ["full_image"],
            supported_geometric_outputs: ["polygon"],
          },
        ],
        pools: { ocr: { cap: 1 } },
        compute: { device: "cpu", gpu_memory_mb: 0 },
      },
    },
    trainer: {
      manifest_schema: EXTENSION_MANIFEST_SCHEMA,
      extension_point: "trainer",
      plugin_id: "yoao.icon.trainer",
      version: "1.0.0",
      publisher: "YOAO Official",
      license: "MIT",
      protocol_version: TRAINER_PROTOCOL_VERSION,
      entrypoint: ["yoao-trainer-icon"],
      capabilities: ["train"],
      resource: { memory_mb: 1024 },
      extension: { framework_id: "icon-trainer" },
    },
    format_adapter: {
      manifest_schema: EXTENSION_MANIFEST_SCHEMA,
      extension_point: "format_adapter",
      plugin_id: "yoao.icon.format",
      version: "1.0.0",
      publisher: "YOAO Official",
      license: "MIT",
      protocol_version: FORMAT_ADAPTER_PROTOCOL_VERSION,
      entrypoint: ["python", "-m", "icon_fmt.adapter"],
      capabilities: ["import"],
      extension: {
        format_id: "icon-fmt",
        adapter_version: "1.0.0",
        media_types: ["image"],
      },
    },
    theme: {
      manifest_schema: EXTENSION_MANIFEST_SCHEMA,
      extension_point: "theme",
      plugin_id: "yoao.icon.theme",
      version: "1.0.0",
      publisher: "YOAO Official",
      license: "MIT",
      protocol_version: "yoao-theme/v1",
      capabilities: ["dark"],
      extension: { tokens_file: "tokens.json" },
    },
  };

  const validIcons = [
    "icon.png",
    "assets/logo.webp",
    "icon.svg",
    "assets/icons/Brand.PNG",
    "assets/Logo.WebP",
    "assets/Mark.SVG",
    `${"a".repeat(124)}.png`,
  ];

  for (const [point, base] of Object.entries(baseByPoint)) {
    assert.equal(validateManifest(base).extension_point, point);
    assert.equal(validateManifest({ ...base, icon: null }).icon, null);
    for (const icon of validIcons) {
      assert.equal(validateSafeIconPath(icon), icon);
      const parsed = validateManifest({ ...base, icon });
      assert.equal(parsed.icon, icon);
    }
  }

  const invalidIcons = [
    "",
    "   ",
    " icon.png",
    "icon.png ",
    "/icon.png",
    "~/icon.png",
    "~icon.png",
    "icon.png/",
    "https://example.com/icon.png",
    "http://example.com/icon.png",
    "data:image/png;base64,AAA",
    "file:icon.png",
    "C:icon.png",
    "C:\\icon.png",
    "../icon.png",
    "./icon.png",
    "a/../icon.png",
    "a/./icon.png",
    "a//icon.png",
    "icon\\a.png",
    "icon.jpg",
    "icon.gif",
    "icon.html",
    "icon",
    "icon.",
    ".png",
    ".webp",
    ".svg",
    "dir/.png",
    "dir/.webp",
    "dir/.svg",
    "dir/ .png",
    "icon.png?v=1",
    "icon.png#x",
    "icon\x00.png",
    "icon\n.png",
    "icon\x1f.png",
    "icon\x7f.png",
    `${"a".repeat(125)}.png`,
  ];

  for (const bad of invalidIcons) {
    assert.throws(() => validateSafeIconPath(bad), /icon/, `expected rejection for ${JSON.stringify(bad)}`);
    for (const base of Object.values(baseByPoint)) {
      assert.throws(
        () => validateManifest({ ...base, icon: bad }),
        /icon/,
        `expected manifest rejection for ${base.extension_point} icon=${JSON.stringify(bad)}`,
      );
    }
  }

  assert.throws(() => validateSafeIconPath(123), /icon must be a string/);
  assert.throws(() => validateManifest({ ...baseByPoint.theme, icon: 123 }), /icon must be a string/);
});

test("proposal bundle builders and manifest proposal_methods enforce boundaries", () => {
  const ui = validatePluginUiManifest({
    panels: [
      {
        id: "inspect",
        title: "QC",
        contexts: ["annotate:image"],
        methods: ["inspect"],
        proposal_methods: ["propose_boxes", "patch_attrs"],
        initial_method: "inspect",
      },
    ],
    rpc_methods: [
      { name: "inspect", read_only: true, output_kind: "ui_view" },
      { name: "propose_boxes", read_only: false, output_kind: "proposal_bundle" },
      { name: "patch_attrs", read_only: false, output_kind: "proposal_bundle" },
    ],
  });
  assert.deepEqual(ui.panels[0].proposal_methods, ["propose_boxes", "patch_attrs"]);

  assert.throws(
    () =>
      validatePluginUiManifest({
        panels: [
          {
            id: "inspect",
            title: "QC",
            contexts: ["annotate:image"],
            methods: ["inspect"],
            proposal_methods: ["inspect"],
            initial_method: "inspect",
          },
        ],
        rpc_methods: [{ name: "inspect", read_only: true, output_kind: "ui_view" }],
      }),
    /must not overlap/,
  );

  const candBundle = proposeCandidatesBundle({
    candidates: [
      bboxCandidate({ id: "c1", label: "car", x: 0.1, y: 0.2, w: 0.3, h: 0.4, score: 0.9 }),
      polygonCandidate({
        id: "c2",
        label: "person",
        points: [
          [0.1, 0.1],
          [0.3, 0.1],
          [0.2, 0.4],
        ],
      }),
    ],
    request_id: "req-1",
    source_revision: "rev-1",
    title: "Rule candidates",
  });
  assert.equal(candBundle.protocol, "yoao-ui-proposal/v1");
  assert.equal(candBundle.kind, "propose_candidates");
  assert.equal(candBundle.candidates.length, 2);

  const patchBundle = patchSelectedAttributesBundle({
    annotation_id: "ann-1",
    expected_version: 2,
    attributes: { occluded: "none" },
    request_id: "req-2",
    source_revision: "rev-2",
    reason: "Fill missing required attribute",
  });
  assert.equal(patchBundle.kind, "patch_selected_attributes");
  assert.equal(patchBundle.patch.expected_version, 2);

  assert.throws(
    () =>
      patchSelectedAttributesBundle({
        annotation_id: "ann-1",
        expected_version: 2,
        attributes: { geometry: { type: "bbox" } },
        request_id: "req-3",
        source_revision: "rev-3",
      }),
    /forbidden system or geometry field/,
  );
});

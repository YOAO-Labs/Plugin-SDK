import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash, generateKeyPairSync } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";
import {
  PLUGIN_UI_SANDBOX_UI_PROTOCOL,
  createSandboxPanel,
  isBridgeVersionCompatible,
  validateSandboxUiTree,
} from "@yoao/plugin-sdk/sandbox";
import { signPluginManifest, validateManifest, verifyPluginSignature } from "@yoao/plugin-sdk";

const SAMPLE_SHA256 = createHash("sha256").update("self.onmessage = () => {};").digest("hex");

function makeWorkbenchManifest() {
  return {
    manifest_schema: "yoao-extension-manifest/v1",
    extension_point: "workbench",
    plugin_id: "demo.text-lens",
    version: "0.1.0",
    display_name: "Text Lens",
    publisher: "demo-author",
    license: "MIT",
    protocol_version: "yoao-workbench/v1",
    capabilities: ["workbench_panel"],
    ui: {
      panels: [
        {
          id: "text-lens",
          title: "Text Lens",
          slot: "workbench.inspector",
          renderer: "webview",
          contexts: ["annotate:image", "review:image"],
          sandbox: {
            entry: "panel.worker.js",
            media_type: "application/javascript",
            sha256: SAMPLE_SHA256,
            size_bytes: 26,
            targets: ["web", "desktop"],
            bridge_version: "1.0",
            required_capabilities: ["summary.read", "action.focus_annotation"],
            data_source: "task_summary",
            summary_fields: {
              fields: ["label"],
              attributes: ["text", "ocr_text"],
            },
            allowed_actions: ["focus_annotation"],
          },
        },
      ],
      rpc_methods: [],
    },
  };
}

test("workbench manifest validates pure-frontend webview and rejects rpc methods or proposals", () => {
  const valid = makeWorkbenchManifest();
  assert.equal(validateManifest(valid).extension_point, "workbench");

  const withRpc = makeWorkbenchManifest();
  withRpc.ui.panels[0].methods = ["inspect"];
  withRpc.ui.panels[0].initial_method = "inspect";
  assert.throws(() => validateManifest(withRpc), /must not declare methods/);

  const withRemoteEntry = makeWorkbenchManifest();
  withRemoteEntry.ui.panels[0].sandbox.entry = "https://evil.example/panel.worker.js";
  assert.throws(() => validateManifest(withRemoteEntry), /relative POSIX path/);

  const withUnknownCap = makeWorkbenchManifest();
  withUnknownCap.ui.panels[0].sandbox.required_capabilities.push("overlay.heatmap");
  assert.throws(() => validateManifest(withUnknownCap), /unsupported or duplicate capability/);
});

test("bridge version negotiation enforces exact major and host minor >= required minor", () => {
  assert.equal(isBridgeVersionCompatible("1.0", "1.0"), true);
  assert.equal(isBridgeVersionCompatible("1.0", "1.2"), true);
  assert.equal(isBridgeVersionCompatible("1.2", "1.0"), false);
  assert.equal(isBridgeVersionCompatible("2.0", "1.9"), false);
});

test("Ed25519 detached signing binds manifest, script digest, and detects tampering", () => {
  const { privateKey } = generateKeyPairSync("ed25519");
  const manifest = makeWorkbenchManifest();
  const sig = signPluginManifest(manifest, {
    privateKeyPem: privateKey,
    keyId: "author-2026",
  });
  assert.equal(verifyPluginSignature(manifest, sig), true);

  const tampered = makeWorkbenchManifest();
  tampered.ui.panels[0].sandbox.summary_fields.attributes.push("secret_attr");
  assert.equal(verifyPluginSignature(tampered, sig), false);
});

test("createSandboxPanel validates interactive tree and emits host_actions with opaque refs", () => {
  const listeners = [];
  const posted = [];
  const scope = {
    addEventListener(type, fn) {
      if (type === "message") listeners.push(fn);
    },
    removeEventListener(type, fn) {
      const idx = listeners.indexOf(fn);
      if (idx >= 0) listeners.splice(idx, 1);
    },
    postMessage(msg) {
      posted.push(msg);
    },
  };
  const panel = createSandboxPanel(
    {
      onInit: () => ({ query: "" }),
      onContext: (ctx, st) => ({
        state: { ...st, items: ctx.summary.items },
        tree: {
          protocol: PLUGIN_UI_SANDBOX_UI_PROTOCOL,
          root: { type: "text", text: `Items: ${ctx.summary.items.length}` },
          host_actions: [{ id: "go", label: "Locate", action_ref: "act_1", style: "primary" }],
        },
      }),
      onEvent: (evt, st) => ({
        state: { ...st, query: evt.value ?? "" },
        tree: {
          protocol: PLUGIN_UI_SANDBOX_UI_PROTOCOL,
          root: { type: "text", text: `Filtered: ${evt.value ?? ""}` },
          host_actions: [],
        },
      }),
    },
    scope,
  );
  listeners[0]({ data: { type: "host:init", payload: {} } });
  listeners[0]({ data: { type: "host:context", payload: { summary: { items: [{ action_ref: "act_1" }] } } } });
  listeners[0]({ data: { type: "host:ui_event", payload: { event_id: "q", value: "car" } } });
  assert.equal(posted[0].type, "worker:ready");
  assert.equal(posted[1].type, "worker:render");
  assert.equal(posted[1].payload.host_actions[0].action_ref, "act_1");
  assert.equal(posted[2].payload.root.text, "Filtered: car");
  panel.dispose();

  assert.throws(
    () =>
      validateSandboxUiTree({
        protocol: PLUGIN_UI_SANDBOX_UI_PROTOCOL,
        root: { type: "html", content: "<script>alert(1)</script>" },
      }),
    /unsupported sandbox node type/,
  );
});

test("signed example ZIP runs as a classic worker, updates locally and returns only current action refs", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "sandbox-zip-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const archive = join(dir, "panel.zip");
  const { privateKey, publicKey } = generateKeyPairSync("ed25519");
  const keyPath = join(dir, "author.pem");
  writeFileSync(keyPath, privateKey.export({ type: "pkcs8", format: "pem" }), { mode: 0o600 });
  const build = fileURLToPath(new URL("../examples/build-sandbox.mjs", import.meta.url));
  execFileSync(process.execPath, [build, archive, keyPath]);
  const files = execFileSync("unzip", ["-Z1", archive], { encoding: "utf8" }).trim().split("\n");
  assert.deepEqual(files.sort(), ["manifest.json", "manifest.sig.json", "panel.worker.js"]);
  const read = (entry) => execFileSync("unzip", ["-p", archive, entry]);
  const manifest = JSON.parse(read("manifest.json"));
  const signature = JSON.parse(read("manifest.sig.json"));
  const worker = read("panel.worker.js");
  const { sandbox } = manifest.ui.panels[0];
  assert.equal(sandbox.sha256, createHash("sha256").update(worker).digest("hex"));
  assert.equal(sandbox.size_bytes, worker.length);
  assert.equal(signature.public_key_b64u, publicKey.export({ format: "jwk" }).x);
  assert.equal(verifyPluginSignature(manifest, signature), true);
  let receive;
  const replies = [];
  runInNewContext(worker.toString(), {
    TextEncoder,
    addEventListener(type, listener) {
      if (type === "message") receive = listener;
    },
    postMessage(message) { replies.push(structuredClone(message)); },
  });
  const send = (type, requestId, payload) => {
    receive({ data: { type, requestId, payload } });
    const reply = replies.shift();
    assert.equal(reply.requestId, requestId);
    return reply;
  };
  assert.equal(send("host:init").payload.request_ids, true);
  const items = [
    { label: "Car", action_ref: "one" },
    { label: "行人", action_ref: "two" },
  ];
  const first = send("host:context", 1, { data_source: "task_summary", summary: { items } });
  assert.equal(first.payload.host_actions[0].action_ref, "one");
  const list = first.payload.root.children.find((node) => node.type === "list");
  const selected = send("host:ui_event", 2, { event_id: list.items[1].event_id });
  assert.equal(selected.payload.host_actions[0].action_ref, "two");
  const filtered = send("host:ui_event", 3, { event_id: "filter", value: "car" });
  assert.equal(filtered.payload.host_actions[0].action_ref, "one");
  const empty = send("host:ui_event", 4, { event_id: "filter", value: "missing" });
  assert.deepEqual(empty.payload.host_actions, []);
  const reset = send("host:ui_event", 5, { event_id: "reset" });
  assert.equal(reset.payload.root.children.find((node) => node.type === "list").items.length, 2);
  assert.equal(send("host:ping", 6).type, "worker:pong");
});

import { execFileSync } from "node:child_process";
import { createHash, generateKeyPairSync } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { signPluginManifest, validateManifest } from "@yoao/plugin-sdk";

const [output = "summary-lens.zip", privateKeyPath] = process.argv.slice(2);
const worker = execFileSync(process.env.ESBUILD_BINARY_PATH || "esbuild", [
  fileURLToPath(new URL("./minimal-sandbox-panel.worker.mjs", import.meta.url)),
  "--bundle", "--platform=browser", "--format=iife", "--target=es2020",
]);
const manifest = {
  manifest_schema: "yoao-extension-manifest/v1",
  extension_point: "workbench",
  plugin_id: "demo.summary-lens",
  version: "1.0.0",
  display_name: "Summary Lens",
  publisher: "demo-author",
  license: "MIT",
  protocol_version: "yoao-workbench/v1",
  capabilities: ["workbench_panel"],
  ui: {
    panels: [{
      id: "summary-lens",
      title: "Summary Lens",
      slot: "workbench.inspector",
      renderer: "webview",
      contexts: ["annotate:image", "review:image", "annotate:video", "review:video"],
      sandbox: {
        entry: "panel.worker.js",
        media_type: "application/javascript",
        sha256: createHash("sha256").update(worker).digest("hex"),
        size_bytes: worker.length,
        targets: ["web", "desktop"],
        bridge_version: "1.0",
        required_capabilities: ["summary.read", "action.focus_annotation"],
        data_source: "task_summary",
        summary_fields: { fields: ["label", "frame_index"] },
        allowed_actions: ["focus_annotation"],
      },
    }],
    rpc_methods: [],
  },
};
validateManifest(manifest);
const signature = signPluginManifest(manifest, {
  privateKeyPem: privateKeyPath ? readFileSync(privateKeyPath, "utf8") : generateKeyPairSync("ed25519").privateKey,
  keyId: privateKeyPath ? "demo-author" : "ephemeral-demo",
});
const dir = mkdtempSync(join(tmpdir(), "summary-lens-"));
try {
  writeFileSync(join(dir, "panel.worker.js"), worker);
  writeFileSync(join(dir, "manifest.json"), JSON.stringify(manifest));
  writeFileSync(join(dir, "manifest.sig.json"), JSON.stringify(signature));
  const zip = execFileSync("zip", ["-qX", "-", "manifest.json", "manifest.sig.json", "panel.worker.js"], { cwd: dir });
  writeFileSync(output, zip);
  console.log(`Signed ${output} (${worker.length} worker bytes, key: ${signature.key_id})`);
} finally {
  rmSync(dir, { recursive: true, force: true });
}

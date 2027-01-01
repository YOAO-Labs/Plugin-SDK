import { createHash, createPrivateKey, createPublicKey, sign, verify } from "node:crypto";
import { validateBackendArtifact, validateManifest } from "./manifest.mjs";

export const PLUGIN_SIGNATURE_SCHEMA = "yoao-plugin-signature/v1";
export const PLUGIN_SIGNATURE_ALGORITHM = "ed25519";

function canonicalizeJson(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalizeJson).join(",")}]`;
  const keys = Object.keys(value).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalizeJson(value[k])}`).join(",")}}`;
}

function sha256(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

export function buildPluginSignaturePayload(manifest, backendArtifact = null) {
  validateManifest(manifest);
  if (backendArtifact !== null) validateBackendArtifact(backendArtifact);
  return signaturePayload(manifest, backendArtifact);
}

// Verify previously signed documents without applying newer authoring rules.
function signaturePayload(manifest, backendArtifact) {
  const point = manifest.extension_point;
  if (point === "workbench" && backendArtifact !== null) {
    throw new Error("pure-frontend workbench plugins must not bind a backend_artifact");
  }
  if (point === "inference" && backendArtifact === null) {
    throw new Error("inference plugins must bind backend_artifact");
  }
  const panels = [...(manifest.ui?.panels ?? [])]
    .sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .map((panel) => {
      const entry = {
        id: panel.id,
        slot: panel.slot ?? "workbench.inspector",
        renderer: panel.renderer ?? "declarative",
        contexts: [...(panel.contexts ?? [])].sort(),
        methods: [...(panel.methods ?? [])].sort(),
        proposal_methods: [...(panel.proposal_methods ?? [])].sort(),
      };
      const sandbox = panel.sandbox;
      if (sandbox) {
        entry.sandbox = {
          entry: sandbox.entry,
          media_type: sandbox.media_type ?? "application/javascript",
          sha256: sandbox.sha256,
          size_bytes: sandbox.size_bytes,
          targets: [...sandbox.targets].sort(),
          bridge_version: sandbox.bridge_version ?? null,
          required_capabilities: [...sandbox.required_capabilities].sort(),
          data_source: sandbox.data_source,
          summary_fields: sandbox.summary_fields
            ? {
                fields: [...(sandbox.summary_fields.fields ?? [])].sort(),
                attributes: [...(sandbox.summary_fields.attributes ?? [])].sort(),
              }
            : null,
          allowed_actions: [...(sandbox.allowed_actions ?? [])].sort(),
        };
      }
      return entry;
    });
  return {
    schema: PLUGIN_SIGNATURE_SCHEMA,
    extension_point: point,
    publisher: manifest.publisher,
    plugin_id: manifest.plugin_id,
    version: manifest.version,
    manifest_sha256: sha256(canonicalizeJson(manifest)),
    panels,
    backend_artifact: backendArtifact,
  };
}

export function signPluginManifest(manifest, { privateKeyPem, keyId, backendArtifact = null, signedAt = null }) {
  const payload = buildPluginSignaturePayload(manifest, backendArtifact);
  const bytes = Buffer.from(canonicalizeJson(payload));
  const privateKey = typeof privateKeyPem === "string" ? createPrivateKey(privateKeyPem) : privateKeyPem;
  if (privateKey.asymmetricKeyType !== "ed25519") throw new Error("Expected an Ed25519 private key");
  if (!/^[A-Za-z0-9._-]{1,64}$/.test(keyId) || typeof keyId !== "string") throw new Error("Invalid signing key id");
  const publicKey = createPublicKey(privateKey).export({ format: "jwk" });
  return {
    schema: PLUGIN_SIGNATURE_SCHEMA,
    algorithm: PLUGIN_SIGNATURE_ALGORITHM,
    key_id: keyId,
    public_key_b64u: publicKey.x,
    payload_sha256: sha256(bytes),
    signature_b64u: sign(null, bytes, privateKey).toString("base64url"),
    ...(signedAt ? { signed_at: signedAt } : {}),
  };
}

export function verifyPluginSignature(manifest, signatureDoc, { backendArtifact = null } = {}) {
  const payload = signaturePayload(manifest, backendArtifact);
  const bytes = Buffer.from(canonicalizeJson(payload));
  if (signatureDoc?.schema !== PLUGIN_SIGNATURE_SCHEMA ||
      signatureDoc.algorithm !== PLUGIN_SIGNATURE_ALGORITHM ||
      signatureDoc.payload_sha256 !== sha256(bytes) ||
      !/^[A-Za-z0-9_-]{43}$/.test(signatureDoc.public_key_b64u) ||
      !/^[A-Za-z0-9_-]{86}$/.test(signatureDoc.signature_b64u)) return false;
  const publicKey = createPublicKey({
    key: { kty: "OKP", crv: "Ed25519", x: signatureDoc.public_key_b64u },
    format: "jwk",
  });
  return verify(null, bytes, publicKey, Buffer.from(signatureDoc.signature_b64u, "base64url"));
}

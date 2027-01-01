import {
  PLUGIN_UI_SANDBOX_BRIDGE_VERSION,
  PLUGIN_UI_SANDBOX_UI_PROTOCOL,
  createSandboxPanel,
  type SandboxUiTreeV1,
} from "@yoao/plugin-sdk/sandbox";

const bridge: "1.1" = PLUGIN_UI_SANDBOX_BRIDGE_VERSION;
const protocol = PLUGIN_UI_SANDBOX_UI_PROTOCOL;

createSandboxPanel({
  onContext(ctx, _state, init): SandboxUiTreeV1 | null {
    if (init.bridge_version !== bridge || !ctx.image_analysis) return null;
    const { active_result, models, status } = ctx.image_analysis;
    const title = ctx.data_source === "backend_rpc" ? ctx.view.title : models[0].model_id;
    return {
      protocol,
      root: active_result
        ? { type: "button", label: "Clear", event_id: "clear" }
        : { type: "text", text: `${title}: ${status}` },
      host_actions: [{
        id: "run",
        kind: "analyze_image",
        label: "Analyze",
        model_id: models[0].model_id,
        target: { target_class: "cat" },
        disabled: status === "running",
      }],
      ...(active_result && {
        heatmap_display: { result_ref: active_result.result_ref, visible: true, colormap: "turbo", opacity: 0.3 },
      }),
    };
  },
  onEvent(event): SandboxUiTreeV1 | null {
    if (event.event_id !== "clear") return null;
    return { protocol, root: { type: "text", text: "Cleared" }, heatmap_display: null };
  },
});

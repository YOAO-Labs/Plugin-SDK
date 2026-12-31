import { createSandboxPanel, PLUGIN_UI_SANDBOX_UI_PROTOCOL } from "@yoao/plugin-sdk/sandbox";

/**
 * Minimal runnable pure-frontend sandbox panel worker example.
 * Filters authorized summary items locally (zero RPCs) and exposes
 * an opaque action_ref for host-controlled navigation outside the sandbox.
 */
createSandboxPanel({
  onInit() {
    return { filter: "", selectedRef: null, items: [] };
  },
  onContext(ctx, state) {
    const items = ctx.summary.items;
    const nextState = {
      filter: state?.filter ?? "",
      selectedRef: items[0]?.action_ref ?? null,
      items,
    };
    return { state: nextState, tree: buildTree(nextState) };
  },
  onEvent(evt, state) {
    const next = { ...(state ?? { filter: "", selectedRef: null, items: [] }) };
    if (evt.event_id === "filter" && typeof evt.value === "string") {
      next.filter = evt.value;
    } else if (typeof evt.event_id === "string" && evt.event_id.startsWith("select:")) {
      next.selectedRef = evt.event_id.slice("select:".length);
    } else if (evt.event_id === "reset") {
      next.filter = "";
      next.selectedRef = next.items[0]?.action_ref ?? null;
    }
    return { state: next, tree: buildTree(next) };
  },
});

function buildTree(state) {
  const q = state.filter.trim().toLowerCase();
  const visible = state.items.filter((item) => {
    if (!q) return true;
    return String(item.label ?? "").toLowerCase().includes(q);
  });
  const selected = visible.find((item) => item.action_ref === state.selectedRef) ?? visible[0] ?? null;
  return {
    protocol: PLUGIN_UI_SANDBOX_UI_PROTOCOL,
    root: {
      type: "stack",
      direction: "vertical",
      gap: "sm",
      children: [
        {
          type: "input",
          label: "筛选类别",
          input_type: "search",
          value: state.filter,
          placeholder: "输入类别名",
          event_id: "filter",
        },
        {
          type: "button",
          label: "重置筛选",
          event_id: "reset",
        },
        {
          type: "list",
          items: visible.map((item, idx) => ({
            id: item.action_ref ?? `row-${idx}`,
            title: item.label?.replace(/\s+/g, " ").trim().slice(0, 128).trimEnd() || "未命名",
            subtitle: item.frame_index != null ? `帧 ${item.frame_index}` : undefined,
            selected: selected === item,
            event_id: item.action_ref ? `select:${item.action_ref}` : undefined,
          })),
          empty_text: "没有匹配的授权摘要项",
        },
      ],
    },
    host_actions: selected?.action_ref
      ? [
          {
            id: "locate-selected",
            label: "定位到选中项",
            action_ref: selected.action_ref,
            style: "primary",
          },
        ]
      : [],
  };
}

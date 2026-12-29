"""Cross-language parity tests between Python Plugin-SDK, JS Plugin-SDK, and platform contract."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest
from yoao.contracts.plugin.ui import (
    PluginUiManifestV1,
    validate_ui_view_against_panel,
)
from yoao_plugin_sdk.manifest import validate_manifest_dict
from yoao_plugin_sdk.ui_view import (
    UiViewValidationError,
    action_bar,
    alert,
    focus_annotation,
    form,
    invoke_rpc,
    kv_item,
    kv_list,
    markdown,
    metric_item,
    metric_row,
    section,
    seek_frame,
    table,
    table_column,
    table_row,
    ui_view,
    validate_ui_view,
)

JS_PKG_DIR = Path(__file__).resolve().parents[3] / "js"


def _canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def test_python_and_js_sdks_emit_byte_identical_qc_view_json() -> None:
    py_view = ui_view(
        [
            metric_row(
                [
                    metric_item("已检查", 2),
                    metric_item("缺项", 1, tone="danger"),
                    metric_item("完整率", 50, unit="%", tone="caution"),
                ]
            ),
            kv_list([kv_item("上下文", "annotate:video", mono=True)], title="会话"),
            action_bar(
                [
                    invoke_rpc(
                        "重查",
                        "inspect_required_attributes",
                        input={"only_missing": True},
                        style="primary",
                    ),
                    seek_frame("跳至第 5 帧", 5),
                ]
            ),
            section(
                "缺项明细",
                [
                    alert("发现 1 条缺项", tone="caution", message="请核对属性"),
                    markdown("**规则**：所有 `person` 必须填写 `occluded`。"),
                    table(
                        [
                            table_column("label", "类别"),
                            table_column("missing", "缺失属性"),
                        ],
                        [
                            table_row(
                                "ann-1",
                                {"label": "person", "missing": "occluded"},
                                action=focus_annotation("定位", "ann-1", frame_index=5),
                                tone="danger",
                            )
                        ],
                        empty_text="无缺项",
                    ),
                ],
                description="仅只读检查",
            ),
            form(
                "filter_issues",
                {
                    "type": "object",
                    "properties": {"only_missing": {"type": "boolean", "default": True}},
                    "additionalProperties": False,
                },
                submit_label="筛选",
                title="筛选条件",
                initial_values={"only_missing": True},
            ),
        ],
        title="必填属性质检",
        summary="共 2 条标注",
        allowed_methods=("inspect_required_attributes", "filter_issues"),
    )

    js_script = """
import * as sdk from "./src/index.mjs";
const view = sdk.uiView(
  [
    sdk.metricRow([
      sdk.metricItem("已检查", 2),
      sdk.metricItem("缺项", 1, { tone: "danger" }),
      sdk.metricItem("完整率", 50, { unit: "%", tone: "caution" }),
    ]),
    sdk.kvList([sdk.kvItem("上下文", "annotate:video", { mono: true })], { title: "会话" }),
    sdk.actionBar([
      sdk.invokeRpc("重查", "inspect_required_attributes", { input: { only_missing: true }, style: "primary" }),
      sdk.seekFrame("跳至第 5 帧", 5),
    ]),
    sdk.section(
      "缺项明细",
      [
        sdk.alert("发现 1 条缺项", { tone: "caution", message: "请核对属性" }),
        sdk.markdown("**规则**：所有 `person` 必须填写 `occluded`。"),
        sdk.table(
          [sdk.tableColumn("label", "类别"), sdk.tableColumn("missing", "缺失属性")],
          [
            sdk.tableRow(
              "ann-1",
              { label: "person", missing: "occluded" },
              { action: sdk.focusAnnotation("定位", "ann-1", { frameIndex: 5 }), tone: "danger" },
            ),
          ],
          { emptyText: "无缺项" },
        ),
      ],
      { description: "仅只读检查" },
    ),
    sdk.form(
      "filter_issues",
      {
        type: "object",
        properties: { only_missing: { type: "boolean", default: true } },
        additionalProperties: false,
      },
      { submitLabel: "筛选", title: "筛选条件", initialValues: { only_missing: true } },
    ),
  ],
  {
    title: "必填属性质检",
    summary: "共 2 条标注",
    allowedMethods: ["inspect_required_attributes", "filter_issues"],
  },
);
process.stdout.write(JSON.stringify(view));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_script],
        cwd=str(JS_PKG_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    js_view = json.loads(proc.stdout)
    assert _canonical(py_view) == _canonical(js_view)

    # Validate the cross-language JSON against the real platform contract
    validated = validate_ui_view_against_panel(
        js_view,
        allowed_methods=("inspect_required_attributes", "filter_issues"),
    )
    assert validated.protocol == "yoao-ui-view/v1"


def test_python_and_js_sdks_reject_negative_cases_with_field_paths() -> None:
    deep = {"type": "alert", "title": "leaf"}
    for i in range(4):
        deep = {"type": "section", "title": f"L{i}", "children": [deep]}

    negative_cases = [
        ("unknown_node", {"protocol": "yoao-ui-view/v1", "nodes": [{"type": "script_box", "code": "x"}]}),
        ("excessive_depth", {"protocol": "yoao-ui-view/v1", "nodes": [deep]}),
        (
            "undeclared_method",
            {
                "protocol": "yoao-ui-view/v1",
                "nodes": [
                    {
                        "type": "action_bar",
                        "actions": [{"kind": "invoke_rpc", "label": "Run", "method": "secret_rpc"}],
                    }
                ],
            },
        ),
        (
            "proposal_action",
            {
                "protocol": "yoao-ui-view/v1",
                "nodes": [
                    {
                        "type": "action_bar",
                        "actions": [{"kind": "propose_candidates", "label": "Write"}],
                    }
                ],
            },
        ),
    ]
    for name, payload in negative_cases:
        with pytest.raises(UiViewValidationError) as exc_info:
            validate_ui_view(payload, allowed_methods=("inspect_required_attributes",))
        assert exc_info.value.path, f"Python error missing path for {name}"

    js_check = """
import * as sdk from "./src/index.mjs";
const cases = JSON.parse(process.argv[1]);
for (const [name, payload] of cases) {
  let caught = null;
  try {
    sdk.validateUiView(payload, { allowedMethods: ["inspect_required_attributes"] });
  } catch (err) {
    caught = err;
  }
  if (!(caught instanceof sdk.UiViewValidationError) || !caught.path) {
    throw new Error(`JS did not reject ${name} with field path: ${caught}`);
  }
}
process.stdout.write("OK");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_check, json.dumps(negative_cases)],
        cwd=str(JS_PKG_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == "OK"


def test_manifest_ui_only_allowed_on_non_direct_inference() -> None:
    ui_block = {
        "panels": [
            {
                "id": "inspect",
                "title": "质检",
                "slot": "workbench.inspector",
                "renderer": "declarative",
                "view_protocol": "yoao-ui-view/v1",
                "contexts": ["annotate:image"],
                "methods": ["inspect_attrs"],
                "initial_method": "inspect_attrs",
            }
        ],
        "rpc_methods": [
            {
                "name": "inspect_attrs",
                "read_only": True,
                "output_kind": "ui_view",
                "view_protocol": "yoao-ui-view/v1",
                "timeout_ms": 5000,
                "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
            }
        ],
    }
    PluginUiManifestV1.model_validate(ui_block)

    theme_with_ui = {
        "manifest_schema": "yoao-extension-manifest/v1",
        "extension_point": "theme",
        "plugin_id": "acme.theme",
        "version": "1.0.0",
        "publisher": "Acme",
        "license": "MIT",
        "protocol_version": "yoao-theme/v1",
        "capabilities": ["light"],
        "ui": ui_block,
    }
    with pytest.raises(ValueError, match="inference"):
        validate_manifest_dict(theme_with_ui)

    js_manifest_check = """
import { validateManifest } from "./src/index.mjs";
const bad = JSON.parse(process.argv[1]);
let rejected = false;
try { validateManifest(bad); } catch (e) { rejected = /inference/.test(String(e)); }
if (!rejected) throw new Error("JS failed to reject theme manifest with ui");
process.stdout.write("OK");
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", js_manifest_check, json.dumps(theme_with_ui)],
        cwd=str(JS_PKG_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == "OK"

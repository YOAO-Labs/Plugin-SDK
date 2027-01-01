"""Declarative read-only UI manifest and yoao-ui-view/v1 builders and validators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

PLUGIN_UI_VIEW_PROTOCOL = "yoao-ui-view/v1"
PLUGIN_UI_PROPOSAL_PROTOCOL = "yoao-ui-proposal/v1"
PLUGIN_UI_SLOTS: tuple[str, ...] = ("workbench.inspector",)
PLUGIN_UI_RENDERERS: tuple[str, ...] = ("declarative", "webview")
PLUGIN_UI_CONTEXTS: tuple[str, ...] = (
    "annotate:image",
    "annotate:video",
    "review:image",
    "review:video",
)
PLUGIN_UI_RPC_OUTPUT_KINDS: tuple[str, ...] = ("ui_view", "proposal_bundle", "image_analysis_heatmap")
PLUGIN_UI_NODE_TYPES: tuple[str, ...] = (
    "section",
    "kv_list",
    "table",
    "metric_row",
    "form",
    "action_bar",
    "alert",
    "markdown",
)
PLUGIN_UI_ACTION_KINDS: tuple[str, ...] = (
    "focus_annotation",
    "seek_frame",
    "invoke_rpc",
)
PLUGIN_UI_TONES: tuple[str, ...] = (
    "neutral",
    "info",
    "positive",
    "caution",
    "danger",
)

PLUGIN_UI_MAX_PANELS = 4
PLUGIN_UI_MAX_PANEL_TITLE_LEN = 32
PLUGIN_UI_MAX_RPC_METHODS = 16
PLUGIN_UI_MAX_TIMEOUT_MS = 15_000
PLUGIN_UI_MAX_PAYLOAD_BYTES = 262_144
PLUGIN_UI_MAX_INPUT_SCHEMA_BYTES = 16_384
PLUGIN_UI_MAX_INPUT_SCHEMA_PROPERTIES = 32
PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH = 4
PLUGIN_UI_VIEW_MAX_DEPTH = 4
PLUGIN_UI_VIEW_MAX_NODES = 200

PLUGIN_UI_IDENTIFIER_PATTERN = r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$"
_IDENTIFIER_RE = re.compile(PLUGIN_UI_IDENTIFIER_PATTERN)

PluginUiSlot = Literal["workbench.inspector"]
PluginUiRenderer = Literal["declarative", "webview"]
PluginUiViewProtocol = Literal["yoao-ui-view/v1"]
PluginUiContext = Literal[
    "annotate:image",
    "annotate:video",
    "review:image",
    "review:video",
]
PluginUiRpcOutputKind = Literal["ui_view", "proposal_bundle", "image_analysis_heatmap"]
PluginUiProposalProtocol = Literal["yoao-ui-proposal/v1"]
PluginUiTone = Literal["neutral", "info", "positive", "caution", "danger"]
PluginUiAlertTone = Literal["info", "positive", "caution", "danger"]

_FORBIDDEN_SCHEMA_KEYS = frozenset(
    {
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
    }
)
_ALLOWED_SCHEMA_TYPES = frozenset(
    {"string", "integer", "number", "boolean", "array", "object"}
)
_ALLOWED_PROPERTY_SCHEMA_KEYS = frozenset(
    {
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
    }
)
_SCALAR_VALUE_TYPES = (str, int, float, bool)


class UiViewValidationError(ValueError):
    """Structured validation error preserving the offending field path."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.reason = message
        super().__init__(f"{path}: {message}" if path else message)


def _has_control_chars(value: str, *, allow_multiline: bool = False) -> bool:
    for ch in value:
        code = ord(ch)
        if allow_multiline and ch in ("\n", "\t"):
            continue
        if code < 0x20 or code == 0x7F:
            return True
    return False


def _validate_canonical_text(
    value: str,
    *,
    max_length: int,
    label: str,
    allow_multiline: bool = False,
) -> str:
    if (
        type(value) is not str
        or not value
        or value != value.strip()
        or len(value) > max_length
        or _has_control_chars(value, allow_multiline=allow_multiline)
    ):
        raise ValueError(
            f"{label} must be 1..{max_length} trimmed printable characters"
        )
    return value


def validate_plugin_ui_identifier(value: str, *, label: str = "identifier") -> str:
    if (
        type(value) is not str
        or not (1 <= len(value) <= 64)
        or _has_control_chars(value)
        or _IDENTIFIER_RE.fullmatch(value) is None
    ):
        raise ValueError(
            f"{label} must be a single-segment controlled identifier matching {PLUGIN_UI_IDENTIFIER_PATTERN}"
        )
    return value


def _validate_json_value_bounds(
    value: Any, *, depth: int, max_depth: int, label: str
) -> None:
    if depth > max_depth:
        raise ValueError(f"{label} exceeds maximum nesting depth of {max_depth}")
    if value is None or type(value) is bool or type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{label} contains non-finite number")
        return
    if type(value) is str:
        if _has_control_chars(value, allow_multiline=True):
            raise ValueError(f"{label} contains disallowed control characters")
        return
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_json_value_bounds(
                item, depth=depth + 1, max_depth=max_depth, label=f"{label}[{idx}]"
            )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if type(key) is not str or _has_control_chars(key):
                raise ValueError(f"{label} contains invalid key")
            _validate_json_value_bounds(
                item,
                depth=depth + 1,
                max_depth=max_depth,
                label=f"{label}.{key}",
            )
        return
    raise ValueError(f"{label} contains non-JSON value of type {type(value).__name__}")


def _validate_schema_node(
    schema: Any,
    *,
    depth: int,
    label: str,
    require_object: bool = False,
) -> dict[str, Any]:
    if not isinstance(schema, Mapping):
        raise ValueError(f"{label} must be a JSON Schema object")
    if depth > PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH:
        raise ValueError(
            f"{label} exceeds maximum schema depth of {PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH}"
        )
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if type(key) is not str:
            raise ValueError(f"{label} schema keys must be strings")
        if key in _FORBIDDEN_SCHEMA_KEYS:
            raise ValueError(f"{label}.{key} is not allowed in bounded input_schema")
        if key not in _ALLOWED_PROPERTY_SCHEMA_KEYS and not key.startswith("x-ui-"):
            raise ValueError(f"{label}.{key} is not an allowed input_schema keyword")
        out[key] = value

    schema_type = out.get("type")
    if require_object:
        if schema_type != "object":
            raise ValueError(f"{label}.type must be 'object'")
    elif schema_type not in _ALLOWED_SCHEMA_TYPES:
        raise ValueError(
            f"{label}.type must be one of {sorted(_ALLOWED_SCHEMA_TYPES)}"
        )

    if "additionalProperties" in out and out["additionalProperties"] is not False:
        raise ValueError(f"{label}.additionalProperties must be false when specified")

    if "title" in out:
        _validate_canonical_text(out["title"], max_length=80, label=f"{label}.title")
    if "description" in out:
        _validate_canonical_text(
            out["description"], max_length=240, label=f"{label}.description"
        )
    if "enum" in out:
        raw_enum = out["enum"]
        if not isinstance(raw_enum, list) or not (1 <= len(raw_enum) <= 64):
            raise ValueError(f"{label}.enum must be a non-empty list of <= 64 values")
        for idx, item in enumerate(raw_enum):
            if type(item) not in _SCALAR_VALUE_TYPES:
                raise ValueError(f"{label}.enum[{idx}] must be a scalar JSON value")
            if type(item) is float and not math.isfinite(item):
                raise ValueError(f"{label}.enum[{idx}] must be finite")

    for num_key in (
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ):
        if num_key in out:
            val = out[num_key]
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError(f"{label}.{num_key} must be a finite number")

    for int_key in ("minLength", "maxLength", "minItems", "maxItems"):
        if int_key in out:
            val = out[int_key]
            if type(val) is not int or val < 0:
                raise ValueError(f"{label}.{int_key} must be a non-negative integer")

    if "pattern" in out:
        pat = out["pattern"]
        if type(pat) is not str or len(pat) > 128 or _has_control_chars(pat):
            raise ValueError(f"{label}.pattern must be a valid regex <= 128 chars")
        try:
            re.compile(pat)
        except re.error as exc:
            raise ValueError(f"{label}.pattern is not a valid regex") from exc

    if "default" in out:
        _validate_json_value_bounds(
            out["default"],
            depth=1,
            max_depth=PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH,
            label=f"{label}.default",
        )

    if schema_type == "object":
        raw_props = out.get("properties", {})
        if not isinstance(raw_props, Mapping):
            raise ValueError(f"{label}.properties must be an object")
        if len(raw_props) > PLUGIN_UI_MAX_INPUT_SCHEMA_PROPERTIES:
            raise ValueError(
                f"{label}.properties exceeds maximum of {PLUGIN_UI_MAX_INPUT_SCHEMA_PROPERTIES} keys"
            )
        validated_props: dict[str, Any] = {}
        for prop_name, prop_schema in raw_props.items():
            if (
                type(prop_name) is not str
                or not (1 <= len(prop_name) <= 64)
                or _has_control_chars(prop_name)
                or prop_name.strip() != prop_name
            ):
                raise ValueError(
                    f"{label}.properties key {prop_name!r} must be 1..64 canonical chars"
                )
            validated_props[prop_name] = _validate_schema_node(
                prop_schema,
                depth=depth + 1,
                label=f"{label}.properties.{prop_name}",
            )
        out["properties"] = validated_props
        if "required" in out:
            req = out["required"]
            if (
                not isinstance(req, list)
                or any(type(item) is not str for item in req)
                or len(req) != len(set(req))
                or any(item not in validated_props for item in req)
            ):
                raise ValueError(
                    f"{label}.required must be a list of unique declared property names"
                )
    elif schema_type == "array":
        if "items" not in out:
            raise ValueError(f"{label}.items is required for array schema")
        out["items"] = _validate_schema_node(
            out["items"],
            depth=depth + 1,
            label=f"{label}.items",
        )

    return out


def validate_bounded_input_schema(
    schema: Any, *, label: str = "input_schema"
) -> dict[str, Any]:
    validated = _validate_schema_node(
        schema, depth=1, label=label, require_object=True
    )
    try:
        encoded = json.dumps(
            validated,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be finite JSON") from exc
    if len(encoded) > PLUGIN_UI_MAX_INPUT_SCHEMA_BYTES:
        raise ValueError(
            f"{label} exceeds maximum serialized size of {PLUGIN_UI_MAX_INPUT_SCHEMA_BYTES} bytes"
        )
    return validated


def _webview_contract():
    # Core SDK installations can validate declarative panels without yoao-sdk.
    try:
        from yoao.contracts.plugin import ui
    except ImportError as exc:
        raise ValueError("webview requires yoao-sdk[protocol] with sandbox support") from exc
    return ui


class PluginUiRpcMethodV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    name: StrictStr = Field(
        min_length=1, max_length=64, pattern=PLUGIN_UI_IDENTIFIER_PATTERN
    )
    description: StrictStr | None = None
    read_only: StrictBool
    output_kind: PluginUiRpcOutputKind = "ui_view"
    view_protocol: PluginUiViewProtocol | None = PLUGIN_UI_VIEW_PROTOCOL
    proposal_protocol: PluginUiProposalProtocol | None = None
    analysis_protocol: Literal["yoao-image-analysis/v1"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    timeout_ms: StrictInt = Field(default=5000, gt=0)
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return validate_plugin_ui_identifier(value, label="rpc_methods[].name")

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(
            value, max_length=160, label="rpc_methods[].description"
        )

    @field_validator("input_schema")
    @classmethod
    def _validate_input_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        return validate_bounded_input_schema(value, label="rpc_methods[].input_schema")

    @model_validator(mode="after")
    def _validate_intent(self) -> PluginUiRpcMethodV1:
        if self.output_kind == "image_analysis_heatmap":
            method = _webview_contract().PluginUiRpcMethodV1.model_validate(
                self.model_dump(exclude_unset=True)
            )
            object.__setattr__(self, "view_protocol", method.view_protocol)
            object.__setattr__(self, "analysis_protocol", method.analysis_protocol)
            return self
        if self.timeout_ms > PLUGIN_UI_MAX_TIMEOUT_MS:
            raise ValueError(f"RPC timeout_ms must be <= {PLUGIN_UI_MAX_TIMEOUT_MS}")
        if self.analysis_protocol is not None or self.view_protocol != PLUGIN_UI_VIEW_PROTOCOL:
            raise ValueError("invalid protocol for non-analysis RPC method")
        if self.read_only is True:
            if self.output_kind != "ui_view":
                raise ValueError("read_only=true RPC methods must use output_kind='ui_view'")
            if self.proposal_protocol is not None:
                raise ValueError("read_only=true RPC methods must not declare proposal_protocol")
        else:
            if self.output_kind != "proposal_bundle":
                raise ValueError("read_only=false RPC methods must use output_kind='proposal_bundle'")
            if (
                self.proposal_protocol is not None
                and self.proposal_protocol != PLUGIN_UI_PROPOSAL_PROTOCOL
            ):
                raise ValueError(f"unsupported proposal_protocol {self.proposal_protocol!r}")
        return self


class PluginUiPanelV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: StrictStr = Field(
        min_length=1, max_length=64, pattern=PLUGIN_UI_IDENTIFIER_PATTERN
    )
    title: StrictStr = Field(min_length=1, max_length=PLUGIN_UI_MAX_PANEL_TITLE_LEN)
    description: StrictStr | None = None
    slot: PluginUiSlot = "workbench.inspector"
    renderer: PluginUiRenderer = "declarative"
    sandbox: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    image_analysis: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)
    view_protocol: PluginUiViewProtocol | None = PLUGIN_UI_VIEW_PROTOCOL
    contexts: list[PluginUiContext] = Field(min_length=1, max_length=4)
    methods: list[StrictStr] = Field(default_factory=list, max_length=PLUGIN_UI_MAX_RPC_METHODS)
    proposal_methods: list[StrictStr] = Field(
        default_factory=list, max_length=PLUGIN_UI_MAX_RPC_METHODS
    )
    initial_method: StrictStr | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return validate_plugin_ui_identifier(value, label="panels[].id")

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _validate_canonical_text(
            value, max_length=PLUGIN_UI_MAX_PANEL_TITLE_LEN, label="panels[].title"
        )

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(
            value, max_length=160, label="panels[].description"
        )

    @field_validator("contexts")
    @classmethod
    def _validate_contexts(cls, value: list[PluginUiContext]) -> list[PluginUiContext]:
        if len(value) != len(set(value)):
            raise ValueError("panels[].contexts must not contain duplicates")
        return value

    @field_validator("methods")
    @classmethod
    def _validate_methods(cls, value: list[str]) -> list[str]:
        validated = [
            validate_plugin_ui_identifier(item, label="panels[].methods[]")
            for item in value
        ]
        if len(validated) != len(set(validated)):
            raise ValueError("panels[].methods must not contain duplicates")
        return validated

    @field_validator("proposal_methods")
    @classmethod
    def _validate_proposal_methods(cls, value: list[str]) -> list[str]:
        validated = [
            validate_plugin_ui_identifier(item, label="panels[].proposal_methods[]")
            for item in value
        ]
        if len(validated) != len(set(validated)):
            raise ValueError("panels[].proposal_methods must not contain duplicates")
        return validated

    @field_validator("initial_method")
    @classmethod
    def _validate_initial_method(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_plugin_ui_identifier(value, label="panels[].initial_method")

    @model_validator(mode="after")
    def _validate_initial_membership(self) -> PluginUiPanelV1:
        if self.renderer == "webview":
            if not self.sandbox or self.sandbox.get("data_source") != "backend_rpc" or self.proposal_methods:
                raise ValueError("inference webviews require a read-only backend_rpc sandbox")
            panel = _webview_contract().PluginUiPanelV1.model_validate(self.model_dump(exclude_unset=True))
            object.__setattr__(self, "view_protocol", panel.view_protocol)
            return self
        if self.sandbox is not None or self.image_analysis is not None:
            raise ValueError("declarative panels cannot declare a sandbox or image_analysis")
        if self.view_protocol is None:
            raise ValueError("declarative panels require a view_protocol")
        if self.initial_method not in self.methods:
            raise ValueError(
                f"panels[].initial_method {self.initial_method!r} must be listed in panels[].methods"
            )
        if set(self.methods) & set(self.proposal_methods):
            raise ValueError("panels[].proposal_methods must not overlap with panels[].methods")
        return self


class PluginUiManifestV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    panels: list[PluginUiPanelV1] = Field(min_length=1, max_length=PLUGIN_UI_MAX_PANELS)
    rpc_methods: list[PluginUiRpcMethodV1] = Field(
        min_length=1, max_length=PLUGIN_UI_MAX_RPC_METHODS
    )

    @model_validator(mode="after")
    def _validate_cross_references(self) -> PluginUiManifestV1:
        if any(panel.image_analysis is not None for panel in self.panels):
            _webview_contract().PluginUiManifestV1.model_validate(self.model_dump(exclude_none=True))
            return self
        if len({panel.id for panel in self.panels}) != len(self.panels):
            raise ValueError("ui.panels ids must be unique")
        method_map: dict[str, PluginUiRpcMethodV1] = {}
        for method in self.rpc_methods:
            if method.name in method_map:
                raise ValueError(f"duplicate ui.rpc_methods name: {method.name!r}")
            method_map[method.name] = method
        for panel in self.panels:
            for method_name in panel.methods:
                method = method_map.get(method_name)
                if method is None:
                    raise ValueError(
                        f"ui.panels[{panel.id!r}] references undeclared RPC method {method_name!r}"
                    )
                if method.read_only is not True or method.output_kind != "ui_view":
                    raise ValueError(
                        f"ui.panels[{panel.id!r}] method {method_name!r} must be read_only ui_view"
                    )
                if method.view_protocol != panel.view_protocol:
                    raise ValueError(
                        f"ui.panels[{panel.id!r}] view_protocol does not match method {method_name!r}"
                    )
            for method_name in panel.proposal_methods:
                method = method_map.get(method_name)
                if method is None:
                    raise ValueError(
                        f"ui.panels[{panel.id!r}] references undeclared proposal method {method_name!r}"
                    )
                if method.read_only is not False or method.output_kind != "proposal_bundle":
                    raise ValueError(
                        f"ui.panels[{panel.id!r}] proposal method {method_name!r} must be read_only=false proposal_bundle"
                    )
        return self


class UiActionFocusAnnotationV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["focus_annotation"]
    label: StrictStr = Field(min_length=1, max_length=64)
    annotation_id: StrictStr = Field(min_length=1, max_length=128)
    frame_index: StrictInt | None = Field(default=None, ge=0)

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=64, label="action.label")

    @field_validator("annotation_id")
    @classmethod
    def _validate_annotation_id(cls, value: str) -> str:
        return _validate_canonical_text(
            value, max_length=128, label="action.annotation_id"
        )


class UiActionSeekFrameV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["seek_frame"]
    label: StrictStr = Field(min_length=1, max_length=64)
    frame_index: StrictInt = Field(ge=0)

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=64, label="action.label")


class UiActionInvokeRpcV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["invoke_rpc"]
    label: StrictStr = Field(min_length=1, max_length=64)
    method: StrictStr = Field(
        min_length=1, max_length=64, pattern=PLUGIN_UI_IDENTIFIER_PATTERN
    )
    input: dict[str, Any] = Field(default_factory=dict)
    style: Literal["default", "primary", "ghost"] = "default"

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=64, label="action.label")

    @field_validator("method")
    @classmethod
    def _validate_method(cls, value: str) -> str:
        return validate_plugin_ui_identifier(value, label="action.method")

    @field_validator("input")
    @classmethod
    def _validate_input(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_json_value_bounds(
            value,
            depth=1,
            max_depth=PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH,
            label="action.input",
        )
        return value


PluginUiActionV1 = Annotated[
    UiActionFocusAnnotationV1 | UiActionSeekFrameV1 | UiActionInvokeRpcV1,
    Field(discriminator="kind"),
]

UiMetricValue = StrictStr | StrictInt | StrictFloat
UiScalarCellValue = StrictStr | StrictInt | StrictFloat | StrictBool | None


class UiMetricItemV1(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    label: StrictStr = Field(min_length=1, max_length=48)
    value: UiMetricValue
    unit: StrictStr | None = None
    tone: PluginUiTone = "neutral"

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=48, label="metric_item.label")

    @field_validator("value")
    @classmethod
    def _validate_value(cls, value: str | int | float) -> str | int | float:
        if type(value) is str:
            return _validate_canonical_text(
                value, max_length=64, label="metric_item.value"
            )
        if type(value) is float and not math.isfinite(value):
            raise ValueError("metric_item.value must be finite")
        return value

    @field_validator("unit")
    @classmethod
    def _validate_unit(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(value, max_length=16, label="metric_item.unit")


class UiMetricRowNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: Literal["metric_row"]
    items: list[UiMetricItemV1] = Field(min_length=1, max_length=12)


class UiKvItemV1(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    key: StrictStr = Field(min_length=1, max_length=64)
    value: StrictStr | StrictInt | StrictFloat | StrictBool
    mono: StrictBool = False
    tone: PluginUiTone = "neutral"

    @field_validator("key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=64, label="kv_item.key")

    @field_validator("value")
    @classmethod
    def _validate_value(
        cls, value: str | int | float | bool
    ) -> str | int | float | bool:
        if type(value) is str:
            return _validate_canonical_text(
                value, max_length=256, label="kv_item.value"
            )
        if type(value) is float and not math.isfinite(value):
            raise ValueError("kv_item.value must be finite")
        return value


class UiKvListNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: Literal["kv_list"]
    title: StrictStr | None = None
    items: list[UiKvItemV1] = Field(min_length=1, max_length=64)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(value, max_length=80, label="kv_list.title")


class UiTableColumnV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    key: StrictStr = Field(min_length=1, max_length=64)
    label: StrictStr = Field(min_length=1, max_length=64)
    align: Literal["left", "right", "center"] = "left"
    mono: StrictBool = False

    @field_validator("key")
    @classmethod
    def _validate_key(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=64, label="table.column.key")

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str) -> str:
        return _validate_canonical_text(
            value, max_length=64, label="table.column.label"
        )


class UiTableRowV1(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )

    id: StrictStr = Field(min_length=1, max_length=128)
    cells: dict[StrictStr, UiScalarCellValue]
    action: PluginUiActionV1 | None = None
    tone: PluginUiTone = "neutral"

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=128, label="table.row.id")

    @field_validator("cells")
    @classmethod
    def _validate_cells(
        cls, value: dict[str, str | int | float | bool | None]
    ) -> dict[str, str | int | float | bool | None]:
        for key, cell in value.items():
            _validate_canonical_text(key, max_length=64, label="table.row.cells key")
            if type(cell) is str and (
                len(cell) > 256 or _has_control_chars(cell, allow_multiline=False)
            ):
                raise ValueError(
                    f"table.row.cells.{key} must be <= 256 printable chars"
                )
            if type(cell) is float and not math.isfinite(cell):
                raise ValueError(f"table.row.cells.{key} must be finite")
        return value


class UiTableNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: Literal["table"]
    title: StrictStr | None = None
    columns: list[UiTableColumnV1] = Field(min_length=1, max_length=12)
    rows: list[UiTableRowV1] = Field(default_factory=list, max_length=200)
    empty_text: StrictStr | None = None

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(value, max_length=80, label="table.title")

    @field_validator("empty_text")
    @classmethod
    def _validate_empty_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(value, max_length=160, label="table.empty_text")

    @model_validator(mode="after")
    def _validate_columns_and_rows(self) -> UiTableNodeV1:
        col_keys = [col.key for col in self.columns]
        if len(col_keys) != len(set(col_keys)):
            raise ValueError("table.columns keys must be unique")
        allowed_keys = set(col_keys)
        row_ids: set[str] = set()
        for row in self.rows:
            if row.id in row_ids:
                raise ValueError(f"duplicate table row id: {row.id!r}")
            row_ids.add(row.id)
            unknown = set(row.cells) - allowed_keys
            if unknown:
                raise ValueError(
                    f"table row {row.id!r} contains undeclared columns: {sorted(unknown)}"
                )
        return self


class UiFormNodeV1(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, populate_by_name=True
    )

    type: Literal["form"]
    title: StrictStr | None = None
    submit_label: StrictStr = Field(min_length=1, max_length=40)
    method: StrictStr = Field(
        min_length=1, max_length=64, pattern=PLUGIN_UI_IDENTIFIER_PATTERN
    )
    input_schema: dict[str, Any] = Field(alias="schema")
    initial_values: dict[str, Any] = Field(default_factory=dict)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(value, max_length=80, label="form.title")

    @field_validator("submit_label")
    @classmethod
    def _validate_submit_label(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=40, label="form.submit_label")

    @field_validator("method")
    @classmethod
    def _validate_method(cls, value: str) -> str:
        return validate_plugin_ui_identifier(value, label="form.method")

    @field_validator("input_schema")
    @classmethod
    def _validate_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        return validate_bounded_input_schema(value, label="form.schema")

    @field_validator("initial_values")
    @classmethod
    def _validate_initial_values(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_json_value_bounds(
            value,
            depth=1,
            max_depth=PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH,
            label="form.initial_values",
        )
        return value


class UiActionBarNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: Literal["action_bar"]
    actions: list[PluginUiActionV1] = Field(min_length=1, max_length=8)


class UiAlertNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: Literal["alert"]
    tone: PluginUiAlertTone = "info"
    title: StrictStr = Field(min_length=1, max_length=80)
    message: StrictStr | None = None

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=80, label="alert.title")

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(
            value, max_length=500, label="alert.message", allow_multiline=True
        )


class UiMarkdownNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: Literal["markdown"]
    content: StrictStr = Field(min_length=1, max_length=8192)

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        if (
            not value
            or not value.strip()
            or len(value) > 8192
            or _has_control_chars(value, allow_multiline=True)
        ):
            raise ValueError(
                "markdown.content must be 1..8192 printable characters without control chars"
            )
        return value


class UiSectionNodeV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    type: Literal["section"]
    title: StrictStr = Field(min_length=1, max_length=80)
    description: StrictStr | None = None
    collapsible: StrictBool = False
    default_open: StrictBool = True
    children: list[PluginUiNodeV1] = Field(min_length=1, max_length=64)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _validate_canonical_text(value, max_length=80, label="section.title")

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(
            value, max_length=240, label="section.description"
        )


PluginUiNodeV1 = Annotated[
    UiSectionNodeV1
    | UiKvListNodeV1
    | UiTableNodeV1
    | UiMetricRowNodeV1
    | UiFormNodeV1
    | UiActionBarNodeV1
    | UiAlertNodeV1
    | UiMarkdownNodeV1,
    Field(discriminator="type"),
]

UiSectionNodeV1.model_rebuild()


def _format_loc(loc: Sequence[Any]) -> str:
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            s = str(item)
            if s in {
                "section",
                "kv_list",
                "table",
                "metric_row",
                "form",
                "action_bar",
                "alert",
                "markdown",
                "focus_annotation",
                "seek_frame",
                "invoke_rpc",
            }:
                continue
            parts.append(s)
    return ".".join(parts)


def _walk_view_nodes(
    nodes: Sequence[PluginUiNodeV1],
    *,
    depth: int,
    counter: list[int],
    prefix: str,
) -> None:
    for idx, node in enumerate(nodes):
        node_path = f"{prefix}[{idx}]"
        if depth > PLUGIN_UI_VIEW_MAX_DEPTH:
            raise UiViewValidationError(
                node_path,
                f"exceeds maximum nesting depth of {PLUGIN_UI_VIEW_MAX_DEPTH}",
            )
        counter[0] += 1
        if counter[0] > PLUGIN_UI_VIEW_MAX_NODES:
            raise UiViewValidationError(
                node_path,
                f"exceeds maximum total node count of {PLUGIN_UI_VIEW_MAX_NODES}",
            )
        if isinstance(node, UiSectionNodeV1):
            _walk_view_nodes(
                node.children,
                depth=depth + 1,
                counter=counter,
                prefix=f"{node_path}.children",
            )


class PluginUiViewV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    protocol: PluginUiViewProtocol = PLUGIN_UI_VIEW_PROTOCOL
    title: StrictStr | None = None
    summary: StrictStr | None = None
    nodes: list[PluginUiNodeV1] = Field(min_length=1, max_length=PLUGIN_UI_VIEW_MAX_NODES)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(value, max_length=64, label="view.title")

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_canonical_text(value, max_length=240, label="view.summary")

    @model_validator(mode="after")
    def _validate_tree_bounds(self) -> PluginUiViewV1:
        _walk_view_nodes(self.nodes, depth=1, counter=[0], prefix="nodes")
        return self


def _check_method_refs(
    nodes: Sequence[PluginUiNodeV1],
    *,
    allowed: set[str],
    prefix: str,
) -> None:
    for idx, node in enumerate(nodes):
        node_path = f"{prefix}[{idx}]"
        if isinstance(node, UiSectionNodeV1):
            _check_method_refs(
                node.children, allowed=allowed, prefix=f"{node_path}.children"
            )
        elif isinstance(node, UiActionBarNodeV1):
            for a_idx, action in enumerate(node.actions):
                if isinstance(action, UiActionInvokeRpcV1) and action.method not in allowed:
                    raise UiViewValidationError(
                        f"{node_path}.actions[{a_idx}].method",
                        f"undeclared RPC method {action.method!r}",
                    )
        elif isinstance(node, UiTableNodeV1):
            for r_idx, row in enumerate(node.rows):
                if (
                    isinstance(row.action, UiActionInvokeRpcV1)
                    and row.action.method not in allowed
                ):
                    raise UiViewValidationError(
                        f"{node_path}.rows[{r_idx}].action.method",
                        f"undeclared RPC method {row.action.method!r}",
                    )
        elif isinstance(node, UiFormNodeV1):
            if node.method not in allowed:
                raise UiViewValidationError(
                    f"{node_path}.method",
                    f"undeclared RPC method {node.method!r}",
                )


def validate_ui_view(
    payload: PluginUiViewV1 | Mapping[str, Any],
    *,
    allowed_methods: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate a yoao-ui-view/v1 object and return canonical JSON-ready dict."""
    try:
        parsed = (
            payload
            if isinstance(payload, PluginUiViewV1)
            else PluginUiViewV1.model_validate(payload)
        )
    except UiViewValidationError:
        raise
    except ValidationError as exc:
        first = exc.errors()[0]
        orig = (first.get("ctx") or {}).get("error")
        if isinstance(orig, UiViewValidationError):
            raise orig from exc
        path = _format_loc(first.get("loc") or ())
        msg = str(first.get("msg") or "invalid yoao-ui-view/v1 payload")
        raise UiViewValidationError(path, msg) from exc

    if allowed_methods is not None:
        _check_method_refs(parsed.nodes, allowed=set(allowed_methods), prefix="nodes")

    dumped = parsed.model_dump(mode="json", by_alias=True, exclude_none=True)
    encoded = json.dumps(
        dumped,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    if len(encoded) > PLUGIN_UI_MAX_PAYLOAD_BYTES:
        raise UiViewValidationError(
            "",
            f"serialized view exceeds maximum size of {PLUGIN_UI_MAX_PAYLOAD_BYTES} bytes",
        )
    return dumped


# ---------------------------------------------------------------------------
# Author-facing builder functions (pure JSON dict output, parity with JS SDK)
# ---------------------------------------------------------------------------


def focus_annotation(
    label: str, annotation_id: str, *, frame_index: int | None = None
) -> dict[str, Any]:
    action = UiActionFocusAnnotationV1(
        kind="focus_annotation",
        label=label,
        annotation_id=annotation_id,
        frame_index=frame_index,
    )
    return action.model_dump(mode="json", exclude_none=True)


def seek_frame(label: str, frame_index: int) -> dict[str, Any]:
    action = UiActionSeekFrameV1(
        kind="seek_frame",
        label=label,
        frame_index=frame_index,
    )
    return action.model_dump(mode="json", exclude_none=True)


def invoke_rpc(
    label: str,
    method: str,
    *,
    input: Mapping[str, Any] | None = None,
    style: Literal["default", "primary", "ghost"] = "default",
) -> dict[str, Any]:
    action = UiActionInvokeRpcV1(
        kind="invoke_rpc",
        label=label,
        method=method,
        input=dict(input or {}),
        style=style,
    )
    return action.model_dump(mode="json", exclude_none=True)


def metric_item(
    label: str,
    value: str | int | float,
    *,
    unit: str | None = None,
    tone: PluginUiTone = "neutral",
) -> dict[str, Any]:
    item = UiMetricItemV1(label=label, value=value, unit=unit, tone=tone)
    return item.model_dump(mode="json", exclude_none=True)


def metric_row(items: Sequence[Mapping[str, Any] | UiMetricItemV1]) -> dict[str, Any]:
    node = UiMetricRowNodeV1(type="metric_row", items=list(items))  # type: ignore[arg-type]
    return node.model_dump(mode="json", exclude_none=True)


def kv_item(
    key: str,
    value: str | int | float | bool,
    *,
    mono: bool = False,
    tone: PluginUiTone = "neutral",
) -> dict[str, Any]:
    item = UiKvItemV1(key=key, value=value, mono=mono, tone=tone)
    return item.model_dump(mode="json", exclude_none=True)


def kv_list(
    items: Sequence[Mapping[str, Any] | UiKvItemV1], *, title: str | None = None
) -> dict[str, Any]:
    node = UiKvListNodeV1(type="kv_list", title=title, items=list(items))  # type: ignore[arg-type]
    return node.model_dump(mode="json", exclude_none=True)


def table_column(
    key: str,
    label: str,
    *,
    align: Literal["left", "right", "center"] = "left",
    mono: bool = False,
) -> dict[str, Any]:
    col = UiTableColumnV1(key=key, label=label, align=align, mono=mono)
    return col.model_dump(mode="json", exclude_none=True)


def table_row(
    id: str,
    cells: Mapping[str, str | int | float | bool | None],
    *,
    action: Mapping[str, Any] | PluginUiActionV1 | None = None,
    tone: PluginUiTone = "neutral",
) -> dict[str, Any]:
    row = UiTableRowV1(id=id, cells=dict(cells), action=action, tone=tone)  # type: ignore[arg-type]
    return row.model_dump(mode="json", exclude_none=True)


def table(
    columns: Sequence[Mapping[str, Any] | UiTableColumnV1],
    rows: Sequence[Mapping[str, Any] | UiTableRowV1] = (),
    *,
    title: str | None = None,
    empty_text: str | None = None,
) -> dict[str, Any]:
    node = UiTableNodeV1(
        type="table",
        title=title,
        columns=list(columns),  # type: ignore[arg-type]
        rows=list(rows),  # type: ignore[arg-type]
        empty_text=empty_text,
    )
    return node.model_dump(mode="json", exclude_none=True)


def form(
    method: str,
    schema: Mapping[str, Any],
    *,
    submit_label: str,
    title: str | None = None,
    initial_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    node = UiFormNodeV1(
        type="form",
        title=title,
        submit_label=submit_label,
        method=method,
        schema=dict(schema),
        initial_values=dict(initial_values or {}),
    )
    return node.model_dump(mode="json", by_alias=True, exclude_none=True)


def action_bar(actions: Sequence[Mapping[str, Any] | PluginUiActionV1]) -> dict[str, Any]:
    node = UiActionBarNodeV1(type="action_bar", actions=list(actions))  # type: ignore[arg-type]
    return node.model_dump(mode="json", exclude_none=True)


def alert(
    title: str,
    *,
    tone: PluginUiAlertTone = "info",
    message: str | None = None,
) -> dict[str, Any]:
    node = UiAlertNodeV1(type="alert", tone=tone, title=title, message=message)
    return node.model_dump(mode="json", exclude_none=True)


def markdown(content: str) -> dict[str, Any]:
    node = UiMarkdownNodeV1(type="markdown", content=content)
    return node.model_dump(mode="json", exclude_none=True)


def section(
    title: str,
    children: Sequence[Mapping[str, Any] | PluginUiNodeV1],
    *,
    description: str | None = None,
    collapsible: bool = False,
    default_open: bool = True,
) -> dict[str, Any]:
    node = UiSectionNodeV1(
        type="section",
        title=title,
        description=description,
        collapsible=collapsible,
        default_open=default_open,
        children=list(children),  # type: ignore[arg-type]
    )
    return node.model_dump(mode="json", by_alias=True, exclude_none=True)


def ui_view(
    nodes: Sequence[Mapping[str, Any] | PluginUiNodeV1],
    *,
    title: str | None = None,
    summary: str | None = None,
    allowed_methods: Sequence[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "protocol": PLUGIN_UI_VIEW_PROTOCOL,
        "nodes": list(nodes),
    }
    if title is not None:
        payload["title"] = title
    if summary is not None:
        payload["summary"] = summary
    return validate_ui_view(payload, allowed_methods=allowed_methods)


__all__ = [
    "PLUGIN_UI_ACTION_KINDS",
    "PLUGIN_UI_CONTEXTS",
    "PLUGIN_UI_IDENTIFIER_PATTERN",
    "PLUGIN_UI_MAX_INPUT_SCHEMA_BYTES",
    "PLUGIN_UI_MAX_INPUT_SCHEMA_DEPTH",
    "PLUGIN_UI_MAX_INPUT_SCHEMA_PROPERTIES",
    "PLUGIN_UI_MAX_PANELS",
    "PLUGIN_UI_MAX_PANEL_TITLE_LEN",
    "PLUGIN_UI_MAX_PAYLOAD_BYTES",
    "PLUGIN_UI_MAX_RPC_METHODS",
    "PLUGIN_UI_MAX_TIMEOUT_MS",
    "PLUGIN_UI_NODE_TYPES",
    "PLUGIN_UI_RENDERERS",
    "PLUGIN_UI_RPC_OUTPUT_KINDS",
    "PLUGIN_UI_SLOTS",
    "PLUGIN_UI_TONES",
    "PLUGIN_UI_VIEW_MAX_DEPTH",
    "PLUGIN_UI_VIEW_MAX_NODES",
    "PLUGIN_UI_VIEW_PROTOCOL",
    "PluginUiActionV1",
    "PluginUiAlertTone",
    "PluginUiContext",
    "PluginUiManifestV1",
    "PluginUiNodeV1",
    "PluginUiPanelV1",
    "PluginUiRenderer",
    "PluginUiRpcMethodV1",
    "PluginUiRpcOutputKind",
    "PluginUiSlot",
    "PluginUiTone",
    "PluginUiViewProtocol",
    "PluginUiViewV1",
    "UiActionBarNodeV1",
    "UiActionFocusAnnotationV1",
    "UiActionInvokeRpcV1",
    "UiActionSeekFrameV1",
    "UiAlertNodeV1",
    "UiFormNodeV1",
    "UiKvItemV1",
    "UiKvListNodeV1",
    "UiMarkdownNodeV1",
    "UiMetricItemV1",
    "UiMetricRowNodeV1",
    "UiSectionNodeV1",
    "UiTableColumnV1",
    "UiTableNodeV1",
    "UiTableRowV1",
    "UiViewValidationError",
    "action_bar",
    "alert",
    "focus_annotation",
    "form",
    "invoke_rpc",
    "kv_item",
    "kv_list",
    "markdown",
    "metric_item",
    "metric_row",
    "section",
    "seek_frame",
    "table",
    "table_column",
    "table_row",
    "ui_view",
    "validate_bounded_input_schema",
    "validate_plugin_ui_identifier",
    "validate_ui_view",
]

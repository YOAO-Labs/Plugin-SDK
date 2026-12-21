from __future__ import annotations

import base64
import json
import re
import uuid
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from yoao_plugin_sdk._validators import _validate_printable_text, validate_homepage

FORMAT_ADAPTER_PROTOCOL_V1 = "yoao-format-adapter/v1"
FORMAT_ADAPTER_PROTOCOL_V2 = "yoao-format-adapter/v2"
FORMAT_ADAPTER_PROTOCOL = FORMAT_ADAPTER_PROTOCOL_V1
SUPPORTED_FORMAT_ADAPTER_PROTOCOLS = frozenset(
    {FORMAT_ADAPTER_PROTOCOL_V1, FORMAT_ADAPTER_PROTOCOL_V2}
)
MAX_PARSED_ITEMS = 10_000
MAX_EXPORT_FILES = 10_000
MAX_EXPORT_MEDIA_LAYOUT = 10_000

BUILTIN_FORMAT_IDS = frozenset(
    {
        "native_json",
        "coco",
        "yolo",
        "yolo-det",
        "yolo-obb",
        "yolo-seg",
        "label-studio-brush",
        "binary-png",
        "indexed-png",
        "video_json",
        "yolo-frames-det",
        "yolo-frames-seg",
        "coco-frames-seg",
        "davis",
        "youtube-vos",
        "mots",
        "mot",
        "kitti",
        "nuscenes",
        "coco-multicamera",
        "pointmask",
        "voc",
    }
)
BUILTIN_FORMAT_GROUPS = frozenset({"yolo", "coco", "png-mask", "mot", "native-json"})

_FORMAT_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_GROUP_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_ACCEPT_EXT_PATTERN = re.compile(r"^\.[a-zA-Z0-9][a-zA-Z0-9._-]{0,31}$")
_ACCEPT_MIME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9.+-]*/(\*|[a-z0-9][a-z0-9.+_-]*)$")

_MAX_OPTION_SCHEMA_BYTES = 8192
_MAX_OPTION_SCHEMA_PROPERTIES = 8
_MAX_OPTION_SCHEMA_ENUM = 32
_ALLOWED_SCHEMA_TOP_KEYS = frozenset(
    {"type", "properties", "required", "additionalProperties", "title", "description"}
)
_ALLOWED_PROP_KEYS = frozenset(
    {
        "type",
        "title",
        "description",
        "default",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "enum",
    }
)
_ALLOWED_SCALAR_TYPES = frozenset({"string", "integer", "boolean"})


def _validate_format_id(value: str) -> str:
    if type(value) is not str or not _FORMAT_ID_PATTERN.fullmatch(value):
        raise ValueError("format_id must match ^[a-z][a-z0-9_-]{1,63}$")
    if value in BUILTIN_FORMAT_IDS:
        raise ValueError(f"format_id {value!r} collides with a built-in format")
    return value


def _validate_group_id(value: str) -> str:
    if type(value) is not str or not _GROUP_ID_PATTERN.fullmatch(value):
        raise ValueError("group must match ^[a-z][a-z0-9_-]{0,63}$")
    if value in BUILTIN_FORMAT_GROUPS:
        raise ValueError(f"group {value!r} collides with a built-in format group")
    return value


def _validate_accept_entry(value: str) -> str:
    if (
        type(value) is not str
        or not value
        or len(value) > 128
        or any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in value)
    ):
        raise ValueError("accept entries must be 1..128 printable ASCII characters")
    if not (_ACCEPT_EXT_PATTERN.fullmatch(value) or _ACCEPT_MIME_PATTERN.fullmatch(value)):
        raise ValueError(f"invalid accept entry: {value!r}")
    return value


def _validate_option_schema(schema: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(schema, dict):
        raise ValueError("option schema must be an object")
    if not schema:
        return {}
    try:
        encoded = json.dumps(
            schema,
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("option schema must contain finite JSON values") from exc
    if len(encoded) > _MAX_OPTION_SCHEMA_BYTES:
        raise ValueError("option schema exceeds 8 KiB")
    extra_top = set(schema) - _ALLOWED_SCHEMA_TOP_KEYS
    if extra_top:
        raise ValueError(f"option schema contains disallowed keys: {sorted(extra_top)}")
    if schema.get("type") != "object":
        raise ValueError("option schema type must be 'object'")
    if schema.get("additionalProperties") is not False:
        raise ValueError("option schema additionalProperties must be false")
    properties = schema.get("properties")
    if not isinstance(properties, dict) or len(properties) > _MAX_OPTION_SCHEMA_PROPERTIES:
        raise ValueError("option schema properties must be an object with at most 8 keys")
    for prop_name, prop_spec in properties.items():
        if type(prop_name) is not str or not prop_name or len(prop_name) > 64:
            raise ValueError("option schema property names must be 1..64 chars")
        if prop_name == "overwrite":
            raise ValueError("option schema property 'overwrite' is reserved")
        if not isinstance(prop_spec, dict):
            raise ValueError(f"option schema property {prop_name!r} must be an object")
        extra_prop = set(prop_spec) - _ALLOWED_PROP_KEYS
        if extra_prop:
            raise ValueError(
                f"option schema property {prop_name!r} has disallowed keys: {sorted(extra_prop)}"
            )
        if prop_spec.get("type") not in _ALLOWED_SCALAR_TYPES:
            raise ValueError(
                f"option schema property {prop_name!r} type must be string, integer, or boolean"
            )
        if "enum" in prop_spec:
            enum_values = prop_spec["enum"]
            if (
                not isinstance(enum_values, list)
                or not enum_values
                or len(enum_values) > _MAX_OPTION_SCHEMA_ENUM
            ):
                raise ValueError(
                    f"option schema property {prop_name!r} enum must have 1..32 values"
                )
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or any(
            type(item) is not str or item not in properties for item in required
        ):
            raise ValueError("option schema required must reference declared properties")
    return schema


def _validate_safe_relative_path(path: str) -> str:
    if type(path) is not str or not path or len(path) > 255:
        raise ValueError("export file path must be 1..255 characters")
    if "\x00" in path or "\\" in path or path.startswith("/") or path.endswith("/"):
        raise ValueError(f"unsafe export file path: {path!r}")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe export file path: {path!r}")
    return path


def _validate_canonical_uuid(value: str) -> str:
    if type(value) is not str:
        raise ValueError("task_id must be a canonical lowercase UUID string")
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise ValueError(f"invalid task_id UUID: {value!r}") from exc
    if str(parsed) != value:
        raise ValueError(f"task_id must be a canonical lowercase UUID string: {value!r}")
    return value


class FormatAdapterImportSpecV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accept: list[StrictStr] = Field(default_factory=list, max_length=16)
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("accept")
    @classmethod
    def _validate_accept(cls, value: list[str]) -> list[str]:
        cleaned = [_validate_accept_entry(item) for item in value]
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("import.accept must not contain duplicates")
        return cleaned

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_option_schema(value)


class FormatAdapterExportSpecV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    options: dict[str, Any] = Field(default_factory=dict)
    includes_media: StrictBool = False

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_option_schema(value)


class SetupResponseV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v1"] = FORMAT_ADAPTER_PROTOCOL_V1
    format_id: StrictStr
    adapter_version: StrictStr = Field(min_length=1, max_length=64)
    manifest_version: StrictStr = Field(default="1", min_length=1, max_length=32)
    display_name: StrictStr
    description: StrictStr | None = None
    homepage: StrictStr | None = None
    media_types: list[Literal["image", "video", "lidar"]] = Field(min_length=1, max_length=3)
    capabilities: list[Literal["import", "export"]] = Field(min_length=1, max_length=2)
    option_schema: dict[str, Any] = Field(default_factory=dict)

    @field_validator("format_id")
    @classmethod
    def _validate_format_id_field(cls, value: str) -> str:
        return _validate_format_id(value)

    @field_validator("adapter_version")
    @classmethod
    def _validate_adapter_version(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=64, label="adapter_version")

    @field_validator("manifest_version")
    @classmethod
    def _validate_manifest_version(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=32, label="manifest_version")

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=64, label="display_name")

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=280, label="description")
        )

    @field_validator("homepage")
    @classmethod
    def _validate_homepage(cls, value: str | None) -> str | None:
        return validate_homepage(value)

    @field_validator("media_types")
    @classmethod
    def _validate_media_types(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("media_types must not contain duplicates")
        return value

    @field_validator("capabilities")
    @classmethod
    def _validate_capabilities(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("capabilities must not contain duplicates")
        return value

    @field_validator("option_schema")
    @classmethod
    def _validate_option_schema_field(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_option_schema(value)


class SetupResponseV2(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    protocol_version: Literal["yoao-format-adapter/v2"] = FORMAT_ADAPTER_PROTOCOL_V2
    format_id: StrictStr
    adapter_version: StrictStr = Field(min_length=1, max_length=64)
    manifest_version: StrictStr = Field(default="1", min_length=1, max_length=32)
    display_name: StrictStr
    description: StrictStr | None = None
    homepage: StrictStr | None = None
    group: StrictStr | None = None
    group_label: StrictStr | None = None
    group_description: StrictStr | None = None
    media_types: list[Literal["image", "video", "lidar"]] = Field(min_length=1, max_length=3)
    capabilities: list[Literal["import", "export"]] = Field(min_length=1, max_length=2)
    import_spec: FormatAdapterImportSpecV2 | None = Field(default=None, alias="import")
    export_spec: FormatAdapterExportSpecV2 | None = Field(default=None, alias="export")

    @field_validator("format_id")
    @classmethod
    def _validate_format_id_field(cls, value: str) -> str:
        return _validate_format_id(value)

    @field_validator("adapter_version")
    @classmethod
    def _validate_adapter_version(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=64, label="adapter_version")

    @field_validator("manifest_version")
    @classmethod
    def _validate_manifest_version(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=32, label="manifest_version")

    @field_validator("display_name")
    @classmethod
    def _validate_display_name(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=64, label="display_name")

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=280, label="description")
        )

    @field_validator("homepage")
    @classmethod
    def _validate_homepage(cls, value: str | None) -> str | None:
        return validate_homepage(value)

    @field_validator("group")
    @classmethod
    def _validate_group(cls, value: str | None) -> str | None:
        return None if value is None else _validate_group_id(value)

    @field_validator("group_label")
    @classmethod
    def _validate_group_label(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=64, label="group_label")
        )

    @field_validator("group_description")
    @classmethod
    def _validate_group_description(cls, value: str | None) -> str | None:
        return (
            None
            if value is None
            else _validate_printable_text(value, max_length=280, label="group_description")
        )

    @field_validator("media_types")
    @classmethod
    def _validate_media_types(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("media_types must not contain duplicates")
        return value

    @field_validator("capabilities")
    @classmethod
    def _validate_capabilities(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("capabilities must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> SetupResponseV2:
        if self.group is None and (
            self.group_label is not None or self.group_description is not None
        ):
            raise ValueError("group_label and group_description require group")
        if self.import_spec is not None and "import" not in self.capabilities:
            raise ValueError("import spec requires 'import' capability")
        if self.export_spec is not None and "export" not in self.capabilities:
            raise ValueError("export spec requires 'export' capability")
        return self


class ParsedAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_name: StrictStr = Field(min_length=1, max_length=128)
    tool_unit_id: StrictStr = Field(min_length=1, max_length=64)
    geometry: dict[str, Any]
    source_id: StrictStr | None = Field(default=None, max_length=128)
    attributes: dict[str, Any] = Field(default_factory=dict)


class ParsedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    media_path: StrictStr = Field(min_length=1, max_length=512)
    width: StrictInt | None = Field(default=None, gt=0)
    height: StrictInt | None = Field(default=None, gt=0)
    losses: list[StrictStr] = Field(default_factory=list, max_length=16)
    warnings: list[dict[str, Any]] = Field(default_factory=list, max_length=32)
    annotations: list[ParsedAnnotation] = Field(default_factory=list)
    mask_objects: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ImportParseResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v1", "yoao-format-adapter/v2"] = (
        FORMAT_ADAPTER_PROTOCOL_V1
    )
    items: list[ParsedItem] = Field(default_factory=list, max_length=MAX_PARSED_ITEMS)


class ImportParseResponseV2(ImportParseResponse):
    protocol_version: Literal["yoao-format-adapter/v2"] = FORMAT_ADAPTER_PROTOCOL_V2


class ExportRenderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v1"] = FORMAT_ADAPTER_PROTOCOL
    format_id: StrictStr
    media_type: Literal["image", "video", "lidar"]
    options: dict[str, Any] = Field(default_factory=dict)
    classes: list[StrictStr] = Field(default_factory=list)
    tasks: list[dict[str, Any]] = Field(default_factory=list)


class ExportRenderRequestV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v2"] = FORMAT_ADAPTER_PROTOCOL_V2
    format_id: StrictStr
    media_type: Literal["image", "video", "lidar"]
    options: dict[str, Any] = Field(default_factory=dict)
    classes: list[StrictStr] = Field(default_factory=list)
    tasks: list[dict[str, Any]] = Field(default_factory=list)


class ExportFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: StrictStr
    content_base64: StrictStr

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return _validate_safe_relative_path(value)

    @classmethod
    def from_bytes(cls, path: str, content: bytes) -> ExportFile:
        return cls(path=path, content_base64=base64.b64encode(content).decode("ascii"))

    def decoded_bytes(self) -> bytes:
        try:
            return base64.b64decode(self.content_base64.encode("ascii"), validate=True)
        except Exception as exc:
            raise ValueError(f"invalid base64 content for {self.path}") from exc


class ExportMediaRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: StrictStr
    path: StrictStr

    @field_validator("task_id")
    @classmethod
    def _validate_task_id(cls, value: str) -> str:
        return _validate_canonical_uuid(value)

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return _validate_safe_relative_path(value)


class ExportRenderResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v1"] = FORMAT_ADAPTER_PROTOCOL
    files: list[ExportFile] = Field(default_factory=list, max_length=MAX_EXPORT_FILES)

    @model_validator(mode="after")
    def _validate_unique_paths(self) -> ExportRenderResponse:
        seen: set[str] = set()
        for row in self.files:
            if row.path in seen:
                raise ValueError(f"duplicate export file path: {row.path}")
            seen.add(row.path)
        return self


class ExportRenderResponseV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v2"] = FORMAT_ADAPTER_PROTOCOL_V2
    files: list[ExportFile] = Field(default_factory=list, max_length=MAX_EXPORT_FILES)
    media_layout: list[ExportMediaRef] = Field(
        default_factory=list, max_length=MAX_EXPORT_MEDIA_LAYOUT
    )

    @model_validator(mode="after")
    def _validate_export_layout(self) -> ExportRenderResponseV2:
        if len(self.files) + len(self.media_layout) > MAX_EXPORT_FILES:
            raise ValueError(
                f"total exported entries (files + media_layout) exceed {MAX_EXPORT_FILES}"
            )
        seen_task_ids: set[str] = set()
        for ref in self.media_layout:
            if ref.task_id in seen_task_ids:
                raise ValueError(f"duplicate media_layout task_id: {ref.task_id}")
            seen_task_ids.add(ref.task_id)

        seen_files: set[str] = set()
        seen_dirs: set[str] = set()
        for path in (*(row.path for row in self.files), *(ref.path for ref in self.media_layout)):
            folded = path.casefold()
            if folded in seen_files:
                raise ValueError(f"duplicate export path: {path}")
            if folded in seen_dirs:
                raise ValueError(f"export path collides with directory prefix: {path}")
            parts = folded.split("/")
            for idx in range(1, len(parts)):
                prefix = "/".join(parts[:idx])
                if prefix in seen_files:
                    raise ValueError(f"export path collides with file prefix: {path}")
                seen_dirs.add(prefix)
            seen_files.add(folded)
        return self


__all__ = [
    "BUILTIN_FORMAT_GROUPS",
    "BUILTIN_FORMAT_IDS",
    "ExportFile",
    "ExportMediaRef",
    "ExportRenderRequest",
    "ExportRenderRequestV2",
    "ExportRenderResponse",
    "ExportRenderResponseV2",
    "FORMAT_ADAPTER_PROTOCOL",
    "FORMAT_ADAPTER_PROTOCOL_V1",
    "FORMAT_ADAPTER_PROTOCOL_V2",
    "FormatAdapterExportSpecV2",
    "FormatAdapterImportSpecV2",
    "ImportParseResponse",
    "ImportParseResponseV2",
    "MAX_EXPORT_FILES",
    "MAX_EXPORT_MEDIA_LAYOUT",
    "MAX_PARSED_ITEMS",
    "ParsedAnnotation",
    "ParsedItem",
    "SUPPORTED_FORMAT_ADAPTER_PROTOCOLS",
    "SetupResponseV1",
    "SetupResponseV2",
]

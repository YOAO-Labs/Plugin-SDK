"""Stdio NDJSON runtime and models for ``yoao-format-adapter/stdio-v1``."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Iterator
import contextlib
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Literal, TextIO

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

from yoao_plugin_sdk._validators import _validate_printable_text

FORMAT_ADAPTER_PROTOCOL_STDIO_V1 = "yoao-format-adapter/stdio-v1"
FORMAT_ADAPTER_PROTOCOL = FORMAT_ADAPTER_PROTOCOL_STDIO_V1
SUPPORTED_FORMAT_ADAPTER_PROTOCOLS = frozenset({FORMAT_ADAPTER_PROTOCOL_STDIO_V1})

MAX_STDIO_RECORD_BYTES = 4 * 1024 * 1024
DEFAULT_FILE_CHUNK_BYTES = 256 * 1024
MAX_PARSED_ITEMS = 10_000
MAX_EXPORT_FILES = 10_000
MAX_EXPORT_MEDIA_LAYOUT = 10_000

ENV_INPUT_DIR = "YOAO_FORMAT_INPUT_DIR"
ENV_OUTPUT_DIR = "YOAO_FORMAT_OUTPUT_DIR"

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
_MEDIA_TYPES = frozenset({"image", "video", "lidar"})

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


class StdioAdapterError(Exception):
    """Structured error emitted as a stdio ``error`` record."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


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


def _validate_safe_relative_path(path: str, *, label: str = "export file path") -> str:
    if type(path) is not str or not path or len(path) > 255:
        raise ValueError(f"{label} must be 1..255 characters")
    if (
        "\x00" in path
        or "\\" in path
        or path.startswith("/")
        or path.startswith("~")
        or path.endswith("/")
    ):
        raise ValueError(f"unsafe {label}: {path!r}")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe {label}: {path!r}")
    return path


def resolve_confined_path(base_dir: Path, handle: str, *, label: str = "input_handle") -> Path:
    """Resolve a relative handle strictly inside ``base_dir`` without escaping."""
    cleaned = _validate_safe_relative_path(handle, label=label)
    if not base_dir.is_dir():
        raise ValueError(f"base directory does not exist: {base_dir}")
    root = base_dir.resolve(strict=True)
    candidate = root.joinpath(*cleaned.split("/"))
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"{label} does not exist under input directory: {handle!r}") from exc
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError(f"{label} resolves outside input directory: {handle!r}")
    return resolved


class FormatAdapterImportSpec(BaseModel):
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


class FormatAdapterExportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    options: dict[str, Any] = Field(default_factory=dict)
    includes_media: StrictBool = False

    @field_validator("options")
    @classmethod
    def _validate_options(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_option_schema(value)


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


class ExportTaskRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: StrictStr = Field(min_length=1, max_length=128)
    display_id: StrictStr | None = Field(default=None, max_length=128)
    file_path: StrictStr = Field(min_length=1, max_length=512)
    width: StrictInt | None = Field(default=None, gt=0)
    height: StrictInt | None = Field(default=None, gt=0)
    media_handle: StrictStr | None = Field(default=None, max_length=512)
    annotations: list[dict[str, Any]] = Field(default_factory=list)
    mask_objects: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("task_id")
    @classmethod
    def _validate_task_id(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=128, label="task_id")

    @field_validator("media_handle")
    @classmethod
    def _validate_media_handle(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_safe_relative_path(value, label="media_handle")


class ExportFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: StrictStr
    content: bytes | str
    encoding: Literal["utf-8", "base64"] = "utf-8"

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        return _validate_safe_relative_path(value)

    @model_validator(mode="after")
    def _validate_content_encoding(self) -> ExportFile:
        if isinstance(self.content, str) and self.encoding == "base64":
            try:
                base64.b64decode(self.content.encode("ascii"), validate=True)
            except Exception as exc:
                raise ValueError(f"invalid base64 content for {self.path}") from exc
        return self

    @classmethod
    def from_bytes(cls, path: str, content: bytes) -> ExportFile:
        return cls(path=path, content=content, encoding="base64")

    def content_bytes(self) -> bytes:
        if isinstance(self.content, bytes):
            return self.content
        if self.encoding == "base64":
            return base64.b64decode(self.content.encode("ascii"), validate=True)
        return self.content.encode("utf-8")


class ExportMediaRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: StrictStr = Field(min_length=1, max_length=128)
    export_path: StrictStr

    @field_validator("task_id")
    @classmethod
    def _validate_task_id(cls, value: str) -> str:
        return _validate_printable_text(value, max_length=128, label="task_id")

    @field_validator("export_path")
    @classmethod
    def _validate_export_path(cls, value: str) -> str:
        return _validate_safe_relative_path(value, label="export_path")


@dataclass(frozen=True)
class ImportContext:
    format_id: str
    media_type: Literal["image", "video", "lidar"]
    staged_sha256: str
    input_path: Path
    input_handle: str
    input_size_bytes: int
    mapping: dict[str, Any]
    options: dict[str, Any]
    input_dir: Path
    output_dir: Path

    def resolve_input(self, handle: str) -> Path:
        return resolve_confined_path(self.input_dir, handle, label="input_handle")


@dataclass
class ExportContext:
    format_id: str
    media_type: Literal["image", "video", "lidar"]
    options: dict[str, Any]
    tasks: Iterator[ExportTaskRecord]
    input_dir: Path
    output_dir: Path
    classes: list[str] = field(default_factory=list)

    def resolve_media(self, handle: str) -> Path:
        return resolve_confined_path(self.input_dir, handle, label="media_handle")


class _ExportPathRegistry:
    """Rejects duplicate and file-vs-directory prefix collisions (case-insensitive)."""

    def __init__(self) -> None:
        self._files: set[str] = set()
        self._dirs: set[str] = set()

    def register(self, path: str) -> None:
        folded = path.casefold()
        if folded in self._files:
            raise StdioAdapterError("invalid_output", f"duplicate export path: {path}")
        if folded in self._dirs:
            raise StdioAdapterError(
                "invalid_output", f"export path collides with directory prefix: {path}"
            )
        parts = folded.split("/")
        for idx in range(1, len(parts)):
            prefix = "/".join(parts[:idx])
            if prefix in self._files:
                raise StdioAdapterError(
                    "invalid_output", f"export path collides with file prefix: {path}"
                )
            self._dirs.add(prefix)
        self._files.add(folded)


def _reject_json_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {value}")


def _read_ndjson_record(stream: TextIO) -> dict[str, Any] | None:
    raw = stream.readline(MAX_STDIO_RECORD_BYTES + 2)
    if raw == "":
        return None
    if len(raw.encode("utf-8")) > MAX_STDIO_RECORD_BYTES:
        raise StdioAdapterError(
            "invalid_protocol",
            f"stdin record exceeds {MAX_STDIO_RECORD_BYTES} bytes",
        )
    line = raw.rstrip("\r\n")
    if not line:
        raise StdioAdapterError("invalid_protocol", "blank NDJSON record on stdin")
    try:
        parsed = json.loads(line, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise StdioAdapterError("invalid_protocol", f"malformed JSON on stdin: {exc}") from exc
    if not isinstance(parsed, dict) or not isinstance(parsed.get("type"), str):
        raise StdioAdapterError(
            "invalid_protocol", "stdin NDJSON record must be an object with string 'type'"
        )
    return parsed


def _write_ndjson_record(stream: TextIO, record: dict[str, Any]) -> None:
    try:
        encoded = (
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        raise StdioAdapterError(
            "invalid_output", f"failed to serialize NDJSON record: {exc}"
        ) from exc
    if len(encoded.encode("utf-8")) > MAX_STDIO_RECORD_BYTES:
        raise StdioAdapterError(
            "invalid_output",
            f"stdout record exceeds {MAX_STDIO_RECORD_BYTES} bytes",
        )
    stream.write(encoded)
    stream.flush()


def _emit_export_file(
    stream: TextIO,
    entry: ExportFile,
    *,
    chunk_bytes: int = DEFAULT_FILE_CHUNK_BYTES,
) -> None:
    raw_bytes = entry.content_bytes()
    if len(raw_bytes) <= chunk_bytes:
        if isinstance(entry.content, str) and entry.encoding == "utf-8":
            _write_ndjson_record(
                stream,
                {
                    "type": "file",
                    "path": entry.path,
                    "encoding": "utf-8",
                    "content": entry.content,
                },
            )
        else:
            _write_ndjson_record(
                stream,
                {
                    "type": "file",
                    "path": entry.path,
                    "encoding": "base64",
                    "content": base64.b64encode(raw_bytes).decode("ascii"),
                },
            )
        return

    total = len(raw_bytes)
    seq = 0
    for offset in range(0, total, chunk_bytes):
        chunk = raw_bytes[offset : offset + chunk_bytes]
        eof = (offset + chunk_bytes) >= total
        _write_ndjson_record(
            stream,
            {
                "type": "file_chunk",
                "path": entry.path,
                "seq": seq,
                "encoding": "base64",
                "data": base64.b64encode(chunk).decode("ascii"),
                "eof": eof,
            },
        )
        seq += 1


def _resolve_optional_dir(env_key: str) -> Path:
    raw = os.environ.get(env_key, "").strip()
    if raw:
        return Path(raw).resolve(strict=False)
    return Path.cwd()


def _require_input_dir() -> Path:
    raw = os.environ.get(ENV_INPUT_DIR, "").strip()
    if not raw:
        raise StdioAdapterError(
            "invalid_environment",
            f"{ENV_INPUT_DIR} must be set for parse_import",
        )
    path = Path(raw)
    if not path.is_dir():
        raise StdioAdapterError(
            "invalid_environment",
            f"{ENV_INPUT_DIR} does not point to an existing directory: {raw}",
        )
    return path.resolve(strict=True)


def run_stdio_adapter(
    parse_import: Callable[[ImportContext], Iterable[ParsedItem]] | None = None,
    render_export: Callable[[ExportContext], Iterable[ExportFile | ExportMediaRef]] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Execute one ``yoao-format-adapter/stdio-v1`` invocation over NDJSON stdio.

    Returns ``0`` on success and ``1`` on failure after emitting a structured
    ``{"type": "error", ...}`` record on stdout and diagnostics on stderr.
    """
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    try:
        meta = _read_ndjson_record(in_stream)
        if meta is None:
            raise StdioAdapterError("invalid_protocol", "empty stdin; expected 'meta' record")
        if meta.get("type") != "meta":
            raise StdioAdapterError(
                "invalid_protocol",
                f"first stdin record must have type='meta', got {meta.get('type')!r}",
            )
        if meta.get("protocol_version") != FORMAT_ADAPTER_PROTOCOL_STDIO_V1:
            raise StdioAdapterError(
                "invalid_protocol",
                f"unsupported protocol_version: {meta.get('protocol_version')!r}",
            )
        operation = meta.get("operation")
        if operation not in {"parse_import", "render_export"}:
            raise StdioAdapterError(
                "unsupported_operation",
                f"unsupported operation: {operation!r}",
            )
        format_id = meta.get("format_id")
        if type(format_id) is not str or not format_id.strip():
            raise StdioAdapterError("invalid_input", "meta.format_id must be a non-empty string")
        media_type = meta.get("media_type")
        if media_type not in _MEDIA_TYPES:
            raise StdioAdapterError(
                "invalid_input",
                f"meta.media_type must be one of {sorted(_MEDIA_TYPES)}, got {media_type!r}",
            )
        options = meta.get("options", {})
        if not isinstance(options, dict):
            raise StdioAdapterError("invalid_input", "meta.options must be a JSON object")

        if operation == "parse_import":
            if parse_import is None:
                raise StdioAdapterError(
                    "unsupported_operation",
                    "adapter does not implement parse_import",
                )
            input_dir = _require_input_dir()
            output_dir = _resolve_optional_dir(ENV_OUTPUT_DIR)
            input_handle = meta.get("input_handle")
            if type(input_handle) is not str or not input_handle:
                raise StdioAdapterError(
                    "invalid_input", "meta.input_handle must be a non-empty string"
                )
            try:
                input_path = resolve_confined_path(
                    input_dir, input_handle, label="input_handle"
                )
            except ValueError as exc:
                raise StdioAdapterError("invalid_input", str(exc)) from exc

            staged_sha256 = meta.get("staged_sha256", "")
            if type(staged_sha256) is not str:
                raise StdioAdapterError("invalid_input", "meta.staged_sha256 must be a string")
            raw_size = meta.get("input_size_bytes")
            if raw_size is None:
                input_size_bytes = input_path.stat().st_size if input_path.is_file() else 0
            elif type(raw_size) is not int or raw_size < 0:
                raise StdioAdapterError(
                    "invalid_input", "meta.input_size_bytes must be a non-negative integer"
                )
            else:
                input_size_bytes = raw_size
            mapping = meta.get("mapping", {})
            if not isinstance(mapping, dict):
                raise StdioAdapterError("invalid_input", "meta.mapping must be a JSON object")

            end_record = _read_ndjson_record(in_stream)
            if end_record is None or end_record.get("type") != "end":
                got = None if end_record is None else end_record.get("type")
                raise StdioAdapterError(
                    "invalid_protocol",
                    f"expected 'end' record on stdin for parse_import, got {got!r}",
                )

            ctx = ImportContext(
                format_id=format_id,
                media_type=media_type,
                staged_sha256=staged_sha256,
                input_path=input_path,
                input_handle=input_handle,
                input_size_bytes=input_size_bytes,
                mapping=mapping,
                options=options,
                input_dir=input_dir,
                output_dir=output_dir,
            )

            item_count = 0
            with contextlib.redirect_stdout(err_stream):
                items = parse_import(ctx)
                for item in items:
                    if not isinstance(item, ParsedItem):
                        raise StdioAdapterError(
                            "invalid_output",
                            f"parse_import must yield ParsedItem, got {type(item).__name__}",
                        )
                    item_count += 1
                    if item_count > MAX_PARSED_ITEMS:
                        raise StdioAdapterError(
                            "invalid_output",
                            f"parsed items exceed limit of {MAX_PARSED_ITEMS}",
                        )
                    _write_ndjson_record(
                        out_stream,
                        {"type": "item", "item": item.model_dump(mode="json")},
                    )

            _write_ndjson_record(
                out_stream,
                {"type": "end", "summary": {"item_count": item_count}},
            )
            return 0

        # operation == "render_export"
        if render_export is None:
            raise StdioAdapterError(
                "unsupported_operation",
                "adapter does not implement render_export",
            )
        input_dir = _resolve_optional_dir(ENV_INPUT_DIR)
        output_dir = _resolve_optional_dir(ENV_OUTPUT_DIR)
        raw_classes = meta.get("classes", [])
        if not isinstance(raw_classes, list) or any(type(c) is not str for c in raw_classes):
            raise StdioAdapterError("invalid_input", "meta.classes must be a list of strings")

        stream_ended = False

        def _iter_tasks() -> Iterator[ExportTaskRecord]:
            nonlocal stream_ended
            while True:
                rec = _read_ndjson_record(in_stream)
                if rec is None:
                    raise StdioAdapterError(
                        "invalid_protocol",
                        "unexpected EOF on stdin before 'end' record",
                    )
                rec_type = rec.get("type")
                if rec_type == "end":
                    stream_ended = True
                    return
                if rec_type != "task":
                    raise StdioAdapterError(
                        "invalid_protocol",
                        f"expected 'task' or 'end' record on stdin, got {rec_type!r}",
                    )
                try:
                    task = ExportTaskRecord.model_validate(rec.get("task"))
                except Exception as exc:
                    raise StdioAdapterError(
                        "invalid_input", f"invalid export task record: {exc}"
                    ) from exc
                yield task

        tasks_iter = _iter_tasks()
        ctx_export = ExportContext(
            format_id=format_id,
            media_type=media_type,
            options=options,
            tasks=tasks_iter,
            input_dir=input_dir,
            output_dir=output_dir,
            classes=list(raw_classes),
        )

        paths = _ExportPathRegistry()
        seen_media_task_ids: set[str] = set()
        file_count = 0
        media_ref_count = 0

        with contextlib.redirect_stdout(err_stream):
            outputs = render_export(ctx_export)
            for entry in outputs:
                if isinstance(entry, ExportFile):
                    if file_count + media_ref_count + 1 > MAX_EXPORT_FILES:
                        raise StdioAdapterError(
                            "invalid_output",
                            f"exported entries exceed limit of {MAX_EXPORT_FILES}",
                        )
                    paths.register(entry.path)
                    _emit_export_file(out_stream, entry)
                    file_count += 1
                elif isinstance(entry, ExportMediaRef):
                    if media_ref_count + 1 > MAX_EXPORT_MEDIA_LAYOUT or (
                        file_count + media_ref_count + 1 > MAX_EXPORT_FILES
                    ):
                        raise StdioAdapterError(
                            "invalid_output",
                            f"exported entries exceed limit of {MAX_EXPORT_FILES}",
                        )
                    if entry.task_id in seen_media_task_ids:
                        raise StdioAdapterError(
                            "invalid_output",
                            f"duplicate media_ref task_id: {entry.task_id}",
                        )
                    seen_media_task_ids.add(entry.task_id)
                    paths.register(entry.export_path)
                    _write_ndjson_record(
                        out_stream,
                        {
                            "type": "media_ref",
                            "task_id": entry.task_id,
                            "export_path": entry.export_path,
                        },
                    )
                    media_ref_count += 1
                else:
                    raise StdioAdapterError(
                        "invalid_output",
                        f"render_export must yield ExportFile or ExportMediaRef, "
                        f"got {type(entry).__name__}",
                    )

        # Drain any unconsumed task records so missing 'end' markers are caught.
        if not stream_ended:
            for _ in tasks_iter:
                pass

        _write_ndjson_record(
            out_stream,
            {
                "type": "end",
                "summary": {
                    "file_count": file_count,
                    "media_ref_count": media_ref_count,
                },
            },
        )
        return 0
    except StdioAdapterError as exc:
        safe_message = exc.message[:4096]
        print(f"yoao-format-adapter error [{exc.code}]: {safe_message}", file=err_stream)
        err_stream.flush()
        _write_ndjson_record(
            out_stream,
            {"type": "error", "code": exc.code, "message": safe_message},
        )
        return 1
    except Exception as exc:
        traceback.print_exc(file=err_stream)
        err_stream.flush()
        message = (str(exc) or type(exc).__name__)[:4096]
        _write_ndjson_record(
            out_stream,
            {"type": "error", "code": "adapter_error", "message": message},
        )
        return 1


__all__ = [
    "BUILTIN_FORMAT_GROUPS",
    "BUILTIN_FORMAT_IDS",
    "DEFAULT_FILE_CHUNK_BYTES",
    "ENV_INPUT_DIR",
    "ENV_OUTPUT_DIR",
    "FORMAT_ADAPTER_PROTOCOL",
    "FORMAT_ADAPTER_PROTOCOL_STDIO_V1",
    "MAX_EXPORT_FILES",
    "MAX_EXPORT_MEDIA_LAYOUT",
    "MAX_PARSED_ITEMS",
    "MAX_STDIO_RECORD_BYTES",
    "SUPPORTED_FORMAT_ADAPTER_PROTOCOLS",
    "ExportContext",
    "ExportFile",
    "ExportMediaRef",
    "ExportTaskRecord",
    "FormatAdapterExportSpec",
    "FormatAdapterImportSpec",
    "ImportContext",
    "ParsedAnnotation",
    "ParsedItem",
    "StdioAdapterError",
    "resolve_confined_path",
    "run_stdio_adapter",
]

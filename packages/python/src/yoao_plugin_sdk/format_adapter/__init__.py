from __future__ import annotations

import base64
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, field_validator, model_validator

FORMAT_ADAPTER_PROTOCOL = "yoao-format-adapter/v1"
MAX_EXPORT_FILES = 10_000


def _validate_safe_relative_path(path: str) -> str:
    if type(path) is not str or not path or len(path) > 255:
        raise ValueError("export file path must be 1..255 characters")
    if "\x00" in path or "\\" in path or path.startswith("/") or path.endswith("/"):
        raise ValueError(f"unsafe export file path: {path!r}")
    parts = path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"unsafe export file path: {path!r}")
    return path


class ParsedAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    class_name: StrictStr = Field(min_length=1, max_length=128)
    tool_unit_id: StrictStr = Field(min_length=1, max_length=64)
    geometry: dict[str, Any]
    source_id: StrictStr | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class ParsedItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    media_path: StrictStr = Field(min_length=1, max_length=512)
    width: StrictInt | None = Field(default=None, gt=0)
    height: StrictInt | None = Field(default=None, gt=0)
    losses: list[StrictStr] = Field(default_factory=list)
    warnings: list[dict[str, Any]] = Field(default_factory=list)
    annotations: list[ParsedAnnotation] = Field(default_factory=list)
    mask_objects: dict[str, dict[str, Any]] = Field(default_factory=dict)


class ImportParseResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v1"] = FORMAT_ADAPTER_PROTOCOL
    items: list[ParsedItem] = Field(default_factory=list)


class ExportRenderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-format-adapter/v1"] = FORMAT_ADAPTER_PROTOCOL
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


__all__ = [
    "ExportFile",
    "ExportRenderRequest",
    "ExportRenderResponse",
    "FORMAT_ADAPTER_PROTOCOL",
    "ImportParseResponse",
    "MAX_EXPORT_FILES",
    "ParsedAnnotation",
    "ParsedItem",
]

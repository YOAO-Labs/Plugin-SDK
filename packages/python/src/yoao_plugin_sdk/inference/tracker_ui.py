"""Optional tracker copy for /setup. The host supplies all execution facts."""

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TrackerUi(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    label: str = Field(min_length=1, max_length=80)
    description: str | None = Field(default=None, min_length=1, max_length=300)
    correction_label: str | None = Field(default=None, min_length=1, max_length=80)
    correction_priority: int = Field(default=0, ge=0, le=100)

    @field_validator("label", "description", "correction_label")
    @classmethod
    def printable(cls, value: str | None) -> str | None:
        if value is not None and (not value.isprintable() or value != value.strip()):
            raise ValueError("expected printable text without surrounding whitespace")
        return value


def validate_tracker_ui(
    entries: Mapping[str, TrackerUi | Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build the top-level tracker_ui map without registering any handlers."""
    if not isinstance(entries, Mapping):
        raise ValueError("tracker_ui must be a mapping")
    result = {}
    for key, item in entries.items():
        if (
            not isinstance(key, str)
            or not key
            or len(key) > 80
            or not key.isidentifier()
        ):
            raise ValueError("invalid tracker key")
        result[key] = TrackerUi.model_validate(item).model_dump(exclude_defaults=True)
    return result

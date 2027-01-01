"""Native inference form hints and variant axes for /setup authors."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ParamUi(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    widget: Literal["slider", "switch", "select", "segmented"]
    placement: Literal["primary", "advanced"] = "advanced"
    scope: (
        list[
            Literal["point", "interactive_box", "scribble", "exemplar", "text", "batch"]
        ]
        | None
    ) = Field(default=None, min_length=1)

    def hints(self) -> dict[str, Any]:
        return {
            f"x-ui-{key}": value
            for key, value in self.model_dump(exclude_defaults=True).items()
        }


class VariantOption(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    value: str = Field(min_length=1)
    label: str | None = None
    recommended: bool = False
    note: str | None = None
    tier: str | None = None
    vram_gb: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class VariantAxis(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    key: str = Field(min_length=1)
    title: str = Field(min_length=1)
    description: str | None = None
    variants: list[VariantOption] = Field(min_length=1)

    @field_validator("variants")
    @classmethod
    def distinct_options(cls, variants: list[VariantOption]) -> list[VariantOption]:
        if len({option.value for option in variants}) != len(variants):
            raise ValueError("variant values must be unique within an axis")
        return variants

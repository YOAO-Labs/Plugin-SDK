from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

NOTIFICATION_CHANNEL_PROTOCOL = "yoao-notification-channel/v1"


class DeliveryEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_version: Literal["1.0"] = "1.0"
    event: StrictStr
    delivery_id: StrictStr
    occurred_at: StrictStr
    data: dict[str, Any] = Field(default_factory=dict)


class DeliverRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protocol_version: Literal["yoao-notification-channel/v1"] = NOTIFICATION_CHANNEL_PROTOCOL
    channel_id: StrictStr
    envelope: DeliveryEnvelope
    recipient_address: dict[str, Any]
    locale: StrictStr = "zh-CN"


class DeliverResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["delivered", "retryable", "permanent"]
    provider_message_id: StrictStr | None = None
    reason: StrictStr | None = None
    retry_after_seconds: StrictInt | None = Field(default=None, ge=5, le=3600)

    @model_validator(mode="after")
    def _validate_status_fields(self) -> DeliverResult:
        if self.status == "delivered":
            if self.provider_message_id is not None and not self.provider_message_id.strip():
                raise ValueError("provider_message_id must be non-empty when provided")
            if self.reason is not None:
                raise ValueError("status='delivered' must not set reason")
            if self.retry_after_seconds is not None:
                raise ValueError("status='delivered' must not set retry_after_seconds")
        elif self.status == "retryable":
            if self.reason is None or not self.reason.strip():
                raise ValueError("status='retryable' requires a non-empty reason")
            if self.provider_message_id is not None:
                raise ValueError("status='retryable' must not set provider_message_id")
        else:
            if self.reason is None or not self.reason.strip():
                raise ValueError("status='permanent' requires a non-empty reason")
            if self.provider_message_id is not None:
                raise ValueError("status='permanent' must not set provider_message_id")
            if self.retry_after_seconds is not None:
                raise ValueError("status='permanent' must not set retry_after_seconds")
        return self


__all__ = [
    "NOTIFICATION_CHANNEL_PROTOCOL",
    "DeliverRequest",
    "DeliverResult",
    "DeliveryEnvelope",
]

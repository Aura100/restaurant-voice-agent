import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class WhatsAppSDPSession(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sdp_type: Literal["offer", "answer"]
    sdp: str


class WhatsAppContactProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    username: str | None = None


class WhatsAppContact(BaseModel):
    model_config = ConfigDict(extra="ignore")

    wa_id: str | None = None
    user_id: str | None = None
    parent_user_id: str | None = None
    profile: WhatsAppContactProfile | None = None


class WhatsAppCallEvent(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    event: str  # "connect" | "terminate" | "status"
    from_: str | None = Field(default=None, alias="from")
    to: str | None = None
    from_user_id: str | None = None
    from_parent_user_id: str | None = None
    direction: str | None = None
    timestamp: str | None = None
    session: WhatsAppSDPSession | None = None
    status: list[str] | str | None = None
    duration: int | float | None = None
    start_time: str | int | None = None
    end_time: str | int | None = None
    biz_opaque_callback_data: str | None = None

    def resolved_caller_id(self, contacts: list[WhatsAppContact] | None = None) -> str:
        """Resolve caller phone or Business-Scoped User ID (BSUID)."""
        if self.from_:
            return self.from_
        if contacts:
            first = contacts[0]
            if first.wa_id:
                return first.wa_id
            if first.user_id:
                return first.user_id
        if self.from_user_id:
            return self.from_user_id
        return "unknown"

    def resolved_caller_name(self, contacts: list[WhatsAppContact] | None = None) -> str | None:
        if contacts and contacts[0].profile:
            return contacts[0].profile.name or contacts[0].profile.username
        return None


class WhatsAppIncomingMessage(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: str
    from_: str | None = Field(default=None, alias="from")
    timestamp: str | None = None
    type: str = "text"
    text: dict[str, Any] | None = None

    @property
    def text_body(self) -> str:
        if self.text and isinstance(self.text.get("body"), str):
            return self.text["body"].strip()
        return ""


class WhatsAppWebhookMetadata(BaseModel):
    model_config = ConfigDict(extra="ignore")

    phone_number_id: str = ""
    display_phone_number: str = ""


class WhatsAppChangeValue(BaseModel):
    model_config = ConfigDict(extra="ignore")

    messaging_product: str = "whatsapp"
    metadata: WhatsAppWebhookMetadata = Field(default_factory=WhatsAppWebhookMetadata)
    contacts: list[WhatsAppContact] = Field(default_factory=list)
    calls: list[WhatsAppCallEvent] = Field(default_factory=list)
    messages: list[WhatsAppIncomingMessage] = Field(default_factory=list)
    statuses: list[dict[str, Any]] = Field(default_factory=list)


class WhatsAppChange(BaseModel):
    model_config = ConfigDict(extra="ignore")

    field: str = ""
    value: WhatsAppChangeValue = Field(default_factory=WhatsAppChangeValue)


class WhatsAppEntry(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = ""
    changes: list[WhatsAppChange] = Field(default_factory=list)


class WhatsAppWebhookPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    object: str = "whatsapp_business_account"
    entry: list[WhatsAppEntry] = Field(default_factory=list)


def build_simulated_call_connect_webhook(
    *,
    sdp_offer: str,
    caller_phone: str = "201012345678",
    caller_name: str = "Ahmed",
    call_id: str | None = None,
    phone_number_id: str = "sim_phone_number_id",
) -> dict[str, Any]:
    """Construct an authentic Meta WhatsApp Business Calling API `connect` webhook payload."""
    wacid = call_id or f"wacid.SIM{uuid.uuid4().hex[:18]}"
    now_ts = str(int(time.time()))
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "waba_sim_el_mahrusa",
                "changes": [
                    {
                        "field": "calls",
                        "value": {
                            "messaging_product": "whatsapp",
                            "metadata": {
                                "phone_number_id": phone_number_id,
                                "display_phone_number": "447700900123",
                            },
                            "contacts": [
                                {
                                    "wa_id": caller_phone,
                                    "profile": {"name": caller_name},
                                }
                            ],
                            "calls": [
                                {
                                    "id": wacid,
                                    "from": caller_phone,
                                    "to": "447700900123",
                                    "event": "connect",
                                    "direction": "USER_INITIATED",
                                    "timestamp": now_ts,
                                    "session": {
                                        "sdp_type": "offer",
                                        "sdp": sdp_offer,
                                    },
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }


def build_simulated_call_terminate_webhook(
    *,
    call_id: str,
    caller_phone: str = "201012345678",
    duration_seconds: int = 30,
    phone_number_id: str = "sim_phone_number_id",
) -> dict[str, Any]:
    """Construct an authentic Meta WhatsApp Business Calling API `terminate` webhook payload."""
    end_ts = int(time.time())
    start_ts = max(0, end_ts - duration_seconds)
    return {
        "object": "whatsapp_business_account",
        "entry": [
            {
                "id": "waba_sim_el_mahrusa",
                "changes": [
                    {
                        "field": "calls",
                        "value": {
                            "messaging_product": "whatsapp",
                            "metadata": {
                                "phone_number_id": phone_number_id,
                                "display_phone_number": "447700900123",
                            },
                            "contacts": [{"wa_id": caller_phone}],
                            "calls": [
                                {
                                    "id": call_id,
                                    "from": caller_phone,
                                    "to": "447700900123",
                                    "event": "terminate",
                                    "direction": "USER_INITIATED",
                                    "timestamp": str(end_ts),
                                    "status": ["Completed"],
                                    "start_time": str(start_ts),
                                    "end_time": str(end_ts),
                                    "duration": duration_seconds,
                                }
                            ],
                        },
                    }
                ],
            }
        ],
    }

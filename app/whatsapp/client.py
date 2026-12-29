import logging
import time
from collections import deque
from typing import Any, Protocol

import httpx

from app.core.config import Settings

logger = logging.getLogger(__name__)


class WhatsAppSignalingClient(Protocol):
    is_live: bool

    async def pre_accept_call(
        self, call_id: str, sdp_answer: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]: ...

    async def accept_call(
        self, call_id: str, sdp_answer: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]: ...

    async def reject_call(
        self, call_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]: ...

    async def terminate_call(
        self, call_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]: ...

    async def initiate_call(
        self,
        to: str,
        sdp_offer: str,
        *,
        biz_opaque_callback_data: str | None = None,
        phone_number_id: str | None = None,
    ) -> dict[str, Any]: ...

    async def check_call_permissions(
        self, user_wa_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]: ...

    async def send_text_message(
        self, to: str, body: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]: ...

    def get_recent_actions(self) -> list[dict[str, Any]]: ...


class WhatsAppCloudClient:
    """Async Meta Graph API client for WhatsApp Business Calling API & Messages API."""

    is_live = True

    def __init__(
        self,
        *,
        phone_number_id: str,
        access_token: str,
        graph_api_version: str = "v23.0",
        base_url: str = "https://graph.facebook.com",
        messaging_account_id: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not phone_number_id or not access_token:
            raise ValueError(
                "WHATSAPP_PHONE_NUMBER_ID and WHATSAPP_ACCESS_TOKEN are required for live WhatsAppCloudClient"
            )
        self._phone_number_id = phone_number_id
        self._access_token = access_token
        self._version = graph_api_version.strip("/") or "v23.0"
        self._base_url = base_url.rstrip("/")
        self._messaging_account_id = messaging_account_id
        self._transport = transport
        self._recent_actions: deque[dict[str, Any]] = deque(maxlen=60)

    def _endpoint(self, path_suffix: str, phone_number_id: str | None = None) -> str:
        pid = phone_number_id or self._phone_number_id
        return f"{self._base_url}/{self._version}/{pid}/{path_suffix.lstrip('/')}"

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._access_token}",
            "Content-Type": "application/json",
        }

    def _with_account_id(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._messaging_account_id:
            payload["messaging_account_id"] = self._messaging_account_id
        return payload

    def _record_action(self, action: str, target_id: str, status_code: int, ok: bool) -> None:
        self._recent_actions.append(
            {
                "timestamp": round(time.time(), 3),
                "mode": "live",
                "action": action,
                "target_id": target_id,
                "status_code": status_code,
                "ok": ok,
            }
        )

    def get_recent_actions(self) -> list[dict[str, Any]]:
        return list(self._recent_actions)

    async def _post_calls(
        self,
        action: str,
        payload: dict[str, Any],
        *,
        target_id: str,
        phone_number_id: str | None = None,
    ) -> dict[str, Any]:
        url = self._endpoint("calls", phone_number_id)
        body = self._with_account_id({"messaging_product": "whatsapp", **payload})
        async with httpx.AsyncClient(timeout=15.0, transport=self._transport) as client:
            resp = await client.post(url, headers=self._headers(), json=body)
            self._record_action(action, target_id, resp.status_code, resp.is_success)
            resp.raise_for_status()
            return resp.json()

    async def pre_accept_call(
        self, call_id: str, sdp_answer: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return await self._post_calls(
            "pre_accept",
            {
                "call_id": call_id,
                "action": "pre_accept",
                "session": {"sdp_type": "answer", "sdp": sdp_answer},
            },
            target_id=call_id,
            phone_number_id=phone_number_id,
        )

    async def accept_call(
        self, call_id: str, sdp_answer: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return await self._post_calls(
            "accept",
            {
                "call_id": call_id,
                "action": "accept",
                "session": {"sdp_type": "answer", "sdp": sdp_answer},
            },
            target_id=call_id,
            phone_number_id=phone_number_id,
        )

    async def reject_call(
        self, call_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return await self._post_calls(
            "reject",
            {"call_id": call_id, "action": "reject"},
            target_id=call_id,
            phone_number_id=phone_number_id,
        )

    async def terminate_call(
        self, call_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return await self._post_calls(
            "terminate",
            {"call_id": call_id, "action": "terminate"},
            target_id=call_id,
            phone_number_id=phone_number_id,
        )

    async def initiate_call(
        self,
        to: str,
        sdp_offer: str,
        *,
        biz_opaque_callback_data: str | None = None,
        phone_number_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "to": to,
            "action": "connect",
            "session": {"sdp_type": "offer", "sdp": sdp_offer},
        }
        if biz_opaque_callback_data:
            payload["biz_opaque_callback_data"] = biz_opaque_callback_data[:512]
        return await self._post_calls(
            "connect",
            payload,
            target_id=to,
            phone_number_id=phone_number_id,
        )

    async def check_call_permissions(
        self, user_wa_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        url = self._endpoint("call_permissions", phone_number_id)
        async with httpx.AsyncClient(timeout=12.0, transport=self._transport) as client:
            resp = await client.get(
                url,
                headers=self._headers(),
                params={"user_wa_id": user_wa_id},
            )
            self._record_action("call_permissions", user_wa_id, resp.status_code, resp.is_success)
            resp.raise_for_status()
            return resp.json()

    async def send_text_message(
        self, to: str, body: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        url = self._endpoint("messages", phone_number_id)
        clean_to = to.lstrip("+")
        payload = self._with_account_id(
            {
                "messaging_product": "whatsapp",
                "recipient_type": "individual",
                "to": clean_to,
                "type": "text",
                "text": {"preview_url": False, "body": body},
            }
        )
        async with httpx.AsyncClient(timeout=12.0, transport=self._transport) as client:
            resp = await client.post(url, headers=self._headers(), json=payload)
            self._record_action("send_message", clean_to, resp.status_code, resp.is_success)
            resp.raise_for_status()
            return resp.json()


class DryRunWhatsAppCloudClient:
    """Offline/simulator signaling client used when Meta WABA credentials are not yet configured."""

    is_live = False

    def __init__(self) -> None:
        self._recent_actions: deque[dict[str, Any]] = deque(maxlen=60)

    def _record(self, action: str, target_id: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        entry = {
            "timestamp": round(time.time(), 3),
            "mode": "dry_run",
            "action": action,
            "target_id": target_id,
            "status_code": 200,
            "ok": True,
            **(extra or {}),
        }
        self._recent_actions.append(entry)
        return {"success": True, "dry_run": True, "action": action, "target_id": target_id}

    def get_recent_actions(self) -> list[dict[str, Any]]:
        return list(self._recent_actions)

    async def pre_accept_call(
        self, call_id: str, sdp_answer: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return self._record("pre_accept", call_id, {"sdp_bytes": len(sdp_answer)})

    async def accept_call(
        self, call_id: str, sdp_answer: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return self._record("accept", call_id, {"sdp_bytes": len(sdp_answer)})

    async def reject_call(
        self, call_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return self._record("reject", call_id)

    async def terminate_call(
        self, call_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return self._record("terminate", call_id)

    async def initiate_call(
        self,
        to: str,
        sdp_offer: str,
        *,
        biz_opaque_callback_data: str | None = None,
        phone_number_id: str | None = None,
    ) -> dict[str, Any]:
        res = self._record("connect", to, {"sdp_bytes": len(sdp_offer)})
        res["calls"] = [{"id": f"wacid.DRYRUN_{int(time.time())}"}]
        return res

    async def check_call_permissions(
        self, user_wa_id: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        self._record("call_permissions", user_wa_id)
        return {
            "messaging_product": "whatsapp",
            "permission": {"status": "granted"},
            "dry_run": True,
        }

    async def send_text_message(
        self, to: str, body: str, *, phone_number_id: str | None = None
    ) -> dict[str, Any]:
        return self._record("send_message", to.lstrip("+"), {"body_preview": body[:120]})


def build_whatsapp_client(settings: Settings) -> WhatsAppSignalingClient:
    if settings.whatsapp_live_configured:
        return WhatsAppCloudClient(
            phone_number_id=settings.whatsapp_phone_number_id,
            access_token=settings.whatsapp_access_token,
            graph_api_version=settings.whatsapp_graph_api_version,
            base_url=settings.whatsapp_graph_base_url,
            messaging_account_id=settings.whatsapp_messaging_account_id,
        )
    return DryRunWhatsAppCloudClient()


def format_order_whatsapp_receipt(order: dict[str, Any], language: str = "ar") -> str:
    """Format a customer-friendly WhatsApp text confirmation receipt after a voice order."""
    currency = order.get("currency", "EGP")
    items = order.get("items") or []
    if language.startswith("en"):
        lines = [
            f"El-Mahrusa Grill — Order Confirmed ({order.get('order_number')})",
            f"Type: {order.get('order_type') or 'pickup'}",
        ]
        for it in items:
            sz = f" ({it['size_label']})" if it.get("size_label") else ""
            lines.append(f"- {it['quantity']}x {it['name_en']}{sz}: {it['line_total']} {currency}")
        if order.get("delivery_fee"):
            lines.append(f"Delivery fee: {order['delivery_fee']} {currency}")
        lines.append(f"Total: {order.get('total')} {currency} (Cash on receipt)")
        return "\n".join(lines)

    order_type_ar = "توصيل" if order.get("order_type") == "delivery" else "استلام من المطعم"
    lines = [
        f"مشويات المحروسة — تم تأكيد طلبك ({order.get('order_number')})",
        f"نوع الطلب: {order_type_ar}",
    ]
    for it in items:
        sz = f" ({it['size_label']})" if it.get("size_label") else ""
        lines.append(f"- {it['quantity']}× {it['name_ar']}{sz}: {it['line_total']} {currency}")
    if order.get("delivery_fee"):
        lines.append(f"رسوم التوصيل: {order['delivery_fee']} {currency}")
    lines.append(f"الإجمالي: {order.get('total')} {currency} (الدفع كاش عند الاستلام)")
    return "\n".join(lines)

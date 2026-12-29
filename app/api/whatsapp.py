from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app.core.config import get_settings
from app.whatsapp.call_manager import WhatsAppCallManager
from app.whatsapp.schemas import (
    WhatsAppWebhookPayload,
    build_simulated_call_connect_webhook,
    build_simulated_call_terminate_webhook,
)
from app.whatsapp.security import (
    WebhookVerificationError,
    verify_hub_signature_256,
    verify_webhook_challenge,
)

router = APIRouter(tags=["whatsapp-calling"])


def get_whatsapp_call_manager(request: Request) -> WhatsAppCallManager:
    mgr = getattr(request.app.state, "whatsapp_call_manager", None)
    if mgr is None:
        mgr = WhatsAppCallManager(settings=get_settings())
        request.app.state.whatsapp_call_manager = mgr
    return mgr


class SimulateConnectRequest(BaseModel):
    sdp_offer: str
    caller_phone: str = "201012345678"
    caller_name: str = "Kali WebRTC Caller"
    call_id: str | None = None


class SimulateTerminateRequest(BaseModel):
    call_id: str
    caller_phone: str = "201012345678"
    duration_seconds: int = 20


class SimulateUtteranceRequest(BaseModel):
    text: str


async def _verify_meta_webhook_get(
    hub_mode: str | None,
    hub_verify_token: str | None,
    hub_challenge: str | None,
) -> PlainTextResponse:
    settings = get_settings()
    try:
        challenge = verify_webhook_challenge(
            mode=hub_mode,
            verify_token=hub_verify_token,
            challenge=hub_challenge,
            expected_token=settings.whatsapp_verify_token,
        )
    except WebhookVerificationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return PlainTextResponse(content=challenge, status_code=200)


async def _handle_meta_webhook_post(
    request: Request,
    x_hub_signature_256: str | None,
    manager: WhatsAppCallManager,
) -> dict:
    settings = get_settings()
    raw_body = await request.body()

    if not verify_hub_signature_256(
        app_secret=settings.whatsapp_app_secret,
        raw_body=raw_body,
        signature_header=x_hub_signature_256,
    ):
        raise HTTPException(status_code=401, detail="Invalid X-Hub-Signature-256")

    try:
        payload = WhatsAppWebhookPayload.model_validate_json(raw_body)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Malformed webhook JSON: {exc}") from exc

    processed = await manager.process_webhook_payload(payload)
    return {"status": "ok", "processed": processed}


@router.get("/api/whatsapp/webhook")
async def whatsapp_webhook_verify(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
):
    return await _verify_meta_webhook_get(hub_mode, hub_verify_token, hub_challenge)


@router.get("/webhook/whatsapp", include_in_schema=False)
async def whatsapp_webhook_verify_alias(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
):
    return await _verify_meta_webhook_get(hub_mode, hub_verify_token, hub_challenge)


@router.post("/api/whatsapp/webhook")
async def whatsapp_webhook_receive(
    request: Request,
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    return await _handle_meta_webhook_post(request, x_hub_signature_256, manager)


@router.post("/webhook/whatsapp", include_in_schema=False)
async def whatsapp_webhook_receive_alias(
    request: Request,
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    return await _handle_meta_webhook_post(request, x_hub_signature_256, manager)


@router.get("/api/whatsapp/config")
async def get_whatsapp_config(
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    settings = get_settings()
    return {
        "live_configured": settings.whatsapp_live_configured,
        "signaling_mode": "live" if manager.signaling.is_live else "dry_run",
        "phone_number_id_configured": bool(settings.whatsapp_phone_number_id),
        "access_token_configured": bool(settings.whatsapp_access_token),
        "verify_token_configured": bool(settings.whatsapp_verify_token),
        "app_secret_configured": bool(settings.whatsapp_app_secret),
        "graph_api_version": settings.whatsapp_graph_api_version,
        "webrtc_engine": "aiortc",
        "stun_urls": settings.parsed_stun_urls,
        "send_order_receipt": settings.whatsapp_send_order_receipt,
        "webhook_paths": ["/api/whatsapp/webhook", "/webhook/whatsapp"],
        "active_calls": len(manager.list_calls_snapshot()["active_calls"]),
    }


@router.get("/api/whatsapp/calls")
async def list_whatsapp_calls(
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    return manager.list_calls_snapshot()


@router.get("/api/whatsapp/calls/{call_id}")
async def get_whatsapp_call_detail(
    call_id: str,
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    active = manager.get_active_call(call_id)
    if active is not None:
        order_state = None
        async with active.voice_session._db_lock:
            state = await active.voice_session.agent.get_session_state(active.session_id)
            order_state = state.get("order")
        summary = active.to_summary()
        summary["order"] = order_state
        return summary

    snap = manager.list_calls_snapshot()
    for hist in snap["recent_calls"]:
        if hist["call_id"] == call_id:
            return hist
    raise HTTPException(status_code=404, detail=f"WhatsApp call '{call_id}' not found")


@router.post("/api/whatsapp/calls/{call_id}/terminate")
async def terminate_whatsapp_call(
    call_id: str,
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    return await manager.terminate_call(call_id, reason="api_hangup", notify_meta=True)


@router.post("/api/whatsapp/simulate/connect")
async def simulate_whatsapp_call_connect(
    body: SimulateConnectRequest,
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    """Simulate an incoming Meta WhatsApp Calling API `connect` webhook with a real WebRTC SDP Offer."""
    raw_webhook = build_simulated_call_connect_webhook(
        sdp_offer=body.sdp_offer,
        caller_phone=body.caller_phone,
        caller_name=body.caller_name,
        call_id=body.call_id,
    )
    payload = WhatsAppWebhookPayload.model_validate(raw_webhook)
    results = await manager.process_webhook_payload(payload, force_dry_run_signaling=True)
    if not results:
        raise HTTPException(status_code=500, detail="No call event processed")
    return results[0]


@router.post("/api/whatsapp/simulate/terminate")
async def simulate_whatsapp_call_terminate(
    body: SimulateTerminateRequest,
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    """Simulate an incoming Meta WhatsApp Calling API `terminate` webhook."""
    raw_webhook = build_simulated_call_terminate_webhook(
        call_id=body.call_id,
        caller_phone=body.caller_phone,
        duration_seconds=body.duration_seconds,
    )
    payload = WhatsAppWebhookPayload.model_validate(raw_webhook)
    results = await manager.process_webhook_payload(payload, force_dry_run_signaling=True)
    return results[0] if results else {"call_id": body.call_id, "status": "not_active"}


@router.post("/api/whatsapp/simulate/utterance/{call_id}")
async def simulate_whatsapp_call_utterance(
    call_id: str,
    body: SimulateUtteranceRequest,
    manager: WhatsAppCallManager = Depends(get_whatsapp_call_manager),
):
    """Inject a simulated spoken utterance into an active WebRTC WhatsApp call."""
    active = manager.get_active_call(call_id)
    if active is None:
        raise HTTPException(status_code=404, detail=f"Active WhatsApp call '{call_id}' not found")
    await active.voice_session.simulate_spoken_utterance(body.text, realtime_pacing=False)
    await active.voice_session.wait_for_active_turn()
    async with active.voice_session._db_lock:
        state = await active.voice_session.agent.get_session_state(active.session_id)
    return {
        "call_id": call_id,
        "session_id": active.session_id,
        "transcript": state["transcript"],
        "order": state["order"],
        "webrtc": active.webrtc.stats(),
        "latency_summary": active.voice_session.latency.summary(),
    }

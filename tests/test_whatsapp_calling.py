import json
from typing import Any

import httpx
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.llm import InteractiveDemoLLMClient
from app.api.whatsapp import get_whatsapp_call_manager
from app.core.config import Settings
from app.db.session import create_engine_and_sessionmaker, init_db
from app.menu.loader import load_menu_file, sync_menu_to_db
from app.voice.stt import MockStreamingSTT
from app.voice.tts import MockStreamingTTS
from app.whatsapp.call_manager import WhatsAppCallManager
from app.whatsapp.client import (
    DryRunWhatsAppCloudClient,
    WhatsAppCloudClient,
    format_order_whatsapp_receipt,
)
from app.whatsapp.schemas import WhatsAppCallEvent, WhatsAppContact, WhatsAppContactProfile
from app.whatsapp.security import (
    WebhookVerificationError,
    compute_hub_signature_256,
    verify_hub_signature_256,
    verify_webhook_challenge,
)
from app.whatsapp.webrtc import WhatsAppWebRTCSession
from scripts.cli_whatsapp_sim import run_webrtc_loopback_demo


def test_webhook_challenge_and_hmac_signature_security() -> None:
    challenge = verify_webhook_challenge(
        mode="subscribe",
        verify_token="secret-verify-123",
        challenge="99887766",
        expected_token="secret-verify-123",
    )
    assert challenge == "99887766"

    try:
        verify_webhook_challenge(
            mode="subscribe",
            verify_token="wrong-token",
            challenge="99887766",
            expected_token="secret-verify-123",
        )
        raise AssertionError("Expected WebhookVerificationError")
    except WebhookVerificationError:
        pass

    body = b'{"object":"whatsapp_business_account","entry":[]}'
    sig = compute_hub_signature_256("my-app-secret", body)
    assert sig.startswith("sha256=")
    assert verify_hub_signature_256(
        app_secret="my-app-secret", raw_body=body, signature_header=sig
    )
    assert not verify_hub_signature_256(
        app_secret="my-app-secret", raw_body=body, signature_header="sha256=deadbeef"
    )
    assert not verify_hub_signature_256(
        app_secret="my-app-secret", raw_body=body, signature_header=None
    )


def test_bsuid_caller_resolution_and_bilingual_receipts() -> None:
    # Meta 2026 username/BSUID privacy payload where `from` phone is omitted
    ev = WhatsAppCallEvent(id="wacid.123", event="connect", from_user_id="bsuid_abc_999")
    contacts = [
        WhatsAppContact(
            user_id="bsuid_contact_111",
            profile=WhatsAppContactProfile(username="cairo_foodie"),
        )
    ]
    assert ev.resolved_caller_id(contacts) == "bsuid_contact_111"
    assert ev.resolved_caller_name(contacts) == "cairo_foodie"

    sample_order = {
        "order_number": "ORD-998877",
        "order_type": "delivery",
        "currency": "EGP",
        "delivery_fee": 25.0,
        "total": 255.0,
        "items": [
            {
                "quantity": 2,
                "name_en": "Chicken Shawarma",
                "name_ar": "شاورما فراخ",
                "size_label": "Large / كبير",
                "line_total": 230.0,
            }
        ],
    }
    ar_receipt = format_order_whatsapp_receipt(sample_order, language="ar")
    assert "ORD-998877" in ar_receipt
    assert "شاورما فراخ" in ar_receipt
    assert "255.0" in ar_receipt

    en_receipt = format_order_whatsapp_receipt(sample_order, language="en")
    assert "Order Confirmed (ORD-998877)" in en_receipt
    assert "2x Chicken Shawarma" in en_receipt


async def test_whatsapp_cloud_client_graph_api_requests() -> None:
    captured: list[tuple[str, str, dict[str, Any]]] = []

    async def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test_meta_token"
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        captured.append((request.method, str(request.url), body))
        return httpx.Response(200, json={"success": True})

    client = WhatsAppCloudClient(
        phone_number_id="436666719526789",
        access_token="test_meta_token",
        graph_api_version="v23.0",
        messaging_account_id="acct_123",
        transport=httpx.MockTransport(_mock_handler),
    )

    await client.pre_accept_call("wacid.AAA", "v=0\r\nanswer_sdp")
    await client.accept_call("wacid.AAA", "v=0\r\nanswer_sdp")
    await client.send_text_message("+201012345678", "تم تأكيد طلبك")
    await client.terminate_call("wacid.AAA")
    await client.check_call_permissions("201012345678")

    assert len(captured) == 5
    assert captured[0][1] == "https://graph.facebook.com/v23.0/436666719526789/calls"
    assert captured[0][2]["action"] == "pre_accept"
    assert captured[0][2]["session"]["sdp_type"] == "answer"
    assert captured[0][2]["messaging_account_id"] == "acct_123"

    assert captured[1][2]["action"] == "accept"
    assert captured[2][1] == "https://graph.facebook.com/v23.0/436666719526789/messages"
    assert captured[2][2]["to"] == "201012345678"
    assert captured[3][2]["action"] == "terminate"
    assert "call_permissions?user_wa_id=201012345678" in captured[4][1]


async def test_two_peer_aiortc_opus_webrtc_whatsapp_call_end_to_end() -> None:
    result = await run_webrtc_loopback_demo()
    term = result["term_res"]
    action_names = [a["action"] for a in result["actions"]]

    assert action_names == ["pre_accept", "accept", "send_message"]
    assert term["status"] == "terminated"
    assert term["receipt_sent"] is True
    assert term["webrtc"]["inbound_frames"] > 10
    assert term["webrtc"]["outbound_frames"] > 5
    assert result["caller_rx_pcm_bytes"] > 0
    assert term["latency_summary"]["turn_count"] == 2


async def test_fastapi_whatsapp_webhook_and_simulator_routes(
    api_client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    # Build isolated in-memory session factory for WhatsAppCallManager
    engine, session_factory = create_engine_and_sessionmaker("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    settings = Settings(whatsapp_stun_urls="", whatsapp_ice_gather_timeout_s=0.3)
    menu_cfg = load_menu_file(settings.resolved_menu_path)
    async with session_factory() as s:
        await sync_menu_to_db(s, menu_cfg)

    mgr = WhatsAppCallManager(
        settings=settings,
        session_factory=session_factory,
        signaling_client=DryRunWhatsAppCloudClient(),
        llm_factory=lambda: InteractiveDemoLLMClient(),
        stt_factory=lambda: MockStreamingSTT(),
        tts_factory=lambda: MockStreamingTTS(chunk_delay_ms=1.0),
    )

    # Override manager on the FastAPI app backing api_client
    app = api_client._transport.app  # type: ignore[attr-defined]
    app.dependency_overrides[get_whatsapp_call_manager] = lambda: mgr

    caller_peer = WhatsAppWebRTCSession(
        call_id="api_test_caller",
        on_inbound_pcm=lambda _b: _noop_async(),
        stun_urls=[],
    )

    try:
        # 1. GET webhook verification
        verify_ok = await api_client.get(
            "/api/whatsapp/webhook",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": settings.whatsapp_verify_token,
                "hub.challenge": "challenge_xyz",
            },
        )
        assert verify_ok.status_code == 200
        assert verify_ok.text == "challenge_xyz"

        verify_bad = await api_client.get(
            "/api/whatsapp/webhook",
            params={
                "hub.mode": "subscribe",
                "hub.verify_token": "wrong",
                "hub.challenge": "challenge_xyz",
            },
        )
        assert verify_bad.status_code == 403

        # 2. Simulate incoming WhatsApp WebRTC call connect
        offer_sdp = await caller_peer.create_sdp_offer(ice_gather_timeout_s=0.3)
        conn_res = await api_client.post(
            "/api/whatsapp/simulate/connect",
            json={
                "sdp_offer": offer_sdp,
                "caller_phone": "201099887766",
                "caller_name": "Omar",
            },
        )
        assert conn_res.status_code == 200
        conn_data = conn_res.json()
        assert conn_data["status"] == "accepted"
        assert "m=audio" in conn_data["sdp_answer"]
        call_id = conn_data["call_id"]

        await caller_peer.apply_sdp_answer(conn_data["sdp_answer"])

        # 3. Inject spoken utterance into active WhatsApp call
        utt_res = await api_client.post(
            f"/api/whatsapp/simulate/utterance/{call_id}",
            json={"text": "عندكم ريش ضاني؟"},
        )
        assert utt_res.status_code == 200
        assert any("كفتة" in m.get("content", "") for m in utt_res.json()["transcript"])

        # 4. Inspect active calls
        calls_res = await api_client.get("/api/whatsapp/calls")
        assert calls_res.status_code == 200
        assert calls_res.json()["active_count"] == 1

        # 5. Terminate call
        term_res = await api_client.post(
            "/api/whatsapp/simulate/terminate",
            json={"call_id": call_id, "duration_seconds": 12},
        )
        assert term_res.status_code == 200
        assert term_res.json()["status"] == "terminated"

        # 6. Inbound WhatsApp text message webhook
        msg_webhook = {
            "object": "whatsapp_business_account",
            "entry": [
                {
                    "id": "waba_1",
                    "changes": [
                        {
                            "field": "messages",
                            "value": {
                                "messaging_product": "whatsapp",
                                "metadata": {"phone_number_id": "12345"},
                                "contacts": [{"wa_id": "201055556666"}],
                                "messages": [
                                    {
                                        "id": "wamid.1",
                                        "from": "201055556666",
                                        "type": "text",
                                        "text": {"body": "شاورما فراخ"},
                                    }
                                ],
                            },
                        }
                    ],
                }
            ],
        }
        msg_res = await api_client.post("/api/whatsapp/webhook", json=msg_webhook)
        assert msg_res.status_code == 200
        assert "شاورما" in msg_res.json()["processed"][0]["reply"]
    finally:
        await caller_peer.close()
        await mgr.close_all()
        await engine.dispose()


async def _noop_async() -> None:
    return None

#!/usr/bin/env python3
"""Steps 5–6 CLI Simulator: Meta WhatsApp Calling API Webhook + Real aiortc WebRTC Loopback Call."""

import argparse
import asyncio
import contextlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.llm import LLMResponse, LLMToolCall, ScriptedMockLLMClient, build_llm_client
from app.core.config import Settings, get_settings
from app.db.session import AsyncSessionLocal, create_engine_and_sessionmaker, init_db
from app.menu.loader import load_menu_file, sync_menu_to_db
from app.voice.audio import generate_silence_pcm, synthesize_speech_like_pcm
from app.voice.stt import MockStreamingSTT, build_stt_provider
from app.voice.tts import MockStreamingTTS, build_tts_provider
from app.whatsapp.call_manager import WhatsAppCallManager
from app.whatsapp.client import DryRunWhatsAppCloudClient
from app.whatsapp.schemas import (
    WhatsAppWebhookPayload,
    build_simulated_call_connect_webhook,
    build_simulated_call_terminate_webhook,
)
from app.whatsapp.security import compute_hub_signature_256, verify_hub_signature_256
from app.whatsapp.webrtc import WhatsAppWebRTCSession


async def run_webrtc_loopback_demo() -> dict:
    """End-to-end 2-peer aiortc Opus WebRTC WhatsApp Call + Order Confirmation Receipt test."""
    engine, session_factory = create_engine_and_sessionmaker("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    base_settings = get_settings()
    settings = Settings(
        menu_file_path=base_settings.menu_file_path,
        whatsapp_app_secret="kali-demo-webhook-secret",
        whatsapp_stun_urls="",  # Local host ICE candidates only (works offline!)
        whatsapp_ice_gather_timeout_s=0.4,
        vad_max_silence_ms=340,
    )
    menu_cfg = load_menu_file(settings.resolved_menu_path)
    async with session_factory() as s:
        await sync_menu_to_db(s, menu_cfg)

    scripted_llm = ScriptedMockLLMClient(
        [
            # Turn 1: caller orders 2 large chicken shawarmas over WhatsApp WebRTC audio
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="wa1",
                        name="add_item",
                        arguments={"sku": "chicken_shawarma", "quantity": 2, "size": "كبير"},
                    ),
                    LLMToolCall(
                        id="wa2",
                        name="set_delivery_details",
                        arguments={
                            "order_type": "pickup",
                            "customer_name": "أحمد",
                            "customer_phone": "201012345678",
                        },
                    ),
                ]
            ),
            LLMResponse(
                content="تمام يا أحمد، اتنين شاورما فراخ كبير استلام من المطعم بـ ٢٣٠ جنيه. أأكد الطلب؟"
            ),
            # Turn 2: caller confirms -> order confirmed + WhatsApp text receipt dispatched!
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="wa3",
                        name="confirm_order",
                        arguments={"customer_confirmed": True},
                    )
                ]
            ),
            LLMResponse(content="تم تأكيد طلبك وبعتنالك تفاصيل الطلب في رسالة واتساب. شرفتنا!"),
        ]
    )

    stt_mock = MockStreamingSTT(
        scripted_transcripts=[
            "عايز اتنين شاورما فراخ كبير استلام باسم أحمد",
            "أيوه تمام أكد الطلب",
        ]
    )
    dry_signaling = DryRunWhatsAppCloudClient()

    manager = WhatsAppCallManager(
        settings=settings,
        session_factory=session_factory,
        signaling_client=dry_signaling,
        llm_factory=lambda: scripted_llm,
        stt_factory=lambda: stt_mock,
        tts_factory=lambda: MockStreamingTTS(chunk_delay_ms=2.0),
    )

    caller_rx_pcm_bytes = 0

    async def _on_caller_rx_pcm(pcm: bytes) -> None:
        nonlocal caller_rx_pcm_bytes
        caller_rx_pcm_bytes += len(pcm)

    # Simulate Meta's WhatsApp WebRTC Media Gateway peer
    caller_peer = WhatsAppWebRTCSession(
        call_id="caller_sim_peer",
        on_inbound_pcm=_on_caller_rx_pcm,
        stun_urls=[],
    )

    try:
        print("[1/5] Generating RFC 8866 WebRTC SDP Offer (Opus/48000/2 + SRTP/DTLS)...")
        sdp_offer = await caller_peer.create_sdp_offer(ice_gather_timeout_s=0.4)

        raw_connect_dict = build_simulated_call_connect_webhook(
            sdp_offer=sdp_offer,
            caller_phone="201012345678",
            caller_name="Ahmed (Cairo)",
            call_id="wacid.KALI_LOOPBACK_001",
        )
        raw_bytes = json.dumps(raw_connect_dict).encode("utf-8")
        sig_header = compute_hub_signature_256(settings.whatsapp_app_secret, raw_bytes)
        assert verify_hub_signature_256(
            app_secret=settings.whatsapp_app_secret,
            raw_body=raw_bytes,
            signature_header=sig_header,
        )
        print(f"[2/5] Verified X-Hub-Signature-256 HMAC ({sig_header[:24]}...)")

        connect_payload = WhatsAppWebhookPayload.model_validate_json(raw_bytes)
        connect_res = (await manager.process_webhook_payload(connect_payload))[0]
        call_id = connect_res["call_id"]
        print(
            f"[3/5] Call Accepted! call_id={call_id} | session={connect_res['session_id']} | "
            f"order={connect_res['order_number']}"
        )

        # Complete WebRTC handshake on caller peer
        await caller_peer.apply_sdp_answer(connect_res["sdp_answer"])

        # Wait for WebRTC DTLS/SRTP connection to become connected
        for _ in range(60):
            if caller_peer.connection_state == "connected":
                break
            await asyncio.sleep(0.05)
        print(f"      WebRTC ICE/DTLS State: {caller_peer.connection_state}")

        active_call = manager.get_active_call(call_id)
        assert active_call is not None
        await active_call.voice_session.wait_for_active_turn()

        # Stream Turn 1 spoken audio from caller_peer -> Opus RTP -> agent aiortc -> VAD -> STT -> Agent -> TTS
        print("[4/5] Streaming Turn 1 & Turn 2 spoken utterances over WebRTC Opus RTP...")
        for phrase in [
            "عايز اتنين شاورما فراخ كبير استلام باسم أحمد",
            "أيوه تمام أكد الطلب",
        ]:
            prev_turns = len(active_call.voice_session.latency.turns)
            utter_pcm = synthesize_speech_like_pcm(
                phrase, language="ar", amplitude=5200
            ) + generate_silence_pcm(500)
            caller_peer.enqueue_tts_pcm(utter_pcm)

            # Wait for audio to clock across RTP (20ms/frame) + VAD silence + Agent + TTS
            for _ in range(160):
                if len(active_call.voice_session.latency.turns) > prev_turns:
                    break
                await asyncio.sleep(0.05)
            await active_call.voice_session.wait_for_active_turn()

        # Give caller_peer 250ms to receive trailing TTS Opus frames
        await asyncio.sleep(0.25)

        print("[5/5] Sending Meta `terminate` webhook...")
        term_dict = build_simulated_call_terminate_webhook(
            call_id=call_id,
            caller_phone="201012345678",
            duration_seconds=18,
        )
        term_res = (
            await manager.process_webhook_payload(WhatsAppWebhookPayload.model_validate(term_dict))
        )[0]

        actions = dry_signaling.get_recent_actions()
        print("\n" + "=" * 74)
        print("  WHATSAPP CALLING API + AIORTC WEBRTC SUMMARY")
        print("=" * 74)
        print(f"  Signaling Sequence : {[a['action'] for a in actions]}")
        print(
            f"  Agent WebRTC Stats : inbound_frames={term_res['webrtc']['inbound_frames']}, "
            f"outbound_frames={term_res['webrtc']['outbound_frames']}"
        )
        print(f"  Caller Rx Audio    : {caller_rx_pcm_bytes} bytes decoded from agent Opus stream")
        print(f"  Order Receipt Sent : {term_res['receipt_sent']}")
        print(
            f"  Voice Turns        : {term_res['latency_summary']['turn_count']} "
            f"(P50 E2E: {term_res['latency_summary']['p50_response_first_audio_ms']} ms)"
        )
        print("=" * 74 + "\n")
        return {
            "term_res": term_res,
            "actions": actions,
            "caller_rx_pcm_bytes": caller_rx_pcm_bytes,
        }
    finally:
        await caller_peer.close()
        await manager.close_all()
        await engine.dispose()


async def run_interactive_whatsapp_call() -> None:
    await init_db()
    settings = get_settings()
    local_settings = settings.model_copy(
        update={"whatsapp_stun_urls": "", "whatsapp_ice_gather_timeout_s": 0.4}
    )
    menu_cfg = load_menu_file(local_settings.resolved_menu_path)
    async with AsyncSessionLocal() as s:
        await sync_menu_to_db(s, menu_cfg)

    manager = WhatsAppCallManager(
        settings=local_settings,
        llm_factory=lambda: build_llm_client(local_settings),
        stt_factory=lambda: build_stt_provider(local_settings),
        tts_factory=lambda: build_tts_provider(local_settings),
    )

    caller_rx_frames = 0

    async def _on_rx(_pcm: bytes) -> None:
        nonlocal caller_rx_frames
        caller_rx_frames += 1

    caller_peer = WhatsAppWebRTCSession(
        call_id="kali_interactive_caller",
        on_inbound_pcm=_on_rx,
        stun_urls=[],
    )

    try:
        offer = await caller_peer.create_sdp_offer(ice_gather_timeout_s=0.4)
        webhook = build_simulated_call_connect_webhook(
            sdp_offer=offer,
            caller_phone="201012345678",
            caller_name="Simon (Kali)",
        )
        res = (
            await manager.process_webhook_payload(
                WhatsAppWebhookPayload.model_validate(webhook),
                force_dry_run_signaling=True,
            )
        )[0]
        call_id = res["call_id"]
        await caller_peer.apply_sdp_answer(res["sdp_answer"])
        for _ in range(50):
            if caller_peer.connection_state == "connected":
                break
            await asyncio.sleep(0.05)

        active = manager.get_active_call(call_id)
        assert active is not None
        await active.voice_session.wait_for_active_turn()

        async with active.voice_session._db_lock:
            state = await active.voice_session.agent.get_session_state(active.session_id)
        greeting = state["transcript"][0]["content"]

        print(
            f"\n[WhatsApp Call Connected | {call_id} | WebRTC={caller_peer.connection_state} | "
            f"Order={res['order_number']}]"
        )
        print(f"Agent: {greeting}\n")
        print("Type Arabic/English utterances to send over the WhatsApp call, '/stats' for WebRTC RTP stats, '/quit' to hang up.\n")

        loop = asyncio.get_running_loop()
        while True:
            try:
                line = (await loop.run_in_executor(None, input, "WhatsApp Caller> ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line == "/quit":
                break
            if line == "/stats":
                snap = manager.list_calls_snapshot()
                print(json.dumps(snap, indent=2, ensure_ascii=False))
                continue

            await active.voice_session.simulate_spoken_utterance(line, realtime_pacing=False)
            await active.voice_session.wait_for_active_turn()
            async with active.voice_session._db_lock:
                st = await active.voice_session.agent.get_session_state(active.session_id)
            last_reply = st["transcript"][-1]["content"]
            print(f"Agent: {last_reply}")
            print(
                f"  [WebRTC Opus RTP: agent_out={active.webrtc.outbound_track.frames_sent} frames, "
                f"caller_rx={caller_rx_frames} frames]\n"
            )

        term = await manager.terminate_call(
            call_id, reason="caller_hangup", notify_meta=True, force_dry_run_signaling=True
        )
        print(f"\n[Call Terminated | duration={term['duration_seconds']}s | receipt_sent={term['receipt_sent']}]")
    finally:
        await caller_peer.close()
        await manager.close_all()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Restaurant Voice Agent — Steps 5-6 WhatsApp Calling API & WebRTC Simulator"
    )
    parser.add_argument(
        "--mode",
        choices=["demo", "interactive"],
        default="demo",
        help="demo (automated 2-peer Opus WebRTC call + order confirmation) or interactive",
    )
    args = parser.parse_args()
    with contextlib.suppress(KeyboardInterrupt):
        if args.mode == "interactive":
            asyncio.run(run_interactive_whatsapp_call())
        else:
            asyncio.run(run_webrtc_loopback_demo())


if __name__ == "__main__":
    main()

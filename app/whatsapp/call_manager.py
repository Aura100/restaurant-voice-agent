import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.engine import ConversationAgent
from app.agent.llm import LLMClient, build_llm_client
from app.core.config import Settings, get_settings
from app.db.models import CallLog, utc_now
from app.db.session import AsyncSessionLocal
from app.voice.pipeline import VoiceCallSession
from app.voice.stt import StreamingSTTProvider, build_stt_provider
from app.voice.tts import StreamingTTSProvider, build_tts_provider
from app.voice.vad import VADConfig
from app.whatsapp.client import (
    DryRunWhatsAppCloudClient,
    WhatsAppSignalingClient,
    build_whatsapp_client,
    format_order_whatsapp_receipt,
)
from app.whatsapp.schemas import (
    WhatsAppCallEvent,
    WhatsAppContact,
    WhatsAppIncomingMessage,
    WhatsAppWebhookPayload,
)
from app.whatsapp.webrtc import WhatsAppWebRTCSession

logger = logging.getLogger(__name__)


@dataclass
class ActiveWhatsAppCall:
    call_id: str
    caller_id: str
    caller_name: str | None
    phone_number_id: str
    session_id: str
    order_number: str
    db_session: AsyncSession
    voice_session: VoiceCallSession
    webrtc: WhatsAppWebRTCSession
    started_monotonic_s: float = field(default_factory=time.monotonic)
    started_unix_s: float = field(default_factory=time.time)
    receipt_sent: bool = False
    events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=80))

    def to_summary(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "caller_id": self.caller_id,
            "caller_name": self.caller_name,
            "phone_number_id": self.phone_number_id,
            "session_id": self.session_id,
            "order_number": self.order_number,
            "status": "active",
            "language": self.voice_session.current_language,
            "duration_seconds": round(time.monotonic() - self.started_monotonic_s, 1),
            "receipt_sent": self.receipt_sent,
            "webrtc": self.webrtc.stats(),
            "latency_summary": self.voice_session.latency.summary(),
            "recent_events": list(self.events)[-15:],
        }


class WhatsAppCallManager:
    """Manages active Meta WhatsApp Business Calling API WebRTC calls & text webhook messages."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        signaling_client: WhatsAppSignalingClient | None = None,
        llm_factory: Callable[[], LLMClient] | None = None,
        stt_factory: Callable[[], StreamingSTTProvider] | None = None,
        tts_factory: Callable[[], StreamingTTSProvider] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._session_factory = session_factory or AsyncSessionLocal
        self.signaling: WhatsAppSignalingClient = signaling_client or build_whatsapp_client(
            self.settings
        )
        self._dry_run_signaling = DryRunWhatsAppCloudClient()
        self._llm_factory = llm_factory or (lambda: build_llm_client(self.settings))
        self._stt_factory = stt_factory or (lambda: build_stt_provider(self.settings))
        self._tts_factory = tts_factory or (lambda: build_tts_provider(self.settings))

        self._active_calls: dict[str, ActiveWhatsAppCall] = {}
        self._call_history: deque[dict[str, Any]] = deque(maxlen=40)
        self._text_sessions: dict[str, str] = {}  # caller_wa_id -> CallLog.session_id
        self._lock = asyncio.Lock()

    def _build_vad_config(self) -> VADConfig:
        s = self.settings
        return VADConfig(
            sample_rate=s.voice_sample_rate,
            frame_ms=s.voice_frame_ms,
            speech_rms_threshold=s.vad_speech_rms_threshold,
            barge_in_rms_threshold=s.vad_barge_in_rms_threshold,
            min_speech_ms=s.vad_min_speech_ms,
            barge_in_min_speech_ms=s.vad_barge_in_min_speech_ms,
            max_silence_ms=s.vad_max_silence_ms,
            pre_roll_ms=s.vad_pre_roll_ms,
        )

    async def process_webhook_payload(
        self,
        payload: WhatsAppWebhookPayload,
        *,
        force_dry_run_signaling: bool = False,
    ) -> list[dict[str, Any]]:
        """Process all `calls` and `messages` events inside a Meta Cloud API webhook."""
        results: list[dict[str, Any]] = []
        for entry in payload.entry:
            for change in entry.changes:
                val = change.value
                phone_id = (
                    val.metadata.phone_number_id or self.settings.whatsapp_phone_number_id
                )

                for call_ev in val.calls:
                    res = await self.handle_call_event(
                        call_ev,
                        contacts=val.contacts,
                        phone_number_id=phone_id,
                        force_dry_run_signaling=force_dry_run_signaling,
                    )
                    results.append(res)

                for msg_ev in val.messages:
                    res = await self.handle_incoming_message(
                        msg_ev,
                        contacts=val.contacts,
                        phone_number_id=phone_id,
                        force_dry_run_signaling=force_dry_run_signaling,
                    )
                    results.append(res)
        return results

    async def handle_call_event(
        self,
        call_event: WhatsAppCallEvent,
        *,
        contacts: list[WhatsAppContact] | None = None,
        phone_number_id: str = "",
        force_dry_run_signaling: bool = False,
    ) -> dict[str, Any]:
        ev_name = call_event.event.lower()
        if ev_name == "connect":
            return await self.handle_incoming_connect(
                call_event,
                contacts=contacts,
                phone_number_id=phone_number_id,
                force_dry_run_signaling=force_dry_run_signaling,
            )
        if ev_name == "terminate":
            return await self.terminate_call(
                call_event.id,
                reason="remote_terminate_webhook",
                duration_override=call_event.duration,
                notify_meta=False,
            )
        return {
            "call_id": call_event.id,
            "event": call_event.event,
            "status": "acknowledged",
        }

    async def handle_incoming_connect(
        self,
        call_event: WhatsAppCallEvent,
        *,
        contacts: list[WhatsAppContact] | None = None,
        phone_number_id: str = "",
        force_dry_run_signaling: bool = False,
        stun_urls_override: list[str] | None = None,
    ) -> dict[str, Any]:
        call_id = call_event.id
        async with self._lock:
            if call_id in self._active_calls:
                existing = self._active_calls[call_id]
                return {
                    "call_id": call_id,
                    "status": "already_active",
                    "session_id": existing.session_id,
                    "order_number": existing.order_number,
                }

        if call_event.session is None or not call_event.session.sdp:
            raise ValueError(f"WhatsApp connect event for '{call_id}' is missing session SDP offer")

        caller_id = call_event.resolved_caller_id(contacts)
        caller_name = call_event.resolved_caller_name(contacts)
        sig_client = self._dry_run_signaling if force_dry_run_signaling else self.signaling

        db_session = self._session_factory()
        holder: dict[str, ActiveWhatsAppCall] = {}

        async def _on_voice_event(evt: dict[str, Any]) -> None:
            active = holder.get("call")
            if active is not None:
                active.events.append(evt)
            etype = evt.get("type")
            if etype == "barge_in" and active is not None:
                active.webrtc.flush_outbound_audio()
            elif etype == "agent_reply" and active is not None:
                order = evt.get("order") or {}
                if (
                    order.get("status") == "confirmed"
                    and not active.receipt_sent
                    and self.settings.whatsapp_send_order_receipt
                    and caller_id != "unknown"
                ):
                    active.receipt_sent = True
                    receipt = format_order_whatsapp_receipt(
                        order, language=evt.get("language", "ar")
                    )
                    with contextlib.suppress(Exception):
                        await sig_client.send_text_message(
                            caller_id,
                            receipt,
                            phone_number_id=phone_number_id or None,
                        )

        async def _on_tts_audio(pcm_bytes: bytes) -> None:
            active = holder.get("call")
            if active is not None:
                active.webrtc.enqueue_tts_pcm(pcm_bytes)

        voice_session = VoiceCallSession(
            db_session=db_session,
            llm_client=self._llm_factory(),
            stt_provider=self._stt_factory(),
            tts_provider=self._tts_factory(),
            vad_config=self._build_vad_config(),
            on_event=_on_voice_event,
            on_audio=_on_tts_audio,
            channel="whatsapp_call",
        )

        async def _on_webrtc_state(state: str) -> None:
            if state in ("failed", "closed"):
                await self.terminate_call(
                    call_id,
                    reason=f"webrtc_{state}",
                    notify_meta=False,
                )

        stun_urls = (
            self.settings.parsed_stun_urls
            if stun_urls_override is None
            else stun_urls_override
        )
        webrtc = WhatsAppWebRTCSession(
            call_id=call_id,
            on_inbound_pcm=lambda pcm: voice_session.receive_audio(pcm),  # type: ignore[return-value]
            on_playback_state=voice_session.set_client_playback_state,
            on_connection_state=_on_webrtc_state,
            stun_urls=stun_urls,
            sample_rate=self.settings.voice_sample_rate,
        )

        try:
            # 1. Generate WebRTC SDP Answer with outbound audio track pre-attached
            sdp_answer = await webrtc.accept_sdp_offer(
                call_event.session.sdp,
                ice_gather_timeout_s=self.settings.whatsapp_ice_gather_timeout_s,
            )

            # 2. Pre-accept then Accept via Meta Calling API
            await sig_client.pre_accept_call(
                call_id, sdp_answer, phone_number_id=phone_number_id or None
            )
            await sig_client.accept_call(
                call_id, sdp_answer, phone_number_id=phone_number_id or None
            )

            # 3. Start ConversationAgent + Greeting TTS immediately after 200 OK accept
            started = await voice_session.start(
                caller_phone=caller_id,
                initial_language=self.settings.whatsapp_default_language,
                synthesize_greeting=True,
            )
            assert voice_session.session_id is not None
            assert voice_session.order_number is not None

            active_call = ActiveWhatsAppCall(
                call_id=call_id,
                caller_id=caller_id,
                caller_name=caller_name,
                phone_number_id=phone_number_id,
                session_id=voice_session.session_id,
                order_number=voice_session.order_number,
                db_session=db_session,
                voice_session=voice_session,
                webrtc=webrtc,
            )
            active_call.events.append(started)
            holder["call"] = active_call

            # Stamp WhatsApp call metadata onto CallLog
            async with voice_session._db_lock:
                stmt = select(CallLog).where(CallLog.session_id == voice_session.session_id)
                call_log = (await db_session.execute(stmt)).scalar_one_or_none()
                if call_log is not None:
                    meta = dict(call_log.metadata_json or {})
                    meta["whatsapp_call_id"] = call_id
                    meta["whatsapp_caller_name"] = caller_name
                    meta["whatsapp_phone_number_id"] = phone_number_id
                    call_log.metadata_json = meta
                    await db_session.commit()

            async with self._lock:
                self._active_calls[call_id] = active_call

            return {
                "call_id": call_id,
                "status": "accepted",
                "session_id": active_call.session_id,
                "order_number": active_call.order_number,
                "caller_id": caller_id,
                "caller_name": caller_name,
                "signaling_mode": "live" if sig_client.is_live else "dry_run",
                "sdp_answer": sdp_answer,
            }
        except Exception:
            await webrtc.close()
            await voice_session.close()
            await db_session.close()
            raise

    async def terminate_call(
        self,
        call_id: str,
        *,
        reason: str = "terminated",
        duration_override: int | float | None = None,
        notify_meta: bool = True,
        force_dry_run_signaling: bool = False,
    ) -> dict[str, Any]:
        async with self._lock:
            active = self._active_calls.pop(call_id, None)

        if active is None:
            return {"call_id": call_id, "status": "not_active", "reason": reason}

        sig_client = self._dry_run_signaling if force_dry_run_signaling else self.signaling
        if notify_meta:
            with contextlib.suppress(Exception):
                await sig_client.terminate_call(
                    call_id,
                    phone_number_id=active.phone_number_id or None,
                )

        webrtc_final_stats = active.webrtc.stats()
        await active.webrtc.close()
        await active.voice_session.close()

        elapsed_s = (
            float(duration_override)
            if duration_override is not None
            else round(time.monotonic() - active.started_monotonic_s, 2)
        )

        # Persist call end timestamp, duration, and WebRTC RTP statistics
        with contextlib.suppress(Exception):
            async with active.voice_session._db_lock:
                stmt = select(CallLog).where(CallLog.session_id == active.session_id)
                call_log = (await active.db_session.execute(stmt)).scalar_one_or_none()
                if call_log is not None:
                    call_log.ended_at = utc_now()
                    call_log.duration_seconds = elapsed_s
                    if call_log.status == "active":
                        call_log.status = "completed"
                    meta = dict(call_log.metadata_json or {})
                    meta["whatsapp_terminate_reason"] = reason
                    meta["webrtc_stats"] = webrtc_final_stats
                    meta["voice_metrics"] = active.voice_session.latency.summary()
                    call_log.metadata_json = meta
                    await active.db_session.commit()

        with contextlib.suppress(Exception):
            await active.db_session.close()

        record = {
            "call_id": call_id,
            "session_id": active.session_id,
            "order_number": active.order_number,
            "caller_id": active.caller_id,
            "caller_name": active.caller_name,
            "status": "terminated",
            "reason": reason,
            "duration_seconds": elapsed_s,
            "receipt_sent": active.receipt_sent,
            "webrtc": webrtc_final_stats,
            "latency_summary": active.voice_session.latency.summary(),
        }
        self._call_history.appendleft(record)
        return record

    async def handle_incoming_message(
        self,
        message: WhatsAppIncomingMessage,
        *,
        contacts: list[WhatsAppContact] | None = None,
        phone_number_id: str = "",
        force_dry_run_signaling: bool = False,
    ) -> dict[str, Any]:
        """Handle inbound WhatsApp text messages via the same ConversationAgent."""
        text = message.text_body
        sender = message.from_ or (contacts[0].wa_id if contacts and contacts[0].wa_id else "unknown")
        if not text:
            return {"message_id": message.id, "status": "ignored_non_text"}

        sig_client = self._dry_run_signaling if force_dry_run_signaling else self.signaling
        async with self._session_factory() as db_session:
            agent = ConversationAgent(db_session, self._llm_factory())
            session_id = self._text_sessions.get(sender)
            if session_id is None:
                call_log, _, _ = await agent.start_session(
                    channel="whatsapp_text",
                    caller_phone=sender,
                    initial_language=self.settings.whatsapp_default_language,
                )
                session_id = call_log.session_id
                self._text_sessions[sender] = session_id

            turn = await agent.handle_user_message(session_id, text)
            if turn.call_status in ("completed", "cancelled", "escalated"):
                self._text_sessions.pop(sender, None)

        if sender != "unknown":
            with contextlib.suppress(Exception):
                await sig_client.send_text_message(
                    sender,
                    turn.reply,
                    phone_number_id=phone_number_id or None,
                )

        return {
            "message_id": message.id,
            "session_id": turn.session_id,
            "sender": sender,
            "reply": turn.reply,
            "order_status": turn.order.get("status"),
        }

    def get_active_call(self, call_id: str) -> ActiveWhatsAppCall | None:
        return self._active_calls.get(call_id)

    def list_calls_snapshot(self) -> dict[str, Any]:
        signaling_actions = (
            self.signaling.get_recent_actions()
            + self._dry_run_signaling.get_recent_actions()
        )
        signaling_actions.sort(key=lambda a: a.get("timestamp", 0), reverse=True)
        return {
            "signaling_mode": "live" if self.signaling.is_live else "dry_run",
            "active_count": len(self._active_calls),
            "active_calls": [c.to_summary() for c in self._active_calls.values()],
            "recent_calls": list(self._call_history)[:15],
            "recent_signaling_actions": signaling_actions[:25],
        }

    async def close_all(self) -> None:
        for cid in list(self._active_calls.keys()):
            await self.terminate_call(cid, reason="server_shutdown", notify_meta=False)

import asyncio
import base64
from typing import Any

from fastapi.testclient import TestClient
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.llm import (
    InteractiveDemoLLMClient,
    LLMResponse,
    LLMToolCall,
    ScriptedMockLLMClient,
)
from app.api.chat import get_llm_client
from app.api.voice import get_stt_provider, get_tts_provider
from app.core.config import Settings
from app.db.models import CallLog
from app.db.session import get_db_session
from app.main import create_app
from app.voice.audio import (
    chunk_pcm_frames,
    generate_silence_pcm,
    pcm16_duration_ms,
    pcm16_rms,
    pcm16_to_wav,
    resample_pcm16_mono,
    strip_wav_header_if_present,
    synthesize_speech_like_pcm,
    wav_to_pcm16,
)
from app.voice.pipeline import VoiceCallSession
from app.voice.stt import MockStreamingSTT, resolve_stt_provider_info
from app.voice.tts import (
    MockStreamingTTS,
    resolve_tts_provider_info,
    split_into_speakable_chunks,
)
from app.voice.vad import StreamingVAD, VADConfig, VADEventType
from scripts.cli_voice import run_benchmark


def test_audio_utilities_wav_roundtrip_and_resampling() -> None:
    ar_pcm = synthesize_speech_like_pcm("عايز شاورما فراخ كبير", language="ar", sample_rate=16000)
    assert len(ar_pcm) > 3200
    assert len(ar_pcm) % 2 == 0
    assert pcm16_rms(ar_pcm) > 800.0

    # WAV roundtrip
    wav = pcm16_to_wav(ar_pcm, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    stripped = strip_wav_header_if_present(wav)
    assert stripped == ar_pcm
    decoded = wav_to_pcm16(wav, target_rate=16000)
    assert decoded == ar_pcm

    # Resample 24kHz -> 16kHz preserves approximate duration
    pcm_24k = synthesize_speech_like_pcm("Two chicken shawarmas", language="en", sample_rate=24000)
    dur_24k = pcm16_duration_ms(pcm_24k, sample_rate=24000)
    pcm_16k = resample_pcm16_mono(pcm_24k, src_rate=24000, dst_rate=16000)
    dur_16k = pcm16_duration_ms(pcm_16k, sample_rate=16000)
    assert abs(dur_24k - dur_16k) < 5.0


def test_streaming_vad_utterance_and_barge_in_detection() -> None:
    vad = StreamingVAD(
        VADConfig(
            sample_rate=16000,
            frame_ms=20,
            speech_rms_threshold=400.0,
            barge_in_rms_threshold=600.0,
            min_speech_ms=100,
            barge_in_min_speech_ms=100,
            max_silence_ms=300,
            pre_roll_ms=120,
        )
    )

    leading_silence = generate_silence_pcm(160)
    speech = synthesize_speech_like_pcm("واحد كفتة مشوية نص كيلو", language="ar", amplitude=4800)
    trailing_silence = generate_silence_pcm(380)

    seen_events = []
    for frame in chunk_pcm_frames(leading_silence + speech + trailing_silence, frame_ms=20):
        seen_events.extend(vad.process_audio(frame, agent_speaking=False))

    types = [e.type for e in seen_events]
    assert VADEventType.SPEECH_START in types
    assert VADEventType.SPEECH_END in types
    end_ev = next(e for e in seen_events if e.type == VADEventType.SPEECH_END)
    assert end_ev.utterance_pcm is not None
    # Utterance includes pre-roll + speech + hangover frames
    assert len(end_ev.utterance_pcm) >= len(speech)

    # Now test BARGE_IN while agent_speaking=True
    barge_events = []
    for frame in chunk_pcm_frames(speech, frame_ms=20):
        barge_events.extend(vad.process_audio(frame, agent_speaking=True))
    assert any(e.type == VADEventType.BARGE_IN for e in barge_events)


def test_bilingual_speakable_chunk_splitter_and_provider_fallback() -> None:
    ar_text = (
        "أهلاً بحضرتك في مشويات المحروسة! "
        "عندنا شاورما فراخ عادي بـ ٨٥ جنيه وكبير بـ ١١٥ جنيه، تحب أضيفلك أنهي حجم؟"
    )
    ar_chunks = split_into_speakable_chunks(ar_text, min_chars=18, max_chars=70)
    assert len(ar_chunks) >= 2
    assert "مشويات المحروسة" in ar_chunks[0]

    en_text = "Welcome to El-Mahrusa Grill. Your total is 230 EGP. Should I confirm your order?"
    en_chunks = split_into_speakable_chunks(en_text, min_chars=18, max_chars=60)
    assert len(en_chunks) >= 2

    # Fallback check when old .env specifies soniox/hamsa without keys
    s = Settings(
        stt_provider="soniox",
        stt_api_key="",
        tts_provider="hamsa",
        tts_api_key="",
        voice_auto_mock_fallback=True,
    )
    assert resolve_stt_provider_info(s) == ("mock", True)
    assert resolve_tts_provider_info(s) == ("mock", True)


async def test_voice_pipeline_bilingual_streaming_and_barge_in_latency(
    db_session: AsyncSession,
) -> None:
    scripted_llm = ScriptedMockLLMClient(
        [
            # Turn 1 (Egyptian Arabic): long reply that will be interrupted mid-TTS
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="v1", name="check_menu_item", arguments={"query": "ريش ضاني"})
                ]
            ),
            LLMResponse(
                content=(
                    "للأسف الريش الضاني غير متاحة حالياً يا فندم، "
                    "ولكن متاح عندنا كفتة مشوية ممتازة على الفحم أو شيش طاووق طازة، تحب تطلب إيه؟"
                )
            ),
            # Turn 2 (Barge-In Arabic): interrupts and orders shawarma
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="v2",
                        name="add_item",
                        arguments={"sku": "chicken_shawarma", "quantity": 1, "size": "كبير"},
                    )
                ]
            ),
            LLMResponse(content="تمام يا فندم، ضفت واحد شاورما فراخ كبير بـ ١١٥ جنيه."),
            # Turn 3 (English code-switch): pickup details
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="v3",
                        name="set_delivery_details",
                        arguments={
                            "order_type": "pickup",
                            "customer_name": "Nour",
                            "customer_phone": "01012345678",
                        },
                    )
                ]
            ),
            LLMResponse(content="Pickup set for Nour. Total is 115 EGP. Ready to confirm?"),
        ]
    )

    events: list[dict[str, Any]] = []
    pcm_chunks: list[bytes] = []

    async def on_event(evt: dict[str, Any]) -> None:
        events.append(evt)

    async def on_audio(chunk: bytes) -> None:
        pcm_chunks.append(chunk)

    stt = MockStreamingSTT()
    # 18ms delay per 40ms frame ensures Turn 1 TTS is still streaming when Turn 2 barges in
    tts = MockStreamingTTS(chunk_delay_ms=18.0)

    session = VoiceCallSession(
        db_session=db_session,
        llm_client=scripted_llm,
        stt_provider=stt,
        tts_provider=tts,
        vad_config=VADConfig(max_silence_ms=320),
        on_event=on_event,
        on_audio=on_audio,
    )

    started = await session.start(initial_language="ar", synthesize_greeting=False)
    assert started["language"] == "ar"

    # Turn 1: stream Egyptian Arabic utterance
    await session.simulate_spoken_utterance("عندكم ريش ضاني؟", realtime_pacing=False)
    for _ in range(60):
        if session._tts_streaming_active:
            break
        await asyncio.sleep(0.005)
    assert session.is_agent_speaking

    # Turn 2: caller speaks mid-TTS -> triggers BARGE_IN and places order
    await session.simulate_spoken_utterance("خلاص هات واحد شاورما فراخ كبير", realtime_pacing=False)
    await session.wait_for_active_turn()

    # Turn 3: caller switches to English
    await session.simulate_spoken_utterance(
        "Pickup please, my name is Nour and phone 01012345678",
        realtime_pacing=False,
    )
    await session.wait_for_active_turn()

    summary = session.latency.summary()
    await session.close()

    # Verify progressive partials, barge-in event, bilingual detection, and latency metrics
    event_types = [e["type"] for e in events]
    assert "transcript_partial" in event_types
    assert "barge_in" in event_types
    assert len(pcm_chunks) > 5

    assert summary["turn_count"] == 3
    assert summary["barge_in_count"] >= 1
    assert summary["turns"][0]["language"] == "ar"
    assert summary["turns"][0]["interrupted_by_barge_in"] is True
    assert summary["turns"][2]["language"] == "en"
    assert summary["p50_response_first_audio_ms"] > 0

    # Verify voice metrics persisted in CallLog.metadata_json
    call_log = (
        await db_session.execute(
            select(CallLog).where(CallLog.session_id == started["session_id"])
        )
    ).scalar_one()
    assert call_log.metadata_json["voice_metrics"]["turn_count"] == 3
    assert call_log.metadata_json["voice_metrics"]["barge_in_count"] >= 1


async def test_voice_rest_endpoints(api_client: AsyncClient) -> None:
    # 1. GET /api/voice/config
    cfg_res = await api_client.get("/api/voice/config")
    assert cfg_res.status_code == 200
    cfg = cfg_res.json()
    assert cfg["sample_rate"] == 16000
    assert cfg["audio_format"] == "pcm_s16le"
    assert "ar-EG" in cfg["supported_languages"]

    # 2. POST /api/voice/tts (WAV with TTFB header)
    tts_res = await api_client.post(
        "/api/voice/tts",
        json={"text": "أهلاً بحضرتك في مشويات المحروسة", "language": "ar", "format": "wav"},
    )
    assert tts_res.status_code == 200
    assert tts_res.headers["content-type"] == "audio/wav"
    assert float(tts_res.headers["x-tts-ttfb-ms"]) >= 0.0
    assert tts_res.content[:4] == b"RIFF"

    # 3. POST /api/voice/stt (transcribe WAV)
    b64_wav = base64.b64encode(tts_res.content).decode("ascii")
    stt_res = await api_client.post(
        "/api/voice/stt",
        json={"audio_base64": b64_wav, "format": "wav", "language": "ar"},
    )
    assert stt_res.status_code == 200
    assert stt_res.json()["language"] in {"ar", "en"}
    assert stt_res.json()["stt_ms"] >= 0.0


def test_voice_websocket_e2e(tmp_path) -> None:
    import json

    from app.db.session import create_engine_and_sessionmaker, init_db
    from app.menu.loader import load_menu_file, sync_menu_to_db

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'ws_test.db'}"
    engine, session_factory = create_engine_and_sessionmaker(db_url)

    app = create_app()
    stt_mock = MockStreamingSTT(scripted_transcripts=["عندكم ريش ضاني؟"])
    tts_mock = MockStreamingTTS(chunk_delay_ms=1.0)

    async def _override_db():
        await init_db(engine)
        menu_cfg = load_menu_file(Settings().resolved_menu_path)
        async with session_factory() as sess:
            await sync_menu_to_db(sess, menu_cfg)
            yield sess

    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_llm_client] = lambda: InteractiveDemoLLMClient()
    app.dependency_overrides[get_stt_provider] = lambda: stt_mock
    app.dependency_overrides[get_tts_provider] = lambda: tts_mock

    with TestClient(app) as sync_client:
        with sync_client.websocket_connect("/ws/voice?lang=ar&greeting_tts=false") as ws:
            started = ws.receive_json()
            assert started["type"] == "session_started"
            ws_session_id = started["session_id"]

            # Stream binary 16kHz PCM speech + silence frames
            speech = synthesize_speech_like_pcm("عندكم ريش ضاني؟", language="ar", amplitude=4800)
            silence = generate_silence_pcm(640)
            for frame in chunk_pcm_frames(speech + silence, frame_ms=20):
                ws.send_bytes(frame)

            received_events: list[dict[str, Any]] = []
            received_audio_bytes = 0
            for _ in range(120):
                msg = ws.receive()
                if msg.get("bytes") is not None:
                    received_audio_bytes += len(msg["bytes"])
                elif msg.get("text"):
                    evt = json.loads(msg["text"])
                    received_events.append(evt)
                    if evt.get("type") == "latency":
                        break

            assert any(e["type"] == "transcript_final" for e in received_events)
            reply_evt = next(e for e in received_events if e["type"] == "agent_reply")
            assert "كفتة" in reply_evt["text"]
            assert received_audio_bytes > 0

        # Verify /api/voice/sessions/{id}/metrics endpoint
        metrics_res = sync_client.get(f"/api/voice/sessions/{ws_session_id}/metrics")
        assert metrics_res.status_code == 200
        assert metrics_res.json()["voice_metrics"]["turn_count"] == 1


async def test_cli_voice_benchmark_smoke() -> None:
    summary = await run_benchmark()
    assert summary["turn_count"] == 3
    assert summary["barge_in_count"] >= 1

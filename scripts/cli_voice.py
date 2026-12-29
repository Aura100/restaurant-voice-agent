#!/usr/bin/env python3
"""Step 4 CLI Voice Test Mode & Latency Benchmark (Kali Linux ALSA + Interactive + Benchmark)."""

import argparse
import asyncio
import contextlib
import json
import shutil
import sys
from pathlib import Path

# Allow running directly as `python scripts/cli_voice.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent.llm import LLMResponse, LLMToolCall, ScriptedMockLLMClient, build_llm_client
from app.core.config import get_settings
from app.db.session import AsyncSessionLocal, create_engine_and_sessionmaker, init_db
from app.menu.loader import load_menu_file, sync_menu_to_db
from app.voice.audio import chunk_pcm_frames, wav_to_pcm16
from app.voice.pipeline import VoiceCallSession
from app.voice.stt import MockStreamingSTT, build_stt_provider
from app.voice.tts import MockStreamingTTS, build_tts_provider
from app.voice.vad import VADConfig


class AlsaStreamingSpeaker:
    """Low-latency raw PCM speaker pipe via ALSA `aplay` with instant barge-in kill."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self.available = shutil.which("aplay") is not None
        self._proc: asyncio.subprocess.Process | None = None

    async def write_pcm(self, pcm_bytes: bytes) -> None:
        if not self.available or not pcm_bytes:
            return
        if self._proc is None or self._proc.returncode is not None:
            with contextlib.suppress(Exception):
                self._proc = await asyncio.create_subprocess_exec(
                    "aplay",
                    "-q",
                    "-f",
                    "S16_LE",
                    "-r",
                    str(self.sample_rate),
                    "-c",
                    "1",
                    "-t",
                    "raw",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
        if self._proc is not None and self._proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError, ConnectionResetError, Exception):
                self._proc.stdin.write(pcm_bytes)
                await self._proc.stdin.drain()

    async def flush_barge_in(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(Exception):
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=0.4)
        self._proc = None

    async def close(self) -> None:
        if self._proc is not None and self._proc.stdin is not None:
            with contextlib.suppress(Exception):
                self._proc.stdin.close()
        await self.flush_barge_in()


def _print_latency_summary(summary: dict) -> None:
    print("\n" + "=" * 74)
    print("  VOICE PIPELINE END-TO-END LATENCY SUMMARY")
    print("=" * 74)
    print(
        f"  Turns: {summary['turn_count']} | Barge-Ins: {summary['barge_in_count']} "
        f"(avg stop: {summary['avg_barge_in_stop_ms']} ms)"
    )
    print(
        f"  Avg STT: {summary['avg_stt_ms']} ms | Avg LLM: {summary['avg_llm_ms']} ms | "
        f"Avg TTS TTFB: {summary['avg_tts_ttfb_ms']} ms"
    )
    print(
        f"  E2E First Audio -> Avg: {summary['avg_response_first_audio_ms']} ms | "
        f"P50: {summary['p50_response_first_audio_ms']} ms | "
        f"P95: {summary['p95_response_first_audio_ms']} ms"
    )
    print(
        f"  Avg Mouth-to-Ear (incl. VAD endpointing): {summary['avg_mouth_to_ear_est_ms']} ms"
    )
    print("-" * 74)
    for t in summary.get("turns", []):
        flag = (
            f" [BARGE-IN {t['barge_in_stop_ms']}ms]"
            if t.get("interrupted_by_barge_in")
            else ""
        )
        print(
            f"  Turn #{t['turn_index']} ({t['language']}) | "
            f"STT={t['stt_ms']}ms LLM={t['llm_ms']}ms TTS_TTFB={t['tts_ttfb_ms']}ms "
            f"E2E={t['response_first_audio_ms']}ms{flag}"
        )
    print("=" * 74 + "\n")


async def run_benchmark() -> dict:
    """Automated bilingual (Egyptian Arabic + English) + mid-TTS barge-in benchmark."""
    engine, session_factory = create_engine_and_sessionmaker("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    settings = get_settings()
    menu_cfg = load_menu_file(settings.resolved_menu_path)

    scripted_llm = ScriptedMockLLMClient(
        [
            # Turn 1 (Arabic): unavailable lamb chops -> alternative kofta (long reply interrupted by barge-in!)
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="b1", name="check_menu_item", arguments={"query": "ريش ضاني"})
                ]
            ),
            LLMResponse(
                content=(
                    "للأسف الريش الضاني مش متاحة النهاردة يا فندم، "
                    "بس عندنا كفتة مشوية على الفحم طازة وممتازة، تحب أضيفلك نص كيلو؟"
                )
            ),
            # Turn 2 (Barge-in Arabic): caller interrupts mid-sentence to order large chicken shawarma
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="b2",
                        name="add_item",
                        arguments={"sku": "chicken_shawarma", "quantity": 2, "size": "كبير"},
                    )
                ]
            ),
            LLMResponse(content="تمام يا فندم، ضفت اتنين شاورما فراخ كبير. توصيل ولا استلام؟"),
            # Turn 3 (English code-switch): caller switches to English for pickup details
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="b3",
                        name="set_delivery_details",
                        arguments={
                            "order_type": "pickup",
                            "customer_name": "Karim",
                            "customer_phone": "01011223344",
                        },
                    )
                ]
            ),
            LLMResponse(
                content="Got it, pickup for Karim. Two large chicken shawarmas, total 230 EGP. Should I confirm?"
            ),
        ]
    )

    events_log: list[dict] = []
    audio_bytes_received = 0

    async def on_event(evt: dict) -> None:
        events_log.append(evt)
        etype = evt.get("type")
        if etype == "session_started":
            print(f"[Call Started] {evt['session_id']} | Greeting: {evt['greeting']}")
        elif etype == "transcript_final":
            print(f"\nCaller ({evt['language']}, STT {evt['stt_ms']}ms): {evt['text']}")
        elif etype == "agent_reply":
            print(f"Agent  ({evt['language']}, LLM {evt['llm_ms']}ms): {evt['text']}")
        elif etype == "barge_in":
            print(f"  ⚡ [BARGE-IN] Interrupted Turn #{evt['interrupted_turn_id']} in {evt['stop_latency_ms']} ms!")

    async def on_audio(pcm: bytes) -> None:
        nonlocal audio_bytes_received
        audio_bytes_received += len(pcm)

    async with session_factory() as db_session:
        await sync_menu_to_db(db_session, menu_cfg)
        stt = MockStreamingSTT()
        tts = MockStreamingTTS(chunk_delay_ms=14.0)
        call = VoiceCallSession(
            db_session=db_session,
            llm_client=scripted_llm,
            stt_provider=stt,
            tts_provider=tts,
            vad_config=VADConfig(max_silence_ms=360),
            on_event=on_event,
            on_audio=on_audio,
            channel="cli_benchmark",
        )
        await call.start(initial_language="ar", synthesize_greeting=False)

        # Turn 1: Egyptian Arabic utterance
        await call.simulate_spoken_utterance("عندكم ريش ضاني؟", realtime_pacing=False)
        # Wait briefly until Turn 1 TTS begins streaming, then barge in mid-TTS!
        for _ in range(50):
            if call._tts_streaming_active:
                break
            await asyncio.sleep(0.01)

        # Turn 2: Mid-TTS Barge-In in Egyptian Arabic!
        await call.simulate_spoken_utterance(
            "ثانية واحدة! خليها اتنين شاورما فراخ كبير",
            realtime_pacing=False,
        )
        await call.wait_for_active_turn()

        # Turn 3: Code-switch to English!
        await call.simulate_spoken_utterance(
            "Pickup please, my name is Karim and phone is 01011223344",
            realtime_pacing=False,
        )
        await call.wait_for_active_turn()

        summary = call.latency.summary()
        await call.close()

    await engine.dispose()
    _print_latency_summary(summary)
    print(f"Total streamed TTS PCM audio delivered: {audio_bytes_received} bytes (16kHz s16le)\n")
    return summary


async def run_interactive_or_live(mode: str, lang: str, enable_audio_out: bool) -> None:
    settings = get_settings()
    await init_db()
    menu_cfg = load_menu_file(settings.resolved_menu_path)
    speaker = AlsaStreamingSpeaker(sample_rate=settings.voice_sample_rate) if enable_audio_out else None

    async with AsyncSessionLocal() as db_session:
        await sync_menu_to_db(db_session, menu_cfg)
        llm_client = build_llm_client(settings)
        stt = build_stt_provider(settings)
        tts = build_tts_provider(settings, mock_chunk_delay_ms=10.0)

        async def on_event(evt: dict) -> None:
            etype = evt.get("type")
            if etype == "session_started":
                print(
                    f"\n[Voice Session {evt['session_id']} | Order {evt['order_number']} | "
                    f"LLM={settings.llm_provider} STT={evt['stt_provider']} TTS={evt['tts_provider']}]"
                )
                print(f"Agent: {evt['greeting']}\n")
            elif etype == "transcript_partial":
                print(f"\r  [live stt] {evt['text']}   ", end="", flush=True)
            elif etype == "transcript_final":
                print(f"\rYou ({evt['language']}, STT {evt['stt_ms']}ms): {evt['text']}          ")
            elif etype == "agent_reply":
                tools = [t["name"] for t in evt.get("tool_calls_executed", [])]
                if tools:
                    print(f"  [tools: {', '.join(tools)}]")
                print(f"Agent ({evt['language']}, LLM {evt['llm_ms']}ms): {evt['text']}")
            elif etype == "barge_in":
                if speaker is not None:
                    await speaker.flush_barge_in()
                print(f"\n  ⚡ [BARGE-IN] Flushed agent speech in {evt['stop_latency_ms']} ms!")
            elif etype == "latency":
                t = evt["turn"]
                print(
                    f"  [latency] STT={t['stt_ms']}ms | LLM={t['llm_ms']}ms | "
                    f"TTS_TTFB={t['tts_ttfb_ms']}ms | E2E_1st_Audio={t['response_first_audio_ms']}ms\n"
                )

        async def on_audio(pcm: bytes) -> None:
            if speaker is not None:
                await speaker.write_pcm(pcm)

        call = VoiceCallSession(
            db_session=db_session,
            llm_client=llm_client,
            stt_provider=stt,
            tts_provider=tts,
            on_event=on_event,
            on_audio=on_audio,
            channel=f"cli_{mode}",
        )
        await call.start(initial_language=lang, synthesize_greeting=True)

        if mode == "live":
            if shutil.which("arecord") is None:
                print(
                    "Note: ALSA `arecord` not found (`sudo apt install alsa-utils` on Kali). "
                    "Falling back to interactive voice stream simulator.\n"
                )
                mode = "interactive"
            else:
                await call.wait_for_active_turn()
                print(
                    "Live Microphone Active (16kHz mono S16_LE via `arecord`). "
                    "Speak in Egyptian Arabic or English! Press Ctrl+C to end call.\n"
                )
                rec_proc = await asyncio.create_subprocess_exec(
                    "arecord",
                    "-q",
                    "-f",
                    "S16_LE",
                    "-r",
                    str(settings.voice_sample_rate),
                    "-c",
                    "1",
                    "-t",
                    "raw",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                frame_bytes = int((settings.voice_sample_rate * 20 / 1000) * 2)
                try:
                    assert rec_proc.stdout is not None
                    while True:
                        chunk = await rec_proc.stdout.read(frame_bytes)
                        if not chunk:
                            break
                        await call.receive_audio(chunk)
                except (KeyboardInterrupt, asyncio.CancelledError):
                    pass
                finally:
                    with contextlib.suppress(Exception):
                        rec_proc.terminate()
                        await rec_proc.wait()

        if mode == "interactive":
            await call.wait_for_active_turn()
            print(
                "Commands:\n"
                "  - Type any Arabic/English phrase to stream it as 20ms 16kHz PCM frames through VAD -> STT -> Agent -> TTS\n"
                "  - /barge <phrase>  : Start a reply and interrupt mid-TTS to test barge-in\n"
                "  - /wav <path.wav>  : Stream a real 16-bit/stereo/any-rate WAV file into the voice pipeline\n"
                "  - /metrics         : Show P50/P95 session latency summary\n"
                "  - /order           : Inspect live order JSON\n"
                "  - /quit            : End voice session\n"
            )
            loop = asyncio.get_running_loop()
            while True:
                try:
                    line = (await loop.run_in_executor(None, input, "Speak> ")).strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not line:
                    continue
                if line == "/quit":
                    break
                if line == "/metrics":
                    _print_latency_summary(call.latency.summary())
                    continue
                if line == "/order":
                    assert call.session_id is not None
                    state = await call.agent.get_session_state(call.session_id)
                    print(json.dumps(state["order"], indent=2, ensure_ascii=False))
                    continue
                if line.startswith("/wav "):
                    wav_path = Path(line[5:].strip())
                    if not wav_path.exists():
                        print(f"File not found: {wav_path}")
                        continue
                    pcm = wav_to_pcm16(wav_path.read_bytes(), target_rate=call.sample_rate)
                    for frame in chunk_pcm_frames(pcm, frame_ms=20, sample_rate=call.sample_rate, pad_last=True):
                        await call.receive_audio(frame)
                    await call.flush_utterance()
                    await call.wait_for_active_turn()
                    continue
                if line.startswith("/barge "):
                    interrupt_text = line[7:].strip() or "ثانية واحدة! عندكم كفتة؟"
                    t1 = asyncio.create_task(
                        call.simulate_spoken_utterance("عندكم ريش ضاني؟", realtime_pacing=False)
                    )
                    await t1
                    for _ in range(50):
                        if call._tts_streaming_active:
                            break
                        await asyncio.sleep(0.01)
                    await call.simulate_spoken_utterance(interrupt_text, realtime_pacing=False)
                    await call.wait_for_active_turn()
                    continue

                await call.simulate_spoken_utterance(line, realtime_pacing=False)
                await call.wait_for_active_turn()

        _print_latency_summary(call.latency.summary())
        await call.close()
        if speaker is not None:
            await speaker.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restaurant Voice Agent — Step 4 Streaming Voice CLI & Benchmark"
    )
    parser.add_argument(
        "--mode",
        choices=["interactive", "live", "benchmark"],
        default="interactive",
        help="interactive (simulated 16kHz PCM turns), live (Kali ALSA arecord/aplay mic+speaker), or benchmark",
    )
    parser.add_argument(
        "--lang",
        choices=["ar", "en"],
        default="ar",
        help="Initial call greeting language (default: ar)",
    )
    parser.add_argument(
        "--no-audio-out",
        action="store_true",
        help="Disable ALSA `aplay` speaker output",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    if args.mode == "benchmark":
        await run_benchmark()
    else:
        await run_interactive_or_live(
            mode=args.mode,
            lang=args.lang,
            enable_audio_out=not args.no_audio_out,
        )


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(main())

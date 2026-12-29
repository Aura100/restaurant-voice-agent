# Restaurant Voice Agent on WhatsApp (Steps 1–4)

Python (FastAPI + SQLAlchemy + OpenAI/Gemini tool calling + Streaming Voice Pipeline) implementation for Steps 1–4 of the Restaurant Voice Agent build plan.

## Project Structure

- `app/core/config.py`: Pydantic settings loaded from `.env`
- `app/db/`: SQLAlchemy async models (`Restaurant`, `MenuCategory`, `MenuItem`, `CallLog`, `Order`, `OrderItem`, `EscalationRequest`) & session factory
- `app/menu/`: JSON menu loader, DB sync, Arabic/English search & normalization, size/option/delivery-zone resolvers
- `app/agent/`: System prompt builder, DB-enforced order & escalation tools, OpenAI/Gemini/Mock LLM clients, `ConversationAgent` loop
- `app/voice/`: **Step 4** streaming voice pipeline (`16kHz pcm_s16le`):
  - `audio.py`: PCM framing, RMS/ZCR signal processing, WAV codecs, resampler, voice-cadence generator
  - `vad.py`: `StreamingVAD` with onset hysteresis, pre-roll ring buffer, silence hangover endpointing, and mid-TTS **barge-in** detection
  - `stt.py`: Streaming Speech-to-Text (`SonioxStreamingSTT` WebSocket, `HamsaStreamingSTT` S4, `OpenAIStreamingSTT`, and offline `MockStreamingSTT` with live partials)
  - `tts.py`: Streaming Text-to-Speech (`HamsaStreamingTTS` native Cairo `egy` + English, `ElevenLabsStreamingTTS` Flash v2.5, `OpenAIStreamingTTS`, and offline `MockStreamingTTS`) with bilingual sentence/clause chunking
  - `latency.py`: Per-turn (`TurnTimer`) & session P50/P95 (`SessionLatencyTracker`) latency measurement (`STT`, `LLM`, `TTS TTFB`, `E2E First Audio`, `Mouth-to-Ear`, `Barge-In Stop`)
  - `pipeline.py`: Full-duplex `VoiceCallSession` orchestrator
- `app/api/`: FastAPI routers for `/api/menu`, `/api/chat`, `/api/orders`, `/api/voice/*`, and full-duplex WebSocket `/ws/voice`
- `app/static/`: Browser Voice & Text Simulator Studio (Web Audio 16kHz mic streaming, gapless PCM playback, `<5ms` barge-in audio flush, live latency telemetry)
- `scripts/cli_voice.py`: CLI Voice Test Mode (Kali Linux ALSA `arecord`/`aplay` live mic+speaker mode, interactive WAV/PCM streaming mode, and automated bilingual + barge-in latency benchmark)
- `scripts/cli_chat.py`: Interactive terminal text simulator (`--voice` delegates to voice mode)
- `scripts/kali_sync.sh`: Continuous Git auto-sync watcher for Kali Linux
- `tests/`: Automated unit, guardrail, dialogue, API, and streaming voice/barge-in/latency tests

## Quick Start (Kali Linux / Ubuntu)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp -n .env.example .env
```

### Run Automated Tests

```bash
pytest -v
```

### Run Browser Voice & Text Studio

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000`:
- Click **Start Voice Call (Mic)** to stream live 16kHz microphone audio over `/ws/voice` (works out-of-the-box offline using Browser Speech fallback when `STT_PROVIDER=mock`/`TTS_PROVIDER=mock`, or 100% server-side streaming when `soniox` / `hamsa` / `elevenlabs` / `openai` keys are configured in `.env`).
- Click **Stream Spoken Turn** or **⚡ Test Mid-Speech Barge-In** to stream 20ms 16kHz PCM frames through `StreamingVAD` → `STT` → `LLM` → `TTS` and inspect per-stage latency in the **Voice & Latency** tab.

### Run CLI Voice Test Mode (Kali Linux)

```bash
# 1. Automated bilingual (Egyptian Arabic + English) + barge-in latency benchmark:
python scripts/cli_voice.py --mode benchmark

# 2. Interactive CLI voice stream simulator (supports /barge, /wav <file.wav>, /metrics, /order):
python scripts/cli_voice.py --mode interactive

# 3. Live Kali Linux microphone + speaker call via ALSA (arecord / aplay):
python scripts/cli_voice.py --mode live --lang ar
```

## Notes for Step 5 (WhatsApp Calling API & Number KYC)

- **UK (+44) Number KYC Note**: On providers like Twilio, UK *local/national* numbers require a UK address and proof of UK address, whereas UK *mobile* or *toll-free* numbers accept a valid address anywhere in the world with proof of identity (passport/ID). Confirm SMS/voice OTP delivery for Meta Cloud API registration before purchasing.
- **Voice Providers**: Set `STT_PROVIDER=soniox` (or `hamsa` / `openai`) with `STT_API_KEY`, and `TTS_PROVIDER=hamsa` (native Cairo `Mariam`/`Samir` voices) or `elevenlabs` (`eleven_flash_v2_5`) or `openai` with `TTS_API_KEY` in `.env`.

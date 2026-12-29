# Restaurant Voice Agent on WhatsApp (Steps 1–6)

Python (FastAPI + SQLAlchemy + OpenAI/Gemini tool calling + Streaming Voice Pipeline + Meta WhatsApp Business Calling API & `aiortc` WebRTC Bridge) implementation for Steps 1–6 of the Restaurant Voice Agent build plan.

## Project Structure

- `app/core/config.py`: Pydantic settings loaded from `.env`
- `app/db/`: SQLAlchemy async models (`Restaurant`, `MenuCategory`, `MenuItem`, `CallLog`, `Order`, `OrderItem`, `EscalationRequest`) & session factory
- `app/menu/`: JSON menu loader, DB sync, Arabic/English search & normalization, size/option/delivery-zone resolvers
- `app/agent/`: System prompt builder, DB-enforced order & escalation tools, OpenAI/Gemini/Mock LLM clients, `ConversationAgent` loop
- `app/voice/`: **Step 4** streaming voice pipeline (`16kHz pcm_s16le`):
  - `audio.py`, `vad.py`, `stt.py`, `tts.py`, `latency.py`, `pipeline.py` (`VoiceCallSession`)
- `app/whatsapp/`: **Steps 5–6** Meta WhatsApp Cloud API & WebRTC Audio Bridge:
  - `security.py`: Meta webhook `GET` challenge handshake & `X-Hub-Signature-256` HMAC-SHA256 verification
  - `schemas.py`: Meta `whatsapp_business_account` `calls` (`connect`, `terminate`, `status`, BSUID fallback) & `messages` Pydantic models + simulated webhook builders
  - `client.py`: Async Meta Graph API v23.0 client (`pre_accept`, `accept`, `reject`, `terminate`, `connect`, `call_permissions`, `messages`) + offline `DryRunWhatsAppCloudClient` + bilingual WhatsApp order confirmation receipt formatter
  - `webrtc.py`: `aiortc` WebRTC peer connection bridging 48 kHz Opus SRTP/DTLS ↔ 16 kHz mono PCM (`AgentOutboundAudioTrack` with 20 ms RTP pacing, continuous keepalive, and instant barge-in queue flush)
  - `call_manager.py`: Concurrent `WhatsAppCallManager` connecting Meta Calling API webhooks, WebRTC audio streams, `VoiceCallSession`, and automatic post-call WhatsApp text order receipts
- `app/api/`: FastAPI routers for `/api/menu`, `/api/chat`, `/api/orders`, `/api/voice/*`, `/ws/voice`, and `/api/whatsapp/*` (`/webhook/whatsapp`)
- `app/static/`: Browser Softphone, Voice & Order Studio (includes real Browser `RTCPeerConnection` ↔ `aiortc` **WhatsApp WebRTC Call** softphone + **WhatsApp Calls** signaling inspector tab)
- `scripts/cli_whatsapp_sim.py`: CLI 2-peer `aiortc` Opus WebRTC WhatsApp Call + signed webhook demo & interactive terminal WhatsApp caller
- `scripts/cli_voice.py`: CLI Voice Test Mode (Kali ALSA `arecord`/`aplay`, interactive PCM/WAV streamer, and latency benchmark)
- `scripts/kali_sync.sh`: Continuous Git auto-sync watcher for Kali Linux
- `tests/`: Automated unit, guardrail, dialogue, streaming voice/barge-in, and 2-peer WebRTC WhatsApp calling tests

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

### Test WhatsApp Calling API & Real `aiortc` WebRTC Bridge (Kali CLI)

```bash
# 1. Automated 2-peer Opus WebRTC WhatsApp call + order confirmation receipt demo:
python scripts/cli_whatsapp_sim.py --mode demo

# 2. Interactive WhatsApp WebRTC call in your terminal:
python scripts/cli_whatsapp_sim.py --mode interactive
```

### Run Browser WhatsApp Softphone & Voice Studio

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000`:
- Click **WhatsApp WebRTC Call** to establish a real WebRTC Opus SRTP call from your browser into `WhatsAppCallManager` (`pre_accept` → `accept` → `aiortc` → `VoiceCallSession`), and inspect RTP frame counts & Graph API actions in the **WhatsApp Calls** tab.
- Click **WS Mic Call** or **Stream Spoken Turn** / **⚡ Test Mid-Speech Barge-In** to test the direct 16 kHz WebSocket voice pipeline and inspect P50/P95 metrics in **Voice & Latency**.

### Connecting a Live Meta WhatsApp Business Number

1. In `.env`, set `WHATSAPP_PHONE_NUMBER_ID`, `WHATSAPP_ACCESS_TOKEN`, `WHATSAPP_VERIFY_TOKEN`, and `WHATSAPP_APP_SECRET`.
2. Expose port `8000` over HTTPS (e.g., Cloudflare Tunnel / ngrok / VPS) and set your Meta App Webhook URL to `https://<your-domain>/api/whatsapp/webhook`, subscribed to `calls` (and `messages`).
3. **UK (+44) Number KYC Note**: UK *mobile* or *toll-free* numbers accept a valid non-UK address + passport/ID (unlike UK *local* numbers which require UK address proof). Verify Meta Cloud API OTP compatibility before purchasing.

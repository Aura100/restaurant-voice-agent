# Restaurant Voice Agent on WhatsApp (Steps 1–3)

Python (FastAPI + SQLAlchemy + OpenAI/Gemini tool calling) implementation for Steps 1–3 of the Restaurant Voice Agent build plan.

## Project Structure

- `app/core/config.py`: Pydantic settings loaded from `.env`
- `app/db/`: SQLAlchemy async models (`Restaurant`, `MenuCategory`, `MenuItem`, `CallLog`, `Order`, `OrderItem`, `EscalationRequest`) & session factory
- `app/menu/`: JSON menu loader, DB sync, Arabic/English search & normalization, size/option/delivery-zone resolvers
- `app/agent/`: System prompt builder, DB-enforced order & escalation tools, OpenAI/Gemini/Mock LLM clients, `ConversationAgent` loop
- `app/api/`: FastAPI routers for `/api/menu`, `/api/chat`, `/api/orders`, `/api/call-logs`, `/api/escalations`
- `app/voice/`, `app/whatsapp/`, `app/kitchen/`: Scaffolds for Steps 4–7
- `data/sample_menu.json`: Bilingual (Egyptian Arabic & English) sample restaurant menu
- `scripts/cli_chat.py`: Interactive terminal conversation simulator
- `tests/`: Automated unit, guardrail, dialogue, and API tests

## Quick Start

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
cp .env.example .env
```

### Run Automated Tests

```bash
pytest -v
```

### Run Interactive CLI Simulator

Set `LLM_PROVIDER=openai` (with `OPENAI_API_KEY`) or `LLM_PROVIDER=gemini` (with `GEMINI_API_KEY`) in `.env` for live AI conversation, or leave `LLM_PROVIDER=mock` for offline menu-lookup testing:

```bash
python scripts/cli_chat.py
```

### Run FastAPI Server

```bash
uvicorn app.main:app --reload --port 8000
```

Then open Swagger UI at `http://localhost:8000/docs`.

## Notes for Steps 4–5 (Provider & Number Research)

- **UK (+44) Number KYC Note**: On providers like Twilio, UK *local/national* numbers require a UK address and proof of UK address, whereas UK *mobile* or *toll-free* numbers accept a valid address anywhere in the world with proof of identity (passport/ID). Confirm SMS/voice OTP delivery for Meta Cloud API registration before purchasing.
- **Egyptian Arabic STT/TTS**: For sub-second latency with Egyptian dialect (`ar-EG`) and English code-switching, evaluate **Soniox** or **Speechmatics** or **Hamsa** for streaming STT, and **Hamsa TTS** (native Cairo voices) or **SILMA TTS v2** / **ElevenLabs Flash** for streaming TTS.

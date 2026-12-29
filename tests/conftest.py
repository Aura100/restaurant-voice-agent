from collections.abc import AsyncGenerator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.chat import get_llm_client
from app.api.voice import get_stt_provider, get_tts_provider
from app.core.config import get_settings
from app.db.session import create_engine_and_sessionmaker, get_db_session, init_db
from app.main import create_app
from app.menu.loader import load_menu_file, sync_menu_to_db
from app.voice.stt import MockStreamingSTT
from app.voice.tts import MockStreamingTTS


@pytest.fixture
async def db_session() -> AsyncGenerator[AsyncSession, None]:
    engine, session_factory = create_engine_and_sessionmaker("sqlite+aiosqlite:///:memory:")
    await init_db(engine)
    menu_cfg = load_menu_file(get_settings().resolved_menu_path)
    async with session_factory() as session:
        await sync_menu_to_db(session, menu_cfg)
        yield session
    await engine.dispose()


@pytest.fixture
async def api_client(db_session: AsyncSession) -> AsyncGenerator[AsyncClient, None]:
    app = create_app()

    async def _override_db() -> AsyncGenerator[AsyncSession, None]:
        yield db_session

    app.dependency_overrides[get_db_session] = _override_db
    # Ensure tests don't require external LLM or STT/TTS keys by default
    from app.agent.llm import InteractiveDemoLLMClient

    stt_mock = MockStreamingSTT()
    tts_mock = MockStreamingTTS(chunk_delay_ms=1.0)
    app.dependency_overrides[get_llm_client] = lambda: InteractiveDemoLLMClient()
    app.dependency_overrides[get_stt_provider] = lambda: stt_mock
    app.dependency_overrides[get_tts_provider] = lambda: tts_mock

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client

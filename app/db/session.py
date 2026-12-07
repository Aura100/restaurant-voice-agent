from collections.abc import AsyncGenerator
from pathlib import Path

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.db.models import Base


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    if database_url.startswith("sqlite"):
        # Extract path after sqlite+aiosqlite:///
        parts = database_url.split("///", maxsplit=1)
        if len(parts) == 2 and parts[1] != ":memory:":
            db_path = Path(parts[1])
            db_path.parent.mkdir(parents=True, exist_ok=True)


def create_engine_and_sessionmaker(
    database_url: str | None = None,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    url = database_url or get_settings().database_url
    _ensure_sqlite_parent_dir(url)
    engine = create_async_engine(url, echo=False, future=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, session_factory


engine, AsyncSessionLocal = create_engine_and_sessionmaker()


async def init_db(target_engine: AsyncEngine | None = None) -> None:
    eng = target_engine or engine
    async with eng.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session

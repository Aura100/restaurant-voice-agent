import io
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.api.chat import router as chat_router
from app.api.menu import router as menu_router
from app.api.orders import router as orders_router
from app.core.config import get_settings
from app.db.session import AsyncSessionLocal, init_db
from app.menu.loader import load_menu_file, sync_menu_to_db

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"

_ZIP_EXCLUDE_PARTS = {
    ".venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "restaurant_voice_agent.egg-info",
}
_ZIP_EXCLUDE_FILES = {".env"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    await init_db()
    if settings.resolved_menu_path.exists():
        menu_cfg = load_menu_file(settings.resolved_menu_path)
        async with AsyncSessionLocal() as session:
            await sync_menu_to_db(session, menu_cfg)
    yield


def _build_project_zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(PROJECT_ROOT.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(PROJECT_ROOT)
            if any(part in _ZIP_EXCLUDE_PARTS for part in rel.parts):
                continue
            if rel.name in _ZIP_EXCLUDE_FILES or rel.suffix in {".db", ".sqlite", ".pyc", ".log"}:
                continue
            zf.write(path, arcname=str(Path("restaurant-voice-agent") / rel))
    buf.seek(0)
    return buf.read()


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="Restaurant WhatsApp Voice Agent",
        version="0.1.0",
        description="Steps 1-3: Core backend, bilingual menu module, and text-only ordering agent.",
        lifespan=lifespan,
    )
    application.include_router(menu_router)
    application.include_router(chat_router)
    application.include_router(orders_router)

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/download/project.zip")
    async def download_project_zip():
        data = _build_project_zip_bytes()
        return StreamingResponse(
            io.BytesIO(data),
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="restaurant-voice-agent.zip"'},
        )

    @application.get("/health")
    async def health():
        return {
            "status": "ok",
            "env": settings.app_env,
            "llm_provider": settings.llm_provider,
        }

    return application


app = create_app()

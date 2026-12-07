from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App & Database
    app_env: Literal["development", "staging", "production"] = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    database_url: str = "sqlite+aiosqlite:///./data/restaurant_agent.db"
    menu_file_path: str = "data/sample_menu.json"

    # LLM Provider (Step 3)
    llm_provider: Literal["openai", "gemini", "mock"] = "mock"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    # Voice Pipeline (Step 4 placeholders)
    stt_provider: str = "soniox"
    stt_api_key: str = ""
    tts_provider: str = "hamsa"
    tts_api_key: str = ""

    # WhatsApp Business Calling API (Steps 5-6 placeholders)
    whatsapp_phone_number_id: str = ""
    whatsapp_access_token: str = ""
    whatsapp_verify_token: str = ""
    whatsapp_app_secret: str = ""

    # Kitchen Output (Step 7 placeholders)
    kitchen_mode: Literal["dashboard", "whatsapp", "both"] = "dashboard"
    kitchen_whatsapp_number: str = ""

    @property
    def resolved_menu_path(self) -> Path:
        return Path(self.menu_file_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()

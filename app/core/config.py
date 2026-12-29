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

    # Voice Pipeline (Step 4: Streaming STT, TTS & VAD/Barge-In)
    stt_provider: Literal["soniox", "hamsa", "openai", "mock"] = "mock"
    stt_api_key: str = ""
    stt_model: str = ""
    soniox_ws_url: str = "wss://stt-rt.soniox.com/transcribe-websocket"

    tts_provider: Literal["hamsa", "elevenlabs", "openai", "mock"] = "mock"
    tts_api_key: str = ""
    tts_model: str = ""
    tts_voice_ar: str = "Mariam"
    tts_voice_en: str = "Emma"
    elevenlabs_voice_id_ar: str = "JBFqnCBsd6RMkjVDRZzb"
    elevenlabs_voice_id_en: str = "JBFqnCBsd6RMkjVDRZzb"
    openai_tts_voice: str = "alloy"

    voice_sample_rate: int = 16000
    voice_frame_ms: int = 20
    vad_speech_rms_threshold: float = 450.0
    vad_barge_in_rms_threshold: float = 650.0
    vad_min_speech_ms: int = 120
    vad_barge_in_min_speech_ms: int = 120
    vad_max_silence_ms: int = 560
    vad_pre_roll_ms: int = 200
    voice_auto_mock_fallback: bool = True

    # WhatsApp Business Calling API & WebRTC Bridge (Steps 5-6)
    whatsapp_phone_number_id: str = ""
    whatsapp_access_token: str = ""
    whatsapp_verify_token: str = "el-mahrusa-verify-token"
    whatsapp_app_secret: str = ""
    whatsapp_graph_api_version: str = "v23.0"
    whatsapp_graph_base_url: str = "https://graph.facebook.com"
    whatsapp_messaging_account_id: str = ""
    whatsapp_default_language: Literal["ar", "en"] = "ar"
    whatsapp_stun_urls: str = "stun:stun.l.google.com:19302"
    whatsapp_ice_gather_timeout_s: float = 1.5
    whatsapp_send_order_receipt: bool = True

    @property
    def parsed_stun_urls(self) -> list[str]:
        return [u.strip() for u in self.whatsapp_stun_urls.split(",") if u.strip()]

    @property
    def whatsapp_live_configured(self) -> bool:
        return bool(self.whatsapp_phone_number_id and self.whatsapp_access_token)

    # Kitchen Output (Step 7 placeholders)
    kitchen_mode: Literal["dashboard", "whatsapp", "both"] = "dashboard"
    kitchen_whatsapp_number: str = ""

    @property
    def resolved_menu_path(self) -> Path:
        return Path(self.menu_file_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()

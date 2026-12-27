"""Environment settings. Strategy numbers are NOT here: they live in src/core/rules.py."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    polygon_api_key: str = ""
    fmp_api_key: str = ""
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # FMP client budget guard
    fmp_daily_call_budget: int = 500
    fmp_budget_warn_threshold_pct: float = 0.8
    fmp_enforce_daily_budget: bool = True
    fmp_health_check_endpoints: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()

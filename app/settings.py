"""Configuration from environment variables (or a local .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Which model adapter answers: "fake" (canned stream, step 1) or "openai" (step 2).
    model_provider: str = "fake"

    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"

    # Session store: Redis URL (ElastiCache on AWS). Empty = in-memory, for local runs only.
    redis_url: str = ""
    session_ttl_seconds: int = 30 * 60
    session_max_turns: int = 10

    # Comma-separated browser origins allowed to call the service.
    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

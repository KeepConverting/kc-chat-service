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

    # Manuals: Postgres + pgvector (private RDS on AWS). Empty = in-memory, for local runs only.
    database_url: str = ""
    # "fake" (deterministic vectors, no key) or "openai". Questions and passages must use the same model.
    embedding_provider: str = "fake"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    # Comma-separated keys allowed to call the /documents endpoints (sent as X-Api-Key).
    ingest_api_keys: str = ""

    @property
    def ingest_api_key_list(self) -> list[str]:
        return [k.strip() for k in self.ingest_api_keys.split(",") if k.strip()]

    # DEBUG shows the debug log lines; INFO (default) hides them.
    log_level: str = "INFO"

    # Comma-separated browser origins allowed to call the service.
    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

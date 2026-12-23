from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    claude_model: str = "claude-opus-5-6"
    rag_effort: str = "low"
    database_url: str = "sqlite:///./rag.db"
    redis_url: str = ""
    rag_top_k: int = 5
    chunk_size: int = 900       # characters
    chunk_overlap: int = 150    # characters
    cache_ttl_s: int = 3600


@lru_cache
def get_settings() -> Settings:
    return Settings()

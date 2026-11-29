"""Application configuration loaded from environment variables."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Agentic RAG & Eval service."""

    app_name: str = "Agentic RAG & Eval Engine"
    app_env: str = "development"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    redis_url: str = ""
    cache_ttl_seconds: int = 3600
    top_k_retrieval: int = 5

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = Settings()

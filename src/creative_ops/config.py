from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM
    gemini_api_key: str
    gemini_model: str = "gemini-2.5-flash"
    gemini_vision_model: str = "gemini-2.5-flash"

    # Modal endpoints
    modal_image_endpoint: str = "http://localhost:9001/generate"
    modal_video_endpoint: str = "http://localhost:9002/generate"

    # Langfuse
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    # GCP
    gcp_project_id: str = ""
    gcp_region: str = "us-central1"

    # App
    qa_score_threshold: float = 0.7
    max_retries: int = 2
    app_env: str = "development"


@lru_cache
def get_settings() -> Settings:
    return Settings()

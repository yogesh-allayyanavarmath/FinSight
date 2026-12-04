"""Centralized configuration for FinSight."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_seconds: float = 300.0

    qdrant_path: str = "./qdrant_data"
    qdrant_url: str = ""
    qdrant_collection: str = "underwriting_policies"

    dense_embedding_model: str = "BAAI/bge-small-en-v1.5"
    sparse_embedding_model: str = "Qdrant/bm25"

    risk_model_path: Path = Path("./artifacts/risk_model.joblib")
    max_upload_mb: int = 10


settings = Settings()

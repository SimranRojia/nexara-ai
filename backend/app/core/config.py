# app/core/config.py
from typing import Literal

from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    """
    Application settings.
    """
    PROJECT_NAME: str = "Nexara AI Backend"
    PROJECT_VERSION: str = "0.1.0"
    
    # Auth
    SECRET_KEY: str # Used for signing JWTs

    # MongoDB
    MONGO_CONNECTION_STRING: str
    MONGO_DATABASE_NAME: str
    
    # Redis for Rate Limiting
    REDIS_URL: str

    # AI provider for chat, resume parsing, etc. Only the chosen one needs a key.
    AI_PROVIDER: Literal["gemini", "anthropic"] = "gemini"
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    ANTHROPIC_API_KEY: str = ""
    CLAUDE_MODEL: str = "claude-haiku-5-5"

    # Let automatic job discovery call the AI (one call per job found, plus two for each
    # of the top 5). Off by default: a single run can use up a free daily quota.
    BACKGROUND_AI: bool = False

    # RAG: local embedding model (any model supported by fastembed).
    # After changing it, drop the `rag_chunks` collection so everything is re-embedded.
    RAG_EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Render Deployment (for Keep-Alive)
    RENDER_EXTERNAL_URL: str | None = None

    class Config:
        env_file = ".env"

settings = Settings()

import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent

class Settings(BaseSettings):
    # Security & Authentication
    SECRET_KEY: str = "production-super-secret-key-change-in-env"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    
    # Rate Limiting
    RATE_LIMIT_LIMIT: str = "100/minute"
    
    # Database
    DATABASE_URL: str = f"sqlite:///{BASE_DIR}/agent_state.db"
    
    # Vector DB
    VECTOR_STORE_PATH: str = str(BASE_DIR / "vector_store")
    
    # LLM Settings
    # Supports Google Gemini, OpenAI, or Mock
    LLM_PROVIDER: str = "mock"  # google, openai, mock
    GOOGLE_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    OPENAI_API_KEY: Optional[str] = None
    MODEL_NAME: str = "gemini-2.5-flash"
    
    # LangChain Observability (LangSmith / Langfuse)
    LANGCHAIN_TRACING_V2: bool = False
    LANGCHAIN_API_KEY: Optional[str] = None
    LANGCHAIN_PROJECT: str = "multi-agent-assistant"
    
    # App Settings
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()

# Ensure directories exist
os.makedirs(settings.VECTOR_STORE_PATH, exist_ok=True)

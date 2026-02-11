import logging
import sys
from typing import Any, Optional
from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv(override=True)


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore extra env vars
    )
    OPENAI_API_KEY: str = ""
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    LLM_MODEL: str = "gpt-4o-mini"

    LANGFUSE_PUBLIC_KEY: str = ""
    LANGFUSE_SECRET_KEY: str = ""
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    MLFLOW_TRACKING_URI: str = "./mlruns"
    MLFLOW_EXPERIMENT_NAME: str = "rag-legal-qa"

    CHUNK_SEPARATOR: str = "## ARTÍCULO"
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 200

    DEFAULT_TOP_K: int = 3
    DEFAULT_TEMPERATURE: float = 0.0
    RELEVANCE_SCORE_THRESHOLD: float = 0.35
    SEED: Optional[int] = 42

    CORPUS_PATH: str = "data/corpus"
    TRACES_FILE: str = "traces.jsonl"

    LOG_LEVEL: str = "INFO"

    @field_validator("SEED", mode="before")
    @classmethod
    def validate_seed(cls, v: Any) -> Optional[int]:
        if v == "" or v is None:
            return None
        return int(v)

    @field_validator("CHUNK_SIZE")
    @classmethod
    def validate_chunk_size(cls, v: int) -> int:
        if v < 1:
            raise ValueError("CHUNK_SIZE must be at least 1")
        return v

    @field_validator("DEFAULT_TEMPERATURE")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        """Validate temperature is in valid range."""
        if not 0.0 <= v <= 2.0:
            raise ValueError("DEFAULT_TEMPERATURE must be between 0.0 and 2.0")
        return v

    @field_validator("DEFAULT_TOP_K")
    @classmethod
    def validate_top_k(cls, v: int) -> int:
        """Validate top_k is positive."""
        if v < 1:
            raise ValueError("DEFAULT_TOP_K must be at least 1")
        return v

    @field_validator("RELEVANCE_SCORE_THRESHOLD")
    @classmethod
    def validate_relevance_threshold(cls, v: float) -> float:
        """Validate relevance score threshold is in valid range."""
        if not 0.0 <= v <= 1.0:
            raise ValueError("RELEVANCE_SCORE_THRESHOLD must be between 0.0 and 1.0")
        return v

    def has_langfuse_credentials(self) -> bool:
        """Check if Langfuse credentials are configured."""
        return bool(self.LANGFUSE_PUBLIC_KEY and self.LANGFUSE_SECRET_KEY)

    def validate_required(self) -> None:
        """Validate required configuration is present."""
        if not self.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY environment variable is required")


def setup_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure and return the application logger.

    Args:
        level: Log level string. Defaults to config.LOG_LEVEL.

    Returns:
        Configured logger instance.
    """
    log_level = level or config.LOG_LEVEL

    # Configure root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

    # Create application logger
    logger = logging.getLogger("rag_assistant")
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    return logger


# Create singleton config instance
config = Config()


def reload_config() -> Config:
    """Reload configuration from .env file, updating the singleton in-place.

    All modules that imported `config` will see the updated values
    since the same object is mutated rather than replaced.
    Also reloads os.environ so external SDKs pick up changes.
    """
    load_dotenv(override=True)
    new = Config()
    for field in Config.model_fields:
        setattr(config, field, getattr(new, field))
    return config


# Setup logging with config level
logger = setup_logging(config.LOG_LEVEL)

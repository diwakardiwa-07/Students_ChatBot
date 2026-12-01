"""Application settings.

Values are read (in priority order) from:
  1. Environment variables
  2. A `.env` file in the current working directory
  3. The defaults below

Field names map to upper-case env vars, e.g. `chat_model` <- `CHAT_MODEL`.
"""
from functools import lru_cache         # to avoid .env file calling every time
from pathlib import Path                # file path

from pydantic_settings import BaseSettings, SettingsConfigDict          # output structure 


class Settings(BaseSettings):                   # dev , test , prod 
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "dev"

    # Chat model (Ollama)
    chat_model: str = "qwen3.5:4b"
    ollama_base_url: str = "http://localhost:11434"
    llm_temperature: float = 0.0

    # Embedding model (Hugging Face)
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_device: str = "cpu"

    # Paths
    data_dir: Path = Path("data")
    chroma_dir: Path = Path("storage/chroma")
    memory_db: Path = Path("storage/memory.db")
    collection_name: str = "handbook"

    # Long-term memory (per user, shared across sessions)
    long_term_memory_db: Path = Path("storage/long_term_memory.db")
    memory_semantic_search: bool = True  # embed memories -> fetch only relevant ones
    memory_top_k: int = 8  # how many memories to put in the prompt

    # Short-term memory trimming: summarise old messages of a long session.
    # 0 disables summarisation.
    summary_trigger_tokens: int = 3000          # to restricts the tokens and limits
    summary_keep_messages: int = 10             

    # Retrieval tuning
    chunk_size: int = 500
    chunk_overlap: int = 80
    retriever_k: int = 4

    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read once per process)."""
    return Settings()
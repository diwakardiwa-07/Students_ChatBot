"""Factories for the chat model and the embedding model."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from src.config import Settings, get_settings


def get_llm(settings: Settings | None = None) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    s = settings or get_settings()
    return ChatOllama(
        model=s.chat_model,
        base_url=s.ollama_base_url,
        temperature=s.llm_temperature,
    )


def get_embeddings(settings: Settings | None = None) -> Embeddings:
    # Imported lazily: sentence-transformers / torch are slow to import.
    from langchain_huggingface import HuggingFaceEmbeddings

    s = settings or get_settings()
    return HuggingFaceEmbeddings(
        model_name=s.embed_model,
        model_kwargs={"device": s.embed_device},
        encode_kwargs={"normalize_embeddings": True},  # recommended for BGE models
    )
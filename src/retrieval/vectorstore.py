"""Vector store access (Chroma, persisted on disk)."""
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

from src.config import Settings, get_settings
from src.llm import get_embeddings


def get_vectorstore(
    embeddings: Embeddings | None = None,
    settings: Settings | None = None,
) -> Chroma:
    s = settings or get_settings()
    return Chroma(
        collection_name=s.collection_name,
        embedding_function=embeddings or get_embeddings(s),
        persist_directory=str(s.chroma_dir),
    )


def get_retriever(
    embeddings: Embeddings | None = None,
    settings: Settings | None = None,
) -> BaseRetriever:
    s = settings or get_settings()
    return get_vectorstore(embeddings, s).as_retriever(search_kwargs={"k": s.retriever_k})
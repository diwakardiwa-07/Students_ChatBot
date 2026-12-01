"""Ingestion pipeline: load -> chunk -> embed -> store."""
import logging
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import Settings, get_settings
from src.ingestion.loaders import SUPPORTED_SUFFIXES, load_documents
from src.retrieval.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    documents: int
    chunks: int


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


def run_ingestion(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
) -> IngestResult:
    """Rebuild the vector store from everything in `settings.data_dir`."""
    s = settings or get_settings()

    documents = load_documents(s.data_dir)
    if not documents:
        raise ValueError(
            f"No supported files ({', '.join(sorted(SUPPORTED_SUFFIXES))}) found in {s.data_dir}"
        )

    chunks = split_documents(documents, s.chunk_size, s.chunk_overlap)
    logger.info("Split %d document(s) into %d chunk(s)", len(documents), len(chunks))

    store = get_vectorstore(embeddings, s)
    store.reset_collection()  # drop old chunks so re-ingesting never duplicates
    store.add_documents(chunks)
    logger.info("Stored %d chunk(s) in %s", len(chunks), s.chroma_dir)

    return IngestResult(documents=len(documents), chunks=len(chunks))
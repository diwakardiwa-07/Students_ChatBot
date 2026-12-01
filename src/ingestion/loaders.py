"""Load source documents from disk."""
import logging
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

TEXT_SUFFIXES = {".md", ".txt"}
PDF_SUFFIXES = {".pdf"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | PDF_SUFFIXES


def load_pdf(path: Path) -> list[Document]:
    """One Document per page, so answers can point back to a page number."""
    reader = PdfReader(str(path))
    return [
        Document(page_content=text, metadata={"source": str(path), "page": number})
        for number, page in enumerate(reader.pages, start=1)
        if (text := page.extract_text() or "").strip()
    ]


def load_text(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8")
    return [Document(page_content=text, metadata={"source": str(path)})] if text.strip() else []


def load_documents(data_dir: Path) -> list[Document]:
    """Load every supported file (PDF, Markdown, text) under `data_dir`, recursively."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir.resolve()}")

    documents: list[Document] = []
    for path in sorted(data_dir.rglob("*")):         # to check whether any subfolders in document
        suffix = path.suffix.lower()
        if suffix in PDF_SUFFIXES:
            documents.extend(load_pdf(path))
        elif suffix in TEXT_SUFFIXES:
            documents.extend(load_text(path))
        else:
            continue
        logger.info("Loaded %s", path)

    return documents
"""Long-term (cross-session) memory store.

Short-term memory  = the checkpointer (src/agent/graph.py). Keyed by `session_id`
                     (thread_id). A new session starts with an empty chat history.
Long-term memory   = this store. Keyed by `user_id`. Facts saved here are visible
                     in EVERY session of that user – like ChatGPT's "Memory".

Layout inside the store:
    namespace = ("memories", <user_id>)
    key       = random uuid (the "memory id")
    value     = {"text": "User is in 3rd year CSE", "category": "profile"}
"""
import sqlite3
from dataclasses import dataclass
from uuid import uuid4

from langchain_core.embeddings import Embeddings
from langgraph.store.base import BaseStore, Item
from langgraph.store.sqlite import SqliteStore

from src.config import Settings, get_settings

MEMORY_NAMESPACE = "memories"


@dataclass
class UserContext:
    """Per-request data passed to the agent with `context=` (not stored in chat history)."""

    user_id: str = "anonymous"


def namespace(user_id: str) -> tuple[str, str]:
    return (MEMORY_NAMESPACE, user_id)


def get_store(settings: Settings | None = None, embeddings: Embeddings | None = None) -> SqliteStore:
    """SQLite-backed store (survives restarts).

    With `memory_semantic_search=True` the store also keeps an embedding of every
    memory (via sqlite-vec), so we can fetch only the memories relevant to the
    current question instead of dumping all of them into the prompt.
    """
    s = settings or get_settings()
    s.long_term_memory_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(s.long_term_memory_db), check_same_thread=False, isolation_level=None)

    index = None
    if s.memory_semantic_search:
        if embeddings is None:
            from src.llm import get_embeddings

            embeddings = get_embeddings(s)
        dims = len(embeddings.embed_query("dimension probe"))
        index = {"dims": dims, "embed": embeddings, "fields": ["text"]}

    store = SqliteStore(conn, index=index)
    store.setup()  # creates tables on first run, no-op afterwards
    return store


# ---------- Small helpers shared by the tools, the API and the CLI ----------
def save_memory(
    store: BaseStore, user_id: str, text: str, category: str = "general", memory_id: str | None = None
) -> str:
    """Insert (or overwrite, if `memory_id` is given) one memory. Returns its id."""
    key = memory_id or uuid4().hex[:8]
    store.put(namespace(user_id), key, {"text": text.strip(), "category": category})
    return key


def list_memories(store: BaseStore, user_id: str, limit: int = 100) -> list[Item]:
    return store.search(namespace(user_id), limit=limit)


def search_memories(store: BaseStore, user_id: str, query: str | None, limit: int) -> list[Item]:
    """Most relevant memories for `query` (falls back to most recent when the
    store has no embedding index)."""
    return store.search(namespace(user_id), query=query or None, limit=limit)


def delete_memory(store: BaseStore, user_id: str, memory_id: str) -> bool:
    if store.get(namespace(user_id), memory_id) is None:
        return False
    store.delete(namespace(user_id), memory_id)
    return True


def clear_memories(store: BaseStore, user_id: str) -> int:
    items = list_memories(store, user_id, limit=10_000)
    for item in items:
        store.delete(namespace(user_id), item.key)
    return len(items)


def format_memories(items: list[Item]) -> str:
    return "\n".join(f"- [{i.key}] ({i.value.get('category', 'general')}) {i.value['text']}" for i in items)

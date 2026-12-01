"""Injects the user's long-term memories into the system prompt before every model call.

This is what makes a brand-new session "already know" the user.
"""
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_core.messages import HumanMessage

from src.memory.store import format_memories, search_memories


def _last_user_text(request: ModelRequest) -> str | None:
    for msg in reversed(request.messages):
        if isinstance(msg, HumanMessage):
            return msg.text if hasattr(msg, "text") else str(msg.content)
    return None


def make_memory_middleware(base_prompt: str, top_k: int = 8):
    """Build a middleware that appends the most relevant memories to `base_prompt`."""

    @dynamic_prompt
    def memory_prompt(request: ModelRequest) -> str:
        store = request.runtime.store
        user_id = getattr(request.runtime.context, "user_id", None) or "anonymous"
        if store is None:
            return base_prompt

        items = search_memories(store, user_id, _last_user_text(request), limit=top_k)
        if not items:
            return base_prompt + "\n\n## What you remember about this user\n(nothing yet)"
        return (
            base_prompt
            + "\n\n## What you remember about this user (from earlier conversations)\n"
            + format_memories(items)
            + "\nUse these facts to personalise answers. Ids are in [brackets]."
        )

    return memory_prompt

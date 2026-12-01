"""Tools the agent uses to manage its own long-term memory (like ChatGPT's memory).

The LLM decides *what* is worth remembering; the user id comes from the runtime
context, so the model can never read or write another user's memories.
"""
from typing import Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from src.memory import store as mem
from src.memory.store import UserContext

Category = Literal["profile", "preference", "goal", "general"]


def _user_id(runtime: ToolRuntime[UserContext]) -> str:
    ctx = runtime.context
    return getattr(ctx, "user_id", None) or "anonymous"


@tool
def save_memory(
    fact: str,
    runtime: ToolRuntime[UserContext],
    category: Category = "general",
    memory_id: str | None = None,
) -> str:
    """Remember a long-lasting fact about the user for FUTURE conversations.
    Use it when the user tells you something about themselves that will still be true
    later: name, department, year, hostel/day-scholar, preferences (language, answer
    style), goals (e.g. 'wants a CGPA above 8'), or when they say 'remember that ...'.
    Write `fact` as one short standalone sentence, e.g. 'User is in 3rd year CSE'.
    To UPDATE an existing memory (e.g. user moved to 4th year) pass its `memory_id`
    from the 'What you remember' list instead of creating a duplicate.
    Do NOT save one-off questions, handbook content, or passwords/sensitive data."""
    if runtime.store is None:
        return "Memory is not available."
    key = mem.save_memory(runtime.store, _user_id(runtime), fact, category, memory_id)
    return f"Saved memory {key}: {fact}"


@tool
def delete_memory(memory_id: str, runtime: ToolRuntime[UserContext]) -> str:
    """Forget one memory by its id. Use when the user says a remembered fact is
    wrong or asks you to forget it."""
    if runtime.store is None:
        return "Memory is not available."
    if mem.delete_memory(runtime.store, _user_id(runtime), memory_id):
        return f"Deleted memory {memory_id}."
    return f"No memory with id {memory_id}."


MEMORY_TOOLS = [save_memory, delete_memory]

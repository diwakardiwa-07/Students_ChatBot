"""Long-term memory: a fact saved in one session is visible in a new session
of the same user, and never leaks to another user."""
from collections.abc import Iterator

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from src import memory as mem
from src.agent import ask, build_agent
from tests.conftest import FakeToolCallingLLM


class RecordingLLM(FakeToolCallingLLM):
    """Fake LLM that also records the system prompt it was called with."""

    seen_system_prompts: list[str] = []

    def _generate(self, messages, *args, **kwargs):
        self.seen_system_prompts.extend(m.text for m in messages if isinstance(m, SystemMessage))
        return super()._generate(messages, *args, **kwargs)


def script() -> Iterator[AIMessage]:
    # Session 1: user introduces themselves -> model saves a memory.
    yield AIMessage(
        content="",
        tool_calls=[
            {
                "name": "save_memory",
                "args": {"fact": "User is in 3rd year CSE", "category": "profile"},
                "id": "m1",
            }
        ],
    )
    yield AIMessage(content="Nice to meet you!")
    # Session 2 (new session): model just answers.
    while True:
        yield AIMessage(content="Hi again!")


def make_agent(store):
    llm = RecordingLLM(messages=script())
    llm.seen_system_prompts.clear()
    from tests.conftest import StaticRetriever

    agent = build_agent(
        llm=llm, retriever=StaticRetriever(docs=[]), checkpointer=InMemorySaver(), store=store
    )
    return agent, llm


def test_memory_survives_new_session_and_is_per_user():
    store = InMemoryStore()
    agent, llm = make_agent(store)

    reply = ask(agent, "I'm in 3rd year CSE", session_id="s1", user_id="priya")
    assert [s.tool for s in reply.steps] == ["save_memory"]
    assert [i.value["text"] for i in mem.list_memories(store, "priya")] == ["User is in 3rd year CSE"]

    llm.seen_system_prompts.clear()
    ask(agent, "hi", session_id="s2", user_id="priya")  # brand-new session
    assert "User is in 3rd year CSE" in llm.seen_system_prompts[-1]

    llm.seen_system_prompts.clear()
    ask(agent, "hi", session_id="s1", user_id="arun")  # another user, same session name
    assert "3rd year CSE" not in llm.seen_system_prompts[-1]
    assert mem.list_memories(store, "arun") == []


def test_memory_helpers_update_and_delete():
    store = InMemoryStore()
    key = mem.save_memory(store, "u", "User is in 3rd year")
    mem.save_memory(store, "u", "User is in 4th year", memory_id=key)  # update in place
    assert [i.value["text"] for i in mem.list_memories(store, "u")] == ["User is in 4th year"]
    assert mem.delete_memory(store, "u", key) is True
    assert mem.delete_memory(store, "u", key) is False

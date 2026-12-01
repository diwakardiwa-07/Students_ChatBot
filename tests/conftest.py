"""Shared test fixtures.

Tests never call Ollama or Hugging Face: the LLM, embeddings, retriever and memory
are replaced with in-process fakes, so the suite is fast and works offline.
"""
from collections.abc import Iterator

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from src.agent import build_agent

HANDBOOK_SNIPPET = (
    "Every student must maintain a minimum of 75% attendance in each subject. "
    "Students with attendance between 65% and 74% must pay a condonation fee of Rs. 500."
)


class StaticRetriever(BaseRetriever):
    """Always returns the same documents."""

    docs: list[Document]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.docs


class FakeToolCallingLLM(GenericFakeChatModel):
    """Replays scripted AIMessages; accepts bind_tools() like a real chat model."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted_turn() -> Iterator[AIMessage]:
    """Each user turn: search handbook -> calculate -> answer. Repeats forever."""
    n = 0
    while True:
        n += 1
        yield AIMessage(
            content="",
            tool_calls=[{"name": "search_handbook", "args": {"query": "attendance"}, "id": f"s{n}"}],
        )
        yield AIMessage(
            content="",
            tool_calls=[{"name": "calculator", "args": {"expression": "60/90*100"}, "id": f"c{n}"}],
        )
        yield AIMessage(content="Your attendance is 66.67%, so you need to pay the condonation fee.")


@pytest.fixture
def fake_retriever() -> StaticRetriever:
    return StaticRetriever(docs=[Document(page_content=HANDBOOK_SNIPPET)])


@pytest.fixture
def fake_llm() -> FakeToolCallingLLM:
    return FakeToolCallingLLM(messages=scripted_turn())


@pytest.fixture
def agent(fake_llm, fake_retriever):
    return build_agent(
        llm=fake_llm, retriever=fake_retriever, checkpointer=InMemorySaver(), store=InMemoryStore()
    )

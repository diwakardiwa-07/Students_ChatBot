
"""Builds the ReAct agent and runs one question through it.

Two kinds of memory are wired in:
  * short-term  -> checkpointer (SqliteSaver), keyed by session_id / thread_id
  * long-term   -> store (SqliteStore), keyed by user_id, shared across sessions
"""
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore

from src.agent.prompts import SYSTEM_PROMPT
from src.agent.tools import get_tools
from src.config import Settings, get_settings
from src.llm import get_llm
from src.memory import MEMORY_TOOLS, UserContext, get_store, make_memory_middleware
from src.retrieval.vectorstore import get_retriever


# ---------- Short-term memory ----------
def get_checkpointer(settings: Settings | None = None) -> SqliteSaver:
    """Conversation history per session, saved in SQLite (survives restarts)."""
    s = settings or get_settings()
    s.memory_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(s.memory_db), check_same_thread=False)
    return SqliteSaver(conn)


# ---------- Build ----------
def build_agent(
    llm: BaseChatModel | None = None,
    retriever: BaseRetriever | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    settings: Settings | None = None,
):
    """Create the agent. Anything not passed in is built from settings
    (tests pass fakes here)."""
    s = settings or get_settings()
    model = llm or get_llm(s)

    middleware = [make_memory_middleware(SYSTEM_PROMPT, top_k=s.memory_top_k)]
    if s.summary_trigger_tokens > 0:
        # Long session? Old messages are replaced by a summary so the context stays small.
        middleware.append(
            SummarizationMiddleware(
                model=model,
                trigger=("tokens", s.summary_trigger_tokens),
                keep=("messages", s.summary_keep_messages),
            )
        )

    return create_agent(
        model=model,
        tools=[*get_tools(retriever or get_retriever(settings=s)), *MEMORY_TOOLS],
        middleware=middleware,
        context_schema=UserContext,
        checkpointer=checkpointer if checkpointer is not None else get_checkpointer(s),
        store=store if store is not None else get_store(s),
    )


# ---------- Run ----------
@dataclass
class ToolStep:                     # used for calculator 
    tool: str
    args: dict[str, Any]
    output: str | None = None


@dataclass
class AgentReply:                   # used for agent reply for final answer (llm answers, tool response ...)
    answer: str
    steps: list[ToolStep] = field(default_factory=list)


def ask(agent, question: str, session_id: str, user_id: str = "anonymous") -> AgentReply:           # user id logined and not logined can be used 
    """Send `question` in conversation `session_id` for `user_id`.

    same session_id -> same chat history (short-term memory)
    same user_id    -> same long-term memories, even in a brand-new session
    """
    config = {"configurable": {"thread_id": f"{user_id}:{session_id}"}}                     
    steps: dict[str, ToolStep] = {}
    answer = ""

    for update in agent.stream(
        {"messages": [{"role": "user", "content": question}]},
        config=config,
        context=UserContext(user_id=user_id),               # context for particular user id
        stream_mode="updates",
    ):
        for node_output in update.values():                                         
            if not isinstance(node_output, dict):           # not generating any outputs 
                continue
            for msg in node_output.get("messages", []):
                if isinstance(msg, AIMessage) and msg.tool_calls:       # passing the input message to get the AImessage and tool calls check
                    for call in msg.tool_calls:
                        steps[call["id"]] = ToolStep(tool=call["name"], args=call["args"])
                elif isinstance(msg, ToolMessage):                      # passing the input message to get tools calls message         
                    if msg.tool_call_id in steps:
                        steps[msg.tool_call_id].output = str(msg.content)
                elif isinstance(msg, AIMessage) and msg.content:        # to store the final answer 
                    answer = str(msg.content)

    return AgentReply(answer=answer, steps=list(steps.values()))        # to display the answers
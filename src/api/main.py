"""FastAPI app.

Run:  uvicorn src.api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import Depends, FastAPI, HTTPException, Request

from src import __version__
from src import memory as mem
from src.agent import ask, build_agent
from src.api.schemas import ChatRequest, ChatResponse, HealthResponse, MemoryIn, MemoryOut
from src.config import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=get_settings().log_level.upper())
    # Build the agent once at startup and share it across requests.
    app.state.agent = build_agent()
    logger.info("Agent ready")
    yield


app = FastAPI(title="Campus Buddy API", version=__version__, lifespan=lifespan)     

# dependencies get_agent and get_store

def get_agent(request: Request):
    return request.app.state.agent


def get_store(agent=Depends(get_agent)):
    # The compiled agent keeps a reference to the long-term memory store.
    if agent.store is None:
        raise HTTPException(status_code=503, detail="Long-term memory is not configured")
    return agent.store


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", version=__version__, env=get_settings().app_env)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, agent=Depends(get_agent)) -> ChatResponse:
    # Sync endpoint: FastAPI runs it in a worker thread, so the blocking LLM call
    # does not block the event loop.
    try:
        reply = ask(agent, req.question, req.session_id, req.user_id)
    except Exception as exc:  # LLM server down, model missing, etc.
        logger.exception("Agent failed")
        raise HTTPException(status_code=503, detail=f"Agent unavailable: {exc}") from exc

    return ChatResponse(
        answer=reply.answer,
        session_id=req.session_id,
        user_id=req.user_id,
        steps=[asdict(step) for step in reply.steps],
    )


# ---------- Long-term memory management (like ChatGPT's "Manage memory") ----------
def _out(item) -> MemoryOut:
    return MemoryOut(
        id=item.key,
        text=item.value["text"],
        category=item.value.get("category", "general"),
        updated_at=str(item.updated_at),
    )


@app.get("/users/{user_id}/memories", response_model=list[MemoryOut])
def list_user_memories(user_id: str, store=Depends(get_store)) -> list[MemoryOut]:          #to list the specific user's memories
    return [_out(i) for i in mem.list_memories(store, user_id)]


@app.post("/users/{user_id}/memories", response_model=MemoryOut, status_code=201)
def add_user_memory(user_id: str, body: MemoryIn, store=Depends(get_store)) -> MemoryOut:       #adding the specific user memory
    key = mem.save_memory(store, user_id, body.text, body.category)
    return _out(store.get(("memories", user_id), key))


@app.delete("/users/{user_id}/memories/{memory_id}", status_code=204)           #delete the specific user of specific memory
def delete_user_memory(user_id: str, memory_id: str, store=Depends(get_store)) -> None:
    if not mem.delete_memory(store, user_id, memory_id):
        raise HTTPException(status_code=404, detail="Memory not found")


@app.delete("/users/{user_id}/memories")                            # delete the specific user for all the memories
def clear_user_memories(user_id: str, store=Depends(get_store)) -> dict:
    return {"deleted": mem.clear_memories(store, user_id)}
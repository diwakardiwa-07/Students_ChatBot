# this is a rules file that defines data coming and going out from API

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=100)
    # Long-term memory is stored per user_id and shared by all of that user's sessions.
    user_id: str = Field(default="anonymous", min_length=1, max_length=100)


class ToolStepOut(BaseModel):
    tool: str
    args: dict[str, Any]
    output: str | None = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    user_id: str
    steps: list[ToolStepOut] = []


class HealthResponse(BaseModel):
    status: str
    version: str
    env: str


class MemoryIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    category: str = "general"


class MemoryOut(BaseModel):
    id: str
    text: str
    category: str
    updated_at: str
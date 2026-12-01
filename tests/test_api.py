import pytest
from fastapi.testclient import TestClient

from src.api import main


@pytest.fixture
def client(agent, monkeypatch):
    # Replace the real agent (Ollama + Hugging Face) with the fake one from conftest.
    monkeypatch.setattr(main, "build_agent", lambda: agent)
    with TestClient(main.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"


def test_chat_returns_answer_and_steps(client):
    res = client.post("/chat", json={"question": "Can I write the exam?", "session_id": "u1"})
    assert res.status_code == 200
    body = res.json()
    assert body["session_id"] == "u1"
    assert "66.67%" in body["answer"]
    assert [s["tool"] for s in body["steps"]] == ["search_handbook", "calculator"]


def test_chat_validates_input(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_chat_returns_503_when_agent_fails(client, monkeypatch):
    def boom(*args, **kwargs):
        raise ConnectionError("ollama is down")

    monkeypatch.setattr(main, "ask", boom)
    res = client.post("/chat", json={"question": "hi"})
    assert res.status_code == 503


def test_memory_endpoints(client):
    res = client.post("/users/priya/memories", json={"text": "Prefers Tamil explanations"})
    assert res.status_code == 201
    mem_id = res.json()["id"]

    listed = client.get("/users/priya/memories").json()
    assert [m["text"] for m in listed] == ["Prefers Tamil explanations"]
    assert client.get("/users/arun/memories").json() == []

    assert client.delete(f"/users/priya/memories/{mem_id}").status_code == 204
    assert client.delete(f"/users/priya/memories/{mem_id}").status_code == 404

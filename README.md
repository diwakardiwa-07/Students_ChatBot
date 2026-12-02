# 🎓 Campus Buddy

A domain-specific AI assistant for college students. It answers questions from a student
handbook using **RAG**, reasons in multiple steps with a **ReAct agent**, calls **tools**
(handbook search, calculator) and keeps **conversation memory** across restarts.

Everything runs locally: **Ollama + Qwen** for chat, **Hugging Face BGE** for embeddings,
**Chroma** as the vector store, **SQLite** for memory, and **FastAPI** to serve it.

---

## Architecture

```
                         ┌──────────────── Agent (LangGraph ReAct) ────────────────┐
  CLI / FastAPI  ──────▶ │  Think → call tool → observe result → think … → answer  │
                         │                                                          │
                         │  search_handbook ─▶ Chroma (BGE embeddings)              │
                         │  calculator      ─▶ safe AST evaluator                   │
                         └───────────────────────────┬──────────────────────────────┘
                                                     │
                                        SQLite checkpointer (memory per session)

  Ingestion:  data/*.pdf|md|txt ─▶ load ─▶ chunk ─▶ embed ─▶ Chroma (storage/chroma)
```

## Project structure

```
campus-buddy/
├── pyproject.toml            ← package info + dependencies
├── .env.example              ← settings template (the real .env is never committed to git)
├── README.md
├── data/
├── src/                      ← all application code (the Python package)
│   ├── __init__.py
│   ├── config.py             ← reads settings from .env
│   ├── llm.py                ← get_llm(), get_embeddings()
│   ├── ingestion/
│   │   ├── loaders.py        ← load PDFs / text files
│   │   └── pipeline.py       ← chunk + embed + store
│   ├── retrieval/
│   │   └── vectorstore.py
│   ├── agent/
│   │   ├── graph.py          ← build_agent(), memory, ask()
│   │   ├── prompts.py        ← SYSTEM_PROMPT in its own file
│   │   └── tools/
│   │       ├── handbook.py
│   │       └── calculator.py
│   ├── memory/               ← long-term memory (store, tools, middleware)
│   └── api/
│       ├── main.py           ← FastAPI app
│       └── schemas.py        ← Pydantic request/response models
├── scripts/
│   ├── ingest.py             ← CLI: python scripts/ingest.py
│   └── chat.py               ← CLI chat loop
├── tests/                    ← pytest unit tests
│   ├── conftest.py           ← fake LLM / retriever shared by the tests
│   ├── test_calculator.py
│   ├── test_memory.py
│   └── test_api.py
├── evals/                    ← RAG accuracy tests
│   ├── dataset.json
│   └── run_evals.py
└── Dockerfile
```

Each package folder also has a small `__init__.py` (Python needs it to treat the folder as a package).

Generated at runtime (git-ignored): `storage/chroma/`, `storage/memory.db`, `evals/results.json`.

---

## Setup

**Requirements:** Python 3.10+, [Ollama](https://ollama.com/download).

```bash
# 1. Chat model
ollama pull qwen3.5:4b            # slow laptop: qwen2.5:3b (set CHAT_MODEL in .env)

# 2. Virtual env + install the package in editable mode (with dev tools)
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -e ".[dev]"

# 3. Settings
cp .env.example .env              # Windows: copy .env.example .env
```

`pip install -e .` installs `src` as a package, so `from src... import ...`
works from anywhere – no `sys.path` tricks. Editable mode (`-e`) means your code changes take
effect without reinstalling.

The embedding model (`BAAI/bge-small-en-v1.5`, ~130 MB) downloads automatically on first use.

> **Run every command from the project root** – that is where `.env`, `data/` and `storage/` are resolved.

---

## Usage

```bash
# Build the vector store (re-run whenever data/, chunking or EMBED_MODEL changes)
python scripts/ingest.py

# Chat in the terminal
python scripts/chat.py --session student1

# Run the API → http://127.0.0.1:8000/docs
uvicorn src.api.main:app --reload
```

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "I attended 60 out of 90 classes. Can I write the exam?", "session_id": "student1"}'
```

```json
{
  "answer": "Your attendance is 66.67%, which is between 65% and 74%, so you can write the exam after paying a Rs. 500 condonation fee per subject with HOD approval.",
  "session_id": "student1",
  "steps": [
    {"tool": "search_handbook", "args": {"query": "attendance rules"}, "output": "..."},
    {"tool": "calculator", "args": {"expression": "60/90*100"}, "output": "66.67"}
  ]
}
```

Questions worth trying:
- `My CGPA is 8.7. How much tuition fee will I actually pay?`
- `I returned 3 books 5 days late. What's my fine?`
- `What was my first question?` (memory – same `session_id`)

---

## Memory

Campus Buddy has two kinds of memory:

| | Short-term | Long-term |
|---|---|---|
| What | Chat history of one conversation | Facts about the user ("3rd year CSE", "hostel block B") |
| Keyed by | `user_id` + `session_id` | `user_id` |
| New session? | Starts empty | Still there |
| Stored in | `storage/memory.db` (LangGraph `SqliteSaver`) | `storage/long_term_memory.db` (LangGraph `SqliteStore` + sqlite-vec) |
| Code | `src/agent/graph.py` | `src/memory/` |

How long-term memory works (same idea as ChatGPT's memory):
1. The agent has `save_memory` / `delete_memory` tools. The LLM decides when a fact is worth keeping.
2. Before every model call, `src/memory/middleware.py` fetches the user's most relevant memories
   (semantic search on embeddings) and adds them to the system prompt.
3. Long sessions are summarised automatically (`SummarizationMiddleware`) so the context stays small.

```bash
python scripts/chat.py --user priya            # new session every run, memories carry over
#   /memories   /forget <id>   /forget-all
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"question":"I am in 3rd year CSE","user_id":"priya","session_id":"s1"}'
curl localhost:8000/users/priya/memories       # list / POST / DELETE also available
```

## Configuration

All settings live in `src/config.py` and can be overridden in `.env` or with
environment variables (env vars win over `.env`).

| Variable | Default | Notes |
|---|---|---|
| `APP_ENV` | `dev` | Shown in `/health` |
| `CHAT_MODEL` | `qwen2.5:7b` | Any Ollama model that supports tool calling |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | `bge-base-en-v1.5` (better), `bge-m3` (Tamil / multilingual). **Re-ingest after changing** |
| `EMBED_DEVICE` | `cpu` | `cuda` with an NVIDIA GPU |
| `DATA_DIR` | `data` | |
| `CHROMA_DIR` | `storage/chroma` | |
| `MEMORY_DB` | `storage/memory.db` | Delete to wipe all conversation memory |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `80` | Re-ingest after changing |
| `RETRIEVER_K` | `4` | Chunks returned per search |
| `LOG_LEVEL` | `INFO` | |

For separate environments, keep e.g. `.env.dev` / `.env.prod` and copy the one you need to `.env`
(or set the variables directly in your deployment).

---

## Testing

```bash
pytest
```

The tests use a scripted fake LLM, fake embeddings, a static retriever and in-memory
checkpointing, so they run **offline in a few seconds** without Ollama or model downloads.
They cover the calculator (including unsafe input) and the API (the agent's tool flow,
input validation and the 503 error path).

This works because every component takes its dependencies as arguments
(`build_agent(llm=..., retriever=..., checkpointer=...)`) instead of creating them internally.

## Evaluation

```bash
python evals/run_evals.py
```

Runs `evals/dataset.json` through the **real** agent and reports accuracy and latency, saving
details to `evals/results.json`. Change one thing at a time (model, prompt, `CHUNK_SIZE`,
`RETRIEVER_K`), re-run, compare. Add your own cases to `dataset.json`.

`tests/` answers *"does the code work?"*; `evals/` answers *"are the answers good?"*.

---

## Docker

Ollama runs on the host; the container reaches it via `host.docker.internal`.

```bash
docker build -t campus-buddy .

# Build the vector store into a mounted folder (once, or after data changes)
docker run --rm -v "$(pwd)/storage:/app/storage" campus-buddy python scripts/ingest.py

# Run the API
docker run -p 8000:8000 -v "$(pwd)/storage:/app/storage" campus-buddy
```

On Linux, add `--add-host=host.docker.internal:host-gateway` to both `docker run` commands.

---

## Using your own documents

1. Put your PDFs / Markdown / text files in `data/` (remove the sample handbook).
2. `python scripts/ingest.py`
3. Update the tool description in `agent/tools/handbook.py` – the LLM reads it to decide when to search.
4. Update `agent/prompts.py` for your domain.
5. Replace `evals/dataset.json` with questions about your documents.

## Adding a tool

1. Create `src/agent/tools/my_tool.py` with a `@tool`-decorated function and a clear docstring.
2. Add it to the list in `agent/tools/__init__.py → get_tools()`.
3. Add a test in `tests/`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Connection refused` / API returns 503 | Start Ollama; check with `ollama list` |
| `model not found` | `ollama pull <CHAT_MODEL>` |
| `Collection expecting embedding with dimension …` | You changed `EMBED_MODEL` – re-run `scripts/ingest.py` |
| Agent answers without calling tools | Use a larger model (3b → 7b) |
| `ModuleNotFoundError: src` | Activate the venv and run `pip install -e ".[dev]"` |
| Can't find `data/` or `.env` | Run commands from the project root |

## Next steps

- Hybrid search (BM25 + vector) and a reranker
- Qdrant or pgvector instead of Chroma
- Streaming responses (SSE) from `/chat`
- Human-in-the-loop approval for sensitive tools
- Tracing with Langfuse, RAG metrics with Ragas
- CI: run `pytest` on every push

"""Answer-quality evaluation against the REAL models (Ollama + Hugging Face).

Unlike tests/ (which use fakes and check the code works), this measures how good
the answers are. Run it after changing the model, prompt, chunk size or k, and
compare the score.

Usage:  python evals/run_evals.py
Output: printed report + evals/results.json
"""
import json
import time
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from src.agent import ask, build_agent
from src.config import get_settings

HERE = Path(__file__).parent


def main() -> None:
    settings = get_settings()
    dataset = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))
    # In-memory checkpointer: eval runs never touch the real conversation memory.
    agent = build_agent(checkpointer=InMemorySaver())

    results = []
    for case in dataset:
        start = time.perf_counter()
        reply = ask(agent, case["question"], session_id=f"eval-{uuid.uuid4()}")
        latency = time.perf_counter() - start

        passed = any(e.lower() in reply.answer.lower() for e in case["expected_any"])
        results.append(
            {
                "question": case["question"],
                "answer": reply.answer,
                "tools": [s.tool for s in reply.steps],
                "passed": passed,
                "latency_s": round(latency, 2),
            }
        )
        print(f"{'PASS' if passed else 'FAIL'}  {latency:5.1f}s  {case['question']}")

    n_pass = sum(r["passed"] for r in results)
    avg_latency = sum(r["latency_s"] for r in results) / len(results)
    summary = {
        "chat_model": settings.chat_model,
        "embed_model": settings.embed_model,
        "chunk_size": settings.chunk_size,
        "retriever_k": settings.retriever_k,
        "score": f"{n_pass}/{len(results)}",
        "accuracy": round(n_pass / len(results), 3),
        "avg_latency_s": round(avg_latency, 2),
    }
    print(f"\nScore {summary['score']} ({summary['accuracy']:.0%}), avg {avg_latency:.1f}s")

    (HERE / "results.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

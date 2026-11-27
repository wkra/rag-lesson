"""Benchmark local Ollama models in a RAG scenario.

Measures:
  - LLM: model load time, prompt processing speed,
    generation speed (tok/s), total answer time
  - embedder: time to turn text chunks into vectors

Run:      python3 bench/benchmark.py
Results:  bench/results.md
"""

import json
import time
import urllib.request
from pathlib import Path

OLLAMA = "http://localhost:11434"
LLM_MODELS = ["qwen2.5:1.5b", "qwen2.5:3b"]
EMBED_MODEL = "nomic-embed-text"
RUNS = 2  # how many times each question is repeated (on a "warm" model)

# --- Fake context, as a RAG harness would paste it from the vector database ---
CONTEXT = """\
[Chunk 1] The remote work policy has been in effect since March 1, 2025. An employee
may work remotely for a maximum of 3 days per week. A remote work request must be
submitted through the HR system at least 2 business days before the planned remote day.

[Chunk 2] The employer pays a remote work allowance of 150 PLN per month, regardless
of the number of remote days. The allowance is paid together with the salary.
Employees on probation are not allowed to work remotely.

[Chunk 3] Work equipment (laptop, monitor, headset) is provided by the employer.
Equipment failures must be reported to the IT department via the helpdesk portal or
by phone at internal extension 4455. IT response time is up to 4 business hours.
"""

QUESTIONS = [
    # the answer is in the context
    "How many days per week can I work remotely, and how much is the allowance?",
    # the answer is NOT in the context -> a good model should admit it
    "Does the employer reimburse internet costs?",
]

PROMPT_TEMPLATE = """\
Answer the question using ONLY the context below.
If the context does not contain the answer, reply: "I don't know based on the documents."
Keep the answer short.

Context:
{context}

Question: {question}
Answer:"""


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def unload(model: str) -> None:
    """Evict the model from RAM so the next call measures a cold start."""
    post("/api/generate", {"model": model, "keep_alive": 0})


def ns_to_s(ns: int) -> float:
    return ns / 1e9


def bench_llm(model: str) -> list[dict]:
    unload(model)
    results = []
    for qi, question in enumerate(QUESTIONS):
        for run in range(RUNS):
            # A unique prompt prefix disables Ollama's prefix cache.
            # Without it, repeated runs would process the prompt "for free",
            # while in real RAG every question comes with different chunks.
            nonce = f"[Request #{time.time_ns()}]\n"
            prompt = nonce + PROMPT_TEMPLATE.format(context=CONTEXT, question=question)
            t0 = time.perf_counter()
            r = post("/api/generate", {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0, "num_predict": 200},
            })
            wall = time.perf_counter() - t0
            res = {
                "model": model,
                "question": qi,
                "run": run,
                "cold": qi == 0 and run == 0,
                "load_s": ns_to_s(r.get("load_duration", 0)),
                "prompt_tokens": r.get("prompt_eval_count", 0),
                "prompt_tps": r.get("prompt_eval_count", 0) / max(ns_to_s(r.get("prompt_eval_duration", 1)), 1e-9),
                "gen_tokens": r.get("eval_count", 0),
                "gen_tps": r.get("eval_count", 0) / max(ns_to_s(r.get("eval_duration", 1)), 1e-9),
                "total_s": wall,
                "answer": r["response"].strip(),
            }
            results.append(res)
            tag = "cold" if res["cold"] else "warm"
            print(f"  [{model}] question {qi + 1}, run {run + 1} ({tag}): "
                  f"{res['gen_tps']:.1f} tok/s, total {wall:.1f} s")
    return results


def bench_embed(model: str) -> dict:
    # 30 chunks ~ a typical batch when indexing a small document
    chunks = [f.strip() for f in CONTEXT.split("\n\n")] * 10
    unload(model)
    t0 = time.perf_counter()
    r = post("/api/embed", {"model": model, "input": chunks[:1]})
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    r = post("/api/embed", {"model": model, "input": chunks})
    warm = time.perf_counter() - t0
    return {
        "model": model,
        "dims": len(r["embeddings"][0]),
        "cold_first_s": cold,
        "chunks": len(chunks),
        "batch_s": warm,
        "per_chunk_ms": warm / len(chunks) * 1000,
    }


def avg(xs):
    return sum(xs) / len(xs) if xs else 0


def write_report(llm: dict[str, list[dict]], emb: dict, path: Path) -> None:
    lines = ["# Benchmark results\n",
             "## LLM (averages over warm-model runs)\n",
             "| Model | Load (cold start) | Prompt (tok/s) | Generation (tok/s) | Answer time |",
             "|---|---|---|---|---|"]
    for model, rs in llm.items():
        cold = next(r for r in rs if r["cold"])
        warm = [r for r in rs if not r["cold"]]
        lines.append(
            f"| `{model}` | {cold['load_s']:.1f} s "
            f"| {avg([r['prompt_tps'] for r in warm]):.0f} "
            f"| {avg([r['gen_tps'] for r in warm]):.1f} "
            f"| {avg([r['total_s'] for r in warm]):.1f} s |")
    lines += ["", f"RAG prompt: ~{rs[0]['prompt_tokens']} tokens.\n",
              "## Embedder\n",
              "| Model | Dimensions | Cold start | Chunks | Time | Per chunk |",
              "|---|---|---|---|---|---|",
              f"| `{emb['model']}` | {emb['dims']} | {emb['cold_first_s']:.1f} s | {emb['chunks']} "
              f"| {emb['batch_s']:.1f} s | {emb['per_chunk_ms']:.0f} ms |",
              "", "## Answers (for quality review)\n"]
    for qi, q in enumerate(QUESTIONS):
        lines.append(f"### Question {qi + 1}: {q}\n")
        for model, rs in llm.items():
            ans = next(r for r in rs if r["question"] == qi)["answer"]
            lines.append(f"**`{model}`:**\n\n> " + ans.replace("\n", "\n> ") + "\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    llm_results = {}
    for m in LLM_MODELS:
        print(f"LLM: {m}")
        llm_results[m] = bench_llm(m)
        unload(m)
    print(f"Embedder: {EMBED_MODEL}")
    emb = bench_embed(EMBED_MODEL)
    unload(EMBED_MODEL)
    out = Path(__file__).parent / "results.md"
    write_report(llm_results, emb, out)
    print(f"\nDone -> {out}")


if __name__ == "__main__":
    main()

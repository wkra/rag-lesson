"""Turning retrieved chunks + a question into an LLM answer (standard library only)."""

import json
import urllib.request

CHAT_URL = "http://localhost:11434/api/chat"
CHAT_MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = """You answer questions about the company handbook.
Use only the context below. If the context does not contain the answer, say exactly:
"I don't know based on the handbook."
Keep the answer short. After the answer, list the sources you used, e.g. (source: vacation.md)."""


def format_context(hits):
    """Number each chunk and label it with its source, so the model can cite it."""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] source: {h['source']}#{h['chunk_index']}\n{h['text'].strip()}")
    return "\n\n".join(blocks)


def build_messages(question, hits):
    """Chat messages for /api/chat: rules in `system`, context + question in `user`."""
    user = f"Context:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def chat_stream(messages, model=CHAT_MODEL, temperature=0):
    """Call /api/chat with streaming and yield each JSON object Ollama sends.

    With "stream": true the HTTP response is one JSON object per line. Each one
    carries a piece of the answer in ["message"]["content"]; the last one has
    "done": true and the timing stats (prompt_eval_count, eval_duration, ...).
    temperature=0 means always pick the most likely token: same prompt, same answer.
    """
    body = json.dumps({
        "model": model,
        "messages": messages,
        "stream": True,
        "options": {"temperature": temperature},
    }).encode()
    req = urllib.request.Request(CHAT_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        for line in resp:  # the response body is read line by line, as it arrives
            if line.strip():
                yield json.loads(line)

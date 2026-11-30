"""Embedding texts with Ollama and comparing vectors (standard library only)."""

import json
import math
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text"


def embed(texts, model=EMBED_MODEL):
    """Turn a list of texts into a list of vectors (one vector per text)."""
    body = json.dumps({"model": model, "input": texts}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)["embeddings"]


def cosine(a, b):
    """Cosine similarity: how much two vectors point the same way (1 = same direction)."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

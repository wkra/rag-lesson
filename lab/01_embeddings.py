"""Stage 1: embeddings and cosine similarity by hand (standard library only)."""

import json
import math
import re
import sys
import time
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text"


def embed(texts, model=EMBED_MODEL):
    """Turn a list of texts into a list of vectors (one vector per text)."""
    body = json.dumps({"model": model, "input": texts}).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)["embeddings"]


def dot(a, b):
    """Dot product: sum of element-wise products."""
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    """Length of a vector."""
    return math.sqrt(dot(a, a))


def cosine(a, b):
    """Cosine similarity: how much two vectors point the same way (1 = same direction)."""
    return dot(a, b) / (norm(a) * norm(b))


def print_matrix(labels, vectors):
    """Print a pairwise cosine similarity matrix."""
    width = 7
    print(" " * 4 + "".join(f"{i:>{width}}" for i in range(len(labels))))
    for i, a in enumerate(vectors):
        row = "".join(f"{cosine(a, b):>{width}.2f}" for b in vectors)
        print(f"{i:>3} {row}   {labels[i]}")


SENTENCES = [
    # same meaning, different words
    "I forgot my password",
    "How to reset login credentials",
    "The cat sleeps on the sofa",
    "A kitten is napping on the couch",
    # same word, different meaning
    "We had a picnic on the river bank",
    "I deposited money at the bank",
    "Python is a popular programming language",
    "A python is a large snake",
]


DOCUMENTS = [
    "How to reset login credentials",
    "Change the Wi-Fi password on the office router",
    "Expense reports must be submitted within 30 days",
    "You can work from home two days a week",
    "Request vacation days through the HR portal",
    "The printer on the second floor is out of toner",
    "New employees get a laptop on their first day",
    "Contact IT support if your account is locked",
    "Lunch is served in the cafeteria at noon",
    "Reimbursement requires original receipts",
    "Our office is closed on public holidays",
]

QUERIES = [
    "I forgot my password",
    "Can I get my money back for a taxi?",
    "When can I take time off?",
    "Is the printer working?",
]

STOPWORDS = {"a", "an", "the", "is", "are", "i", "my", "your", "can", "to", "for",
             "on", "in", "at", "of", "how", "when", "what", "get", "do", "our"}


def with_prefix(model, texts, role, use_prefix=True):
    """nomic-embed-text was trained with task prefixes; other models don't use them."""
    if use_prefix and model.startswith("nomic-embed-text"):
        return [f"search_{role}: {t}" for t in texts]
    return texts


def semantic_search(query_vec, doc_vecs, k=3):
    """Rank documents by cosine similarity to the query. Returns [(score, doc_index)]."""
    scored = [(cosine(query_vec, d), i) for i, d in enumerate(doc_vecs)]
    return sorted(scored, reverse=True)[:k]


def words(text):
    """Lowercase words without punctuation and stopwords."""
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def keyword_search(query, docs, k=3):
    """Rank documents by the number of shared words. Returns [(score, doc_index)]."""
    q = words(query)
    scored = [(len(q & words(d)), i) for i, d in enumerate(docs)]
    return [s for s in sorted(scored, key=lambda s: -s[0])[:k] if s[0] > 0]


def run_search(model, use_prefix):
    t0 = time.perf_counter()
    doc_vecs = embed(with_prefix(model, DOCUMENTS, "document", use_prefix), model)
    t1 = time.perf_counter()
    query_vecs = embed(with_prefix(model, QUERIES, "query", use_prefix), model)
    t2 = time.perf_counter()

    print(f"model: {model}, prefixes: {'on' if use_prefix and model.startswith('nomic') else 'off'}")
    print(f"index {len(DOCUMENTS)} docs: {(t1 - t0) * 1000:.0f} ms, "
          f"embed {len(QUERIES)} queries: {(t2 - t1) * 1000:.0f} ms\n")

    for query, qv in zip(QUERIES, query_vecs):
        print(f'Q: "{query}"   (keywords: {sorted(words(query))})')
        print("  semantic:")
        for score, i in semantic_search(qv, doc_vecs):
            print(f"    {score:.2f}  {DOCUMENTS[i]}")
        print("  keyword:")
        hits = keyword_search(query, DOCUMENTS)
        for score, i in hits:
            print(f"    {score}     {DOCUMENTS[i]}")
        if not hits:
            print("    (no matches)")
        print()


def run_matrix(model):
    # First call loads the model into RAM (if not loaded yet); time it separately.

    # First call loads the model into RAM (if not loaded yet); time it separately.
    t0 = time.perf_counter()
    embed(["warm-up"], model)
    t1 = time.perf_counter()
    vectors = embed(SENTENCES, model)
    t2 = time.perf_counter()

    print(f"model: {model}")
    print(f"warm-up (incl. load if needed): {(t1 - t0) * 1000:.0f} ms")
    print(f"embedding {len(SENTENCES)} sentences: {(t2 - t1) * 1000:.0f} ms "
          f"({(t2 - t1) * 1000 / len(SENTENCES):.0f} ms/sentence)")
    print(f"{len(vectors[0])} dimensions, length of first = {norm(vectors[0]):.4f}\n")
    print_matrix(SENTENCES, vectors)


if __name__ == "__main__":
    # usage: python3 lab/01_embeddings.py [matrix|search] [model] [--no-prefix]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    command = args[0] if args else "matrix"
    model = args[1] if len(args) > 1 else EMBED_MODEL
    if command == "search":
        run_search(model, use_prefix="--no-prefix" not in sys.argv)
    else:
        run_matrix(model)

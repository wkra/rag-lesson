"""RAG command line.

  .venv/bin/python rag.py index            (re)build chroma_db/ from docs/
  .venv/bin/python rag.py search "<query>" [--k 5]
  .venv/bin/python rag.py ask "<question>" [--k 3] [--model qwen2.5:3b] [--show-prompt]
"""

import argparse
import time

from rag import store
from rag.chunking import load_documents, make_chunks, split_paragraphs
from rag.embeddings import EMBED_MODEL, embed
from rag.generate import CHAT_MODEL, build_messages, chat_stream


def cmd_index(args):
    t0 = time.perf_counter()
    chunks = make_chunks(load_documents("docs"), split_paragraphs)
    t1 = time.perf_counter()
    vectors = embed([c["text"] for c in chunks], model=EMBED_MODEL)
    t2 = time.perf_counter()
    store.rebuild_collection(store.open_client(), chunks, vectors, EMBED_MODEL)
    t3 = time.perf_counter()
    print(f"{len(chunks)} chunks, {len(vectors[0])} dimensions, model {EMBED_MODEL}")
    print(f"  chunking  {(t1 - t0) * 1000:7.0f} ms")
    print(f"  embedding {(t2 - t1) * 1000:7.0f} ms  ({(t2 - t1) * 1000 / len(chunks):.0f} ms/chunk)")
    print(f"  storing   {(t3 - t2) * 1000:7.0f} ms")


def retrieve(query, k):
    """Embed the query and return the top-k chunks (shared by `search` and `ask`)."""
    collection = store.open_collection(store.open_client())
    model = collection.metadata["embed_model"]
    if model != EMBED_MODEL:
        raise SystemExit(f"Index was built with {model}, but EMBED_MODEL is {EMBED_MODEL}. Re-run `index`.")
    return store.search(collection, embed([query], model=model)[0], k=k)


def cmd_search(args):
    t0 = time.perf_counter()
    hits = retrieve(args.query, args.k)
    t1 = time.perf_counter()
    for rank, h in enumerate(hits, 1):
        snippet = " ".join(h["text"].split())[:90]
        print(f"#{rank}  dist {h['distance']:.3f}  (sim {1 - h['distance']:.3f})  "
              f"{h['source']}#{h['chunk_index']}  {snippet}")
    print(f"retrieval {(t1 - t0) * 1000:.0f} ms")


def cmd_ask(args):
    t0 = time.perf_counter()
    hits = retrieve(args.question, args.k)
    t1 = time.perf_counter()
    messages = build_messages(args.question, hits)

    if args.show_prompt:
        for m in messages:
            print(f"===== {m['role']} =====\n{m['content']}")
        print("===== answer =====")

    first_token = None
    for part in chat_stream(messages, model=args.model):
        if first_token is None:
            first_token = time.perf_counter()
        print(part["message"]["content"], end="", flush=True)
        stats = part  # the last object (done: true) carries the stats
    t2 = time.perf_counter()
    print()

    # The harness knows exactly what it sent; this list doesn't depend on the model.
    print("\nContext sent to the model:")
    for i, h in enumerate(hits, 1):
        print(f"  [{i}] {h['source']}#{h['chunk_index']}  (sim {1 - h['distance']:.3f})")

    s = 1e9  # Ollama reports durations in nanoseconds
    print(f"\n{args.model}, k={args.k}: retrieval {(t1 - t0) * 1000:.0f} ms, "
          f"first token {first_token - t1:.1f} s, total {t2 - t0:.1f} s")
    print(f"  load {stats['load_duration'] / s:.1f} s | "
          f"prompt {stats['prompt_eval_count']} tok in {stats['prompt_eval_duration'] / s:.1f} s "
          f"({stats.get('prompt_eval_cached_count', 0)} cached) | "
          f"answer {stats['eval_count']} tok in {stats['eval_duration'] / s:.1f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index").set_defaults(func=cmd_index)

    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("ask")
    p.add_argument("question")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--model", default=CHAT_MODEL)
    p.add_argument("--show-prompt", action="store_true")
    p.set_defaults(func=cmd_ask)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

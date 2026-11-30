"""RAG command line.

  .venv/bin/python rag.py index            (re)build chroma_db/ from docs/
  .venv/bin/python rag.py search "<query>" [--k 5]
"""

import argparse
import time

from rag import store
from rag.chunking import load_documents, make_chunks, split_paragraphs
from rag.embeddings import EMBED_MODEL, embed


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


def cmd_search(args):
    collection = store.open_collection(store.open_client())
    model = collection.metadata["embed_model"]
    if model != EMBED_MODEL:
        raise SystemExit(f"Index was built with {model}, but EMBED_MODEL is {EMBED_MODEL}. Re-run `index`.")
    t0 = time.perf_counter()
    query_vector = embed([args.query], model=model)[0]
    t1 = time.perf_counter()
    hits = store.search(collection, query_vector, k=args.k)
    t2 = time.perf_counter()
    for rank, h in enumerate(hits, 1):
        snippet = " ".join(h["text"].split())[:90]
        print(f"#{rank}  dist {h['distance']:.3f}  (sim {1 - h['distance']:.3f})  "
              f"{h['source']}#{h['chunk_index']}  {snippet}")
    print(f"embed query {(t1 - t0) * 1000:.0f} ms, search {(t2 - t1) * 1000:.1f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("index").set_defaults(func=cmd_index)
    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(func=cmd_search)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

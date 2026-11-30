"""Stage 2: how chunking choices change what retrieval finds.

usage:
  python3 lab/02_chunking.py stats                      # chunk count and lengths per strategy
  python3 lab/02_chunking.py show <file> <strategy>     # print the chunks of one document
  python3 lab/02_chunking.py search "<query>" [--prefix] # top results for every strategy
"""

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "import rag" works

from rag.chunking import load_documents, make_chunks, split_fixed, split_paragraphs
from rag.embeddings import cosine, embed

# name -> (splitter function, its parameters)
STRATEGIES = {
    "fixed-200-0":   (split_fixed, {"size": 200, "overlap": 0}),
    "fixed-200-50":  (split_fixed, {"size": 200, "overlap": 50}),
    "fixed-500-100": (split_fixed, {"size": 500, "overlap": 100}),
    "paragraph":     (split_paragraphs, {}),
}


def chunks_for(strategy, documents):
    splitter, params = STRATEGIES[strategy]
    return make_chunks(documents, splitter, **params)


def one_line(text, width=110):
    """Show a chunk on a single line, so where it starts and ends is visible."""
    flat = text.replace("\n", " ⏎ ")
    return flat if len(flat) <= width else flat[:width - 3] + "..."


def run_stats(documents):
    total = sum(len(d["text"]) for d in documents)
    print(f"{len(documents)} documents, {total} characters\n")
    print(f"{'strategy':<15}{'chunks':>7}{'min':>6}{'avg':>6}{'max':>6}{'stored chars':>14}")
    for name in STRATEGIES:
        lengths = [len(c["text"]) for c in chunks_for(name, documents)]
        print(f"{name:<15}{len(lengths):>7}{min(lengths):>6}{statistics.mean(lengths):>6.0f}"
              f"{max(lengths):>6}{sum(lengths):>14}")


def run_show(documents, source, strategy):
    for c in chunks_for(strategy, [d for d in documents if d["source"] == source]):
        print(f"--- {c['source']} #{c['chunk_index']} ({len(c['text'])} chars) ---")
        print(c["text"])
    print("---")


def run_search(documents, query, use_prefix, k=3):
    doc_prefix, query_prefix = ("search_document: ", "search_query: ") if use_prefix else ("", "")
    query_vec = embed([query_prefix + query])[0]
    print(f'Q: "{query}"   (nomic prefixes: {"on" if use_prefix else "off"})\n')
    for name in STRATEGIES:
        chunks = chunks_for(name, documents)
        t0 = time.perf_counter()
        vectors = embed([doc_prefix + c["text"] for c in chunks])
        ms = (time.perf_counter() - t0) * 1000
        ranked = sorted(zip((cosine(query_vec, v) for v in vectors), chunks),
                        key=lambda pair: -pair[0])
        print(f"[{name}]  {len(chunks)} chunks embedded in {ms:.0f} ms")
        for score, c in ranked[:k]:
            print(f"  {score:.2f}  {c['source']}#{c['chunk_index']}: {one_line(c['text'])}")
        print()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    command = args[0] if args else "stats"
    docs = load_documents(Path(__file__).resolve().parent.parent / "docs")
    if command == "show":
        run_show(docs, args[1], args[2] if len(args) > 2 else "paragraph")
    elif command == "search":
        run_search(docs, args[1], use_prefix="--prefix" in sys.argv)
    else:
        run_stats(docs)

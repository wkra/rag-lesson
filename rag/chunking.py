"""Loading documents and splitting them into chunks.

A chunk is a dict: {"text": ..., "source": "vacation.md", "chunk_index": 0}.
The text is what gets embedded; the metadata says where it came from.
"""

from pathlib import Path


def load_documents(folder="docs"):
    """Read every .md file in a folder. Returns [{"source": filename, "text": content}]."""
    return [{"source": p.name, "text": p.read_text(encoding="utf-8")}
            for p in sorted(Path(folder).glob("*.md"))]


def split_fixed(text, size=500, overlap=100):
    """Cut text every `size` characters; each piece starts `overlap` chars before the previous ended.

    Knows nothing about words or sentences, so it can cut in the middle of either.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    step = size - overlap
    pieces = []
    for start in range(0, len(text), step):
        pieces.append(text[start:start + size])
        if start + size >= len(text):  # this piece already reached the end
            break
    return pieces


def split_paragraphs(text):
    """Split on blank lines. A Markdown heading is glued to the paragraph that follows it.

    A heading alone ("## Carrying over unused days") has the right keywords but no answer,
    so as a separate chunk it would win searches and then give the LLM nothing to work with.
    """
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    pieces, heading = [], ""
    for block in blocks:
        if block.startswith("#") and "\n" not in block:
            heading += block + "\n"          # remember it (headings can stack: "#" then "##")
        else:
            pieces.append(heading + block)
            heading = ""
    if heading:                              # a heading at the very end, with nothing after it
        pieces.append(heading.strip())
    return pieces


def make_chunks(documents, splitter, **params):
    """Apply a splitter to every document and attach metadata to each piece."""
    chunks = []
    for doc in documents:
        for i, piece in enumerate(splitter(doc["text"], **params)):
            chunks.append({"text": piece, "source": doc["source"], "chunk_index": i})
    return chunks

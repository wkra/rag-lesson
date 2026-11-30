"""Storing chunks and their vectors in Chroma (file mode, in chroma_db/).

We compute embeddings ourselves (rag/embeddings.py) and hand Chroma ready vectors.
Chroma only stores them and finds the nearest ones.
"""

import chromadb
from chromadb.config import Settings

DB_PATH = "chroma_db"
COLLECTION = "handbook"


def open_client(path=DB_PATH):
    """Open (or create) the database folder. Telemetry is switched off explicitly.

    In chromadb 1.5.9 the telemetry client is a no-op anyway, but the flag still
    defaults to True. Setting it costs nothing and protects us if a future version changes.
    """
    return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))


def rebuild_collection(client, chunks, vectors, model):
    """Drop the old collection and store every chunk with its vector and metadata.

    Rebuilding from scratch is the simplest way to keep the DB in sync with docs/.
    The embedder's name goes into the collection metadata: these vectors only make
    sense next to query vectors from the same model.
    """
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(
        COLLECTION,
        embedding_function=None,                      # never embed for us (default would be MiniLM)
        configuration={"hnsw": {"space": "cosine"}},  # distance = 1 - cosine similarity
        metadata={"embed_model": model},
    )
    collection.add(
        ids=[f"{c['source']}#{c['chunk_index']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=vectors,
        metadatas=[{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks],
    )
    return collection


def open_collection(client):
    """Open the existing collection (fails if `index` hasn't been run yet)."""
    return client.get_collection(COLLECTION, embedding_function=None)


def search(collection, query_vector, k=5):
    """Return the k nearest chunks: [{"text", "source", "chunk_index", "distance"}], closest first."""
    res = collection.query(query_embeddings=[query_vector], n_results=k)
    # Chroma returns one list per query; we sent one query, so take element [0].
    return [{"text": text, **meta, "distance": dist}
            for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]

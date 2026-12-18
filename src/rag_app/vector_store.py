from pathlib import Path

import chromadb
from chromadb.config import Settings

from rag_app.text_chunker import TextChunk

CHROMA_DB_PATH = Path(__file__).resolve().parents[2] / "chroma"
COLLECTION_NAME = "pdf_chunks"


def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def save_embeddings_to_DB(
    chunks: list[TextChunk],
    vectors: list[list[float]],
) -> int:
    if len(chunks) != len(vectors):
        raise ValueError("Each text chunk must have exactly one embedding.")
    if not chunks:
        return 0

    dimensions = {len(vector) for vector in vectors}
    if 0 in dimensions or len(dimensions) != 1:
        raise ValueError("All embeddings must have the same non-zero dimensions.")

    collection = get_collection()
    sources = sorted({chunk.source for chunk in chunks})
    collection.delete(where={"source": {"$in": sources}})
    collection.add(
        ids=[f"{chunk.source}:{index}" for index, chunk in enumerate(chunks)],
        embeddings=vectors,
        documents=[chunk.text for chunk in chunks],
        metadatas=[
            {"source": chunk.source, "page_number": chunk.page_number}
            for chunk in chunks
        ],
    )
    return len(chunks)

from dataclasses import dataclass

from rag_app.embeddings import embed_texts
from rag_app.vector_store import get_collection


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    page_number: int
    cosine_distance: float


def retrieve_chunks(question: str, top_k: int = 3) -> list[RetrievedChunk]:
    question = question.strip()
    if not question:
        raise ValueError("Enter a question or search phrase.")
    if top_k < 1:
        raise ValueError("top_k must be at least one.")

    collection = get_collection()
    collection_size = collection.count()
    if collection_size == 0:
        return []

    question_vector = embed_texts([question])[0]
    results = collection.query(
        query_embeddings=[question_vector],
        n_results=min(top_k, collection_size),
        include=["documents", "metadatas", "distances"],
    )

    documents = results["documents"]
    metadatas = results["metadatas"]
    distances = results["distances"]
    if documents is None or metadatas is None or distances is None:
        raise RuntimeError("Chroma returned incomplete search results.")
    if not documents or not metadatas or not distances:
        return []

    matches = []
    for document, metadata, distance in zip(
        documents[0],
        metadatas[0],
        distances[0],
        strict=True,
    ):
        if document is None or metadata is None or distance is None:
            raise RuntimeError("Chroma returned an incomplete search result.")

        source = metadata.get("source")
        page_number = metadata.get("page_number")
        if not isinstance(source, str) or not isinstance(page_number, int):
            raise RuntimeError("A stored chunk is missing its source metadata.")

        matches.append(
            RetrievedChunk(
                text=document,
                source=source,
                page_number=page_number,
                cosine_distance=distance,
            )
        )

    return matches

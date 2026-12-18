from __future__ import annotations

import os
from functools import lru_cache
from typing import TYPE_CHECKING

from openai import OpenAI
import requests

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL = "text-embedding-3-small"
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"


def get_openai_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("Set the OPENAI_API_KEY environment variable first.")

    return OpenAI(api_key=api_key)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    client = get_openai_client()
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    indexed_embeddings = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in indexed_embeddings]


@lru_cache(maxsize=1)
def _load_local_model() -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(LOCAL_EMBEDDING_MODEL)


def embed_texts_locally(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    model = _load_local_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [[float(value) for value in vector] for vector in vectors]


def embed_texts_with_ollama(
    texts: list[str],
    model: str = OLLAMA_EMBEDDING_MODEL,
    base_url: str = OLLAMA_BASE_URL,
) -> list[list[float]]:
    if not texts:
        return []

    response = requests.post(
        f"{base_url.rstrip('/')}/api/embed",
        json={"model": model, "input": texts},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()

    if not isinstance(payload, dict):
        raise ValueError("Ollama returned an invalid embedding response.")

    vectors = payload.get("embeddings")
    if (
        not isinstance(vectors, list)
        or len(vectors) != len(texts)
        or any(
            not isinstance(vector, list)
            or not vector
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in vector
            )
            for vector in vectors
        )
    ):
        raise ValueError("Ollama returned an invalid embedding response.")

    return [[float(value) for value in vector] for vector in vectors]

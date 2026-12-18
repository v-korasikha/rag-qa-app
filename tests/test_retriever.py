import unittest
from unittest.mock import patch
from uuid import uuid4

import chromadb

from rag_app.retriever import RetrievedChunk, retrieve_chunks


class RetrieveChunksTests(unittest.TestCase):
    @patch("rag_app.retriever.get_collection")
    @patch("rag_app.retriever.embed_texts")
    def test_embeds_question_and_returns_ranked_chunks(
        self,
        embed_texts,
        get_collection,
    ):
        collection = get_collection.return_value
        collection.count.return_value = 5
        collection.query.return_value = {
            "documents": [["Best match", "Next match"]],
            "metadatas": [
                [
                    {"source": "guide.pdf", "page_number": 2},
                    {"source": "notes.pdf", "page_number": 4},
                ]
            ],
            "distances": [[0.12, 0.41]],
        }
        embed_texts.return_value = [[0.1, 0.2]]

        matches = retrieve_chunks("  How does retrieval work?  ", top_k=2)

        embed_texts.assert_called_once_with(["How does retrieval work?"])
        collection.query.assert_called_once_with(
            query_embeddings=[[0.1, 0.2]],
            n_results=2,
            include=["documents", "metadatas", "distances"],
        )
        self.assertEqual(
            matches,
            [
                RetrievedChunk("Best match", "guide.pdf", 2, 0.12),
                RetrievedChunk("Next match", "notes.pdf", 4, 0.41),
            ],
        )

    @patch("rag_app.retriever.get_collection")
    @patch("rag_app.retriever.embed_texts")
    def test_does_not_embed_question_when_collection_is_empty(
        self,
        embed_texts,
        get_collection,
    ):
        get_collection.return_value.count.return_value = 0

        self.assertEqual(retrieve_chunks("question"), [])
        embed_texts.assert_not_called()

    def test_rejects_empty_question(self):
        with self.assertRaisesRegex(ValueError, "Enter a question"):
            retrieve_chunks("   ")

    def test_rejects_non_positive_top_k(self):
        with self.assertRaisesRegex(ValueError, "top_k"):
            retrieve_chunks("question", top_k=0)

    @patch("rag_app.retriever.embed_texts", return_value=[[1.0, 0.0]])
    @patch("rag_app.retriever.get_collection")
    def test_queries_chroma_and_returns_closest_chunk(
        self,
        get_collection,
        embed_texts,
    ):
        client = chromadb.EphemeralClient(
            settings=chromadb.config.Settings(anonymized_telemetry=False)
        )
        collection = client.create_collection(
            name=f"retrieval-{uuid4().hex}",
            metadata={"hnsw:space": "cosine"},
        )
        collection.add(
            ids=["match", "other"],
            embeddings=[[1.0, 0.0], [0.0, 1.0]],
            documents=["Closest passage", "Unrelated passage"],
            metadatas=[
                {"source": "guide.pdf", "page_number": 1},
                {"source": "notes.pdf", "page_number": 3},
            ],
        )
        get_collection.return_value = collection

        matches = retrieve_chunks("find this passage", top_k=1)

        embed_texts.assert_called_once_with(["find this passage"])
        self.assertEqual(
            matches,
            [RetrievedChunk("Closest passage", "guide.pdf", 1, 0.0)],
        )


if __name__ == "__main__":
    unittest.main()

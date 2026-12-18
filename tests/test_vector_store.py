import unittest
from unittest.mock import patch

import chromadb

from rag_app.text_chunker import TextChunk
from rag_app.vector_store import (
    CHROMA_DB_PATH,
    COLLECTION_NAME,
    save_embeddings_to_DB,
)


class SaveEmbeddingsToDBTests(unittest.TestCase):
    def test_stores_vectors_and_replaces_chunks_for_selected_sources(self):
        client = chromadb.EphemeralClient(
            settings=chromadb.config.Settings(anonymized_telemetry=False)
        )
        with patch(
            "rag_app.vector_store.chromadb.PersistentClient",
            return_value=client,
        ) as persistent_client:
            save_embeddings_to_DB(
                [
                    TextChunk("First section", "guide.pdf", 1),
                    TextChunk("Second section", "guide.pdf", 2),
                    TextChunk("Other document", "other.pdf", 1),
                ],
                [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            )
            save_embeddings_to_DB(
                [TextChunk("Updated section", "guide.pdf", 1)],
                [[0.7, 0.8]],
            )
            persistent_client.assert_called_with(
                path=str(CHROMA_DB_PATH),
                settings=chromadb.config.Settings(anonymized_telemetry=False),
            )

        collection = client.get_collection(name=COLLECTION_NAME)
        stored = collection.get(include=["documents", "metadatas", "embeddings"])

        stored_by_id = {
            chunk_id: {
                "document": document,
                "metadata": metadata,
                "embedding": embedding,
            }
            for chunk_id, document, metadata, embedding in zip(
                stored["ids"],
                stored["documents"],
                stored["metadatas"],
                stored["embeddings"],
            )
        }

        self.assertEqual(set(stored_by_id), {"guide.pdf:0", "other.pdf:2"})
        self.assertEqual(stored_by_id["guide.pdf:0"]["document"], "Updated section")
        self.assertEqual(
            stored_by_id["guide.pdf:0"]["metadata"],
            {"source": "guide.pdf", "page_number": 1},
        )
        for actual, expected in zip(
            stored_by_id["guide.pdf:0"]["embedding"].tolist(),
            [0.7, 0.8],
        ):
            self.assertAlmostEqual(actual, expected, places=6)
        self.assertEqual(stored_by_id["other.pdf:2"]["document"], "Other document")

    def test_rejects_mismatched_chunk_and_embedding_counts(self):
        with self.assertRaisesRegex(ValueError, "exactly one embedding"):
            save_embeddings_to_DB(
                [TextChunk("A section", "guide.pdf", 1)],
                [],
            )


if __name__ == "__main__":
    unittest.main()

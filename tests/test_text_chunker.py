import unittest

from rag_app.text_chunker import TextChunk, chunk_page


class ChunkPageTests(unittest.TestCase):
    def test_splits_text_with_overlap_and_preserves_page_metadata(self):
        chunks = chunk_page(
            "abcdefghijkl",
            source="notes.pdf",
            page_number=2,
            chunk_size=8,
            chunk_overlap=2,
        )

        self.assertEqual(
            chunks,
            [
                TextChunk("abcdefgh", "notes.pdf", 2),
                TextChunk("ghijkl", "notes.pdf", 2),
            ],
        )

    def test_returns_no_chunks_for_empty_text(self):
        self.assertEqual(chunk_page("", "notes.pdf", 1), [])

    def test_rejects_overlap_equal_to_chunk_size(self):
        with self.assertRaises(ValueError):
            chunk_page("text", "notes.pdf", 1, chunk_size=5, chunk_overlap=5)


if __name__ == "__main__":
    unittest.main()

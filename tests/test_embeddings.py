import os
import unittest
from unittest.mock import Mock, patch

from rag_app.embeddings import (
    EMBEDDING_MODEL,
    OLLAMA_BASE_URL,
    OLLAMA_EMBEDDING_MODEL,
    embed_texts,
    embed_texts_locally,
    embed_texts_with_ollama,
)


class EmbedTextsTests(unittest.TestCase):
    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"})
    @patch("rag_app.embeddings.OpenAI")
    def test_returns_vectors_in_input_order(self, openai_client):
        openai_client.return_value.embeddings.create.return_value.data = [
            Mock(index=1, embedding=[3.0, 4.0]),
            Mock(index=0, embedding=[1.0, 2.0]),
        ]

        vectors = embed_texts(["first chunk", "second chunk"])

        self.assertEqual(vectors, [[1.0, 2.0], [3.0, 4.0]])
        openai_client.return_value.embeddings.create.assert_called_once_with(
            model=EMBEDDING_MODEL,
            input=["first chunk", "second chunk"],
        )

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    @patch("rag_app.embeddings.OpenAI")
    def test_requires_an_api_key(self, openai_client):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            embed_texts(["a chunk"])

        openai_client.assert_not_called()

    @patch("rag_app.embeddings.OpenAI")
    def test_empty_input_does_not_call_openai(self, openai_client):
        self.assertEqual(embed_texts([]), [])
        openai_client.assert_not_called()

    @patch("rag_app.embeddings._load_local_model")
    def test_local_method_returns_vectors_from_sentence_transformer(self, load_model):
        load_model.return_value.encode.return_value = [
            [0.1, 0.2],
            [0.3, 0.4],
        ]

        vectors = embed_texts_locally(["first chunk", "second chunk"])

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        load_model.return_value.encode.assert_called_once_with(
            ["first chunk", "second chunk"],
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    @patch("rag_app.embeddings._load_local_model")
    def test_local_method_skips_model_loading_for_empty_input(self, load_model):
        self.assertEqual(embed_texts_locally([]), [])
        load_model.assert_not_called()

    @patch("rag_app.embeddings.requests.post")
    def test_ollama_method_returns_vectors(self, post):
        response = post.return_value
        response.json.return_value = {
            "embeddings": [[0.1, 0.2], [0.3, 0.4]],
        }

        vectors = embed_texts_with_ollama(["first chunk", "second chunk"])

        self.assertEqual(vectors, [[0.1, 0.2], [0.3, 0.4]])
        post.assert_called_once_with(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={
                "model": OLLAMA_EMBEDDING_MODEL,
                "input": ["first chunk", "second chunk"],
            },
            timeout=60,
        )
        response.raise_for_status.assert_called_once_with()

    @patch("rag_app.embeddings.requests.post")
    def test_ollama_method_rejects_invalid_response(self, post):
        post.return_value.json.return_value = {"embeddings": [[0.1]]}

        with self.assertRaisesRegex(ValueError, "invalid embedding response"):
            embed_texts_with_ollama(["first chunk", "second chunk"])

        post.return_value.raise_for_status.assert_called_once_with()

    @patch("rag_app.embeddings.requests.post")
    def test_ollama_method_skips_request_for_empty_input(self, post):
        self.assertEqual(embed_texts_with_ollama([]), [])
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()

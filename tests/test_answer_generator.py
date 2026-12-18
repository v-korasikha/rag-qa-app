import unittest
from unittest.mock import patch

from rag_app.answer_generator import (
    ANSWER_INSTRUCTIONS,
    CHAT_MODEL,
    generate_answer,
)
from rag_app.retriever import RetrievedChunk


class GenerateAnswerTests(unittest.TestCase):
    @patch("rag_app.answer_generator.get_openai_client")
    def test_sends_question_and_sources_to_openai(self, get_client):
        get_client.return_value.responses.create.return_value.output_text = (
            "The document says retrieval finds relevant passages "
            "[guide.pdf, p. 2]."
        )
        chunks = [RetrievedChunk("Relevant text", "guide.pdf", 2, 0.1)]

        answer = generate_answer("What is retrieval?", chunks)

        self.assertIn("[guide.pdf, p. 2]", answer)
        get_client.return_value.responses.create.assert_called_once_with(
            model=CHAT_MODEL,
            instructions=ANSWER_INSTRUCTIONS,
            input=(
                "Question: What is retrieval?\n\n"
                "Retrieved passages:\n"
                "Source: guide.pdf, page 2\nRelevant text"
            ),
        )

    @patch("rag_app.answer_generator.get_openai_client")
    def test_rejects_empty_question_or_passages(self, get_client):
        with self.assertRaisesRegex(ValueError, "Enter a question"):
            generate_answer("   ", [RetrievedChunk("Text", "guide.pdf", 1, 0.1)])
        with self.assertRaisesRegex(ValueError, "Retrieve relevant chunks"):
            generate_answer("Question", [])

        get_client.assert_not_called()

    @patch("rag_app.answer_generator.get_openai_client")
    def test_rejects_empty_model_response(self, get_client):
        get_client.return_value.responses.create.return_value.output_text = " "

        with self.assertRaisesRegex(RuntimeError, "empty answer"):
            generate_answer(
                "Question",
                [RetrievedChunk("Text", "guide.pdf", 1, 0.1)],
            )


if __name__ == "__main__":
    unittest.main()

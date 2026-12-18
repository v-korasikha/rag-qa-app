import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rag_app.retrieval_evaluation import (
    EvaluationQuestion,
    EvaluationSet,
    evaluate_retrieval,
    load_evaluation_set,
)
from rag_app.retriever import RetrievedChunk


class LoadEvaluationSetTests(unittest.TestCase):
    def test_loads_answerable_and_unanswerable_questions(self):
        evaluation_data = {
            "source_pdf": "book.pdf",
            "questions": [
                {
                    "id": "q1",
                    "question": "What is the answer?",
                    "answerable": True,
                    "expected_evidence": [{"pages": [2, 3]}],
                },
                {
                    "id": "q2",
                    "question": "What is not in the book?",
                    "answerable": False,
                    "expected_evidence": [],
                },
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.json"
            path.write_text(json.dumps(evaluation_data), encoding="utf-8")

            evaluation_set = load_evaluation_set(path)

        self.assertEqual(evaluation_set.source_pdf, "book.pdf")
        self.assertEqual(len(evaluation_set.questions), 2)
        self.assertEqual(evaluation_set.questions[0].expected_pages, frozenset({2, 3}))
        self.assertFalse(evaluation_set.questions[1].answerable)

    def test_requires_at_least_one_answerable_question(self):
        evaluation_data = {
            "source_pdf": "book.pdf",
            "questions": [
                {
                    "id": "q1",
                    "question": "What is not in the book?",
                    "answerable": False,
                    "expected_evidence": [],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.json"
            path.write_text(json.dumps(evaluation_data), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "answerable question"):
                load_evaluation_set(path)


class EvaluateRetrievalTests(unittest.TestCase):
    @patch("rag_app.retrieval_evaluation.retrieve_chunks")
    def test_hit_requires_expected_source_and_page(self, retrieve_chunks):
        answerable = EvaluationQuestion(
            id="q1",
            question="Find a fact",
            answerable=True,
            expected_pages=frozenset({2}),
        )
        answerable_match = EvaluationQuestion(
            id="q2",
            question="Find another fact",
            answerable=True,
            expected_pages=frozenset({3, 5}),
        )
        unanswerable = EvaluationQuestion(
            id="q3",
            question="Find an absent fact",
            answerable=False,
            expected_pages=frozenset(),
        )
        evaluation_set = EvaluationSet(
            source_pdf="book.pdf",
            questions=[answerable, answerable_match, unanswerable],
        )
        retrieve_chunks.side_effect = [
            [
                RetrievedChunk("wrong source", "other.pdf", 2, 0.1),
                RetrievedChunk("wrong page", "book.pdf", 4, 0.2),
            ],
            [
                RetrievedChunk("relevant page", "book.pdf", 3, 0.25),
                RetrievedChunk("duplicate page", "book.pdf", 3, 0.3),
                RetrievedChunk("another relevant page", "book.pdf", 5, 0.35),
            ],
            [RetrievedChunk("unrelated result", "book.pdf", 4, 0.3)],
        ]

        results = evaluate_retrieval(evaluation_set, top_k=3)

        self.assertIs(results[0].hit, False)
        self.assertEqual(results[0].precision_at_k, 0.0)
        self.assertEqual(results[0].recall_at_k, 0.0)
        self.assertIs(results[1].hit, True)
        self.assertAlmostEqual(results[1].precision_at_k, 2 / 3)
        self.assertEqual(results[1].recall_at_k, 1.0)
        self.assertIsNone(results[2].hit)
        self.assertIsNone(results[2].precision_at_k)
        self.assertIsNone(results[2].recall_at_k)
        self.assertEqual(retrieve_chunks.call_count, 3)
        retrieve_chunks.assert_any_call("Find a fact", top_k=3)
        retrieve_chunks.assert_any_call("Find another fact", top_k=3)
        retrieve_chunks.assert_any_call("Find an absent fact", top_k=3)

    def test_rejects_non_positive_top_k(self):
        evaluation_set = EvaluationSet(source_pdf="book.pdf", questions=[])

        with self.assertRaisesRegex(ValueError, "top_k"):
            evaluate_retrieval(evaluation_set, top_k=0)


if __name__ == "__main__":
    unittest.main()

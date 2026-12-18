import json
from dataclasses import dataclass
from pathlib import Path

from rag_app.retriever import RetrievedChunk, retrieve_chunks
from rag_app.vector_store import get_collection

DEFAULT_TOP_K = 3
EVALUATION_FILE = (
    Path(__file__).resolve().parents[2] / "evaluation" / "rag_questions.json"
)


@dataclass(frozen=True)
class EvaluationQuestion:
    id: str
    question: str
    answerable: bool
    expected_pages: frozenset[int]


@dataclass(frozen=True)
class EvaluationSet:
    source_pdf: str
    questions: list[EvaluationQuestion]


@dataclass(frozen=True)
class RetrievalEvaluationResult:
    question: EvaluationQuestion
    matches: list[RetrievedChunk]
    hit: bool | None
    precision_at_k: float | None
    recall_at_k: float | None


def load_evaluation_set(path: Path = EVALUATION_FILE) -> EvaluationSet:
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Evaluation file is not valid JSON: {path}") from error

    if not isinstance(data, dict):
        raise ValueError("Evaluation file must contain a JSON object.")

    source_pdf = data.get("source_pdf")
    raw_questions = data.get("questions")
    if not isinstance(source_pdf, str) or not source_pdf.strip():
        raise ValueError("Evaluation file must include a non-empty source_pdf.")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("Evaluation file must include a non-empty questions list.")

    questions: list[EvaluationQuestion] = []
    question_ids: set[str] = set()
    for index, raw_question in enumerate(raw_questions, start=1):
        if not isinstance(raw_question, dict):
            raise ValueError(f"Question {index} must be a JSON object.")

        question_id = raw_question.get("id")
        question = raw_question.get("question")
        answerable = raw_question.get("answerable")
        raw_evidence = raw_question.get("expected_evidence")
        if not isinstance(question_id, str) or not question_id.strip():
            raise ValueError(f"Question {index} must include a non-empty id.")
        if question_id in question_ids:
            raise ValueError(f"Duplicate question id: {question_id}")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Question {question_id} must include question text.")
        if not isinstance(answerable, bool):
            raise ValueError(f"Question {question_id} must include answerable.")
        if not isinstance(raw_evidence, list):
            raise ValueError(
                f"Question {question_id} must include an expected_evidence list."
            )

        expected_pages: set[int] = set()
        for evidence in raw_evidence:
            if not isinstance(evidence, dict):
                raise ValueError(
                    f"Question {question_id} has an invalid evidence entry."
                )
            raw_pages = evidence.get("pages")
            if not isinstance(raw_pages, list):
                raise ValueError(
                    f"Question {question_id} evidence must include a pages list."
                )
            pages = [
                page
                for page in raw_pages
                if isinstance(page, int) and not isinstance(page, bool) and page > 0
            ]
            if len(pages) != len(raw_pages):
                raise ValueError(
                    f"Question {question_id} pages must be positive integers."
                )
            expected_pages.update(pages)

        if answerable and not expected_pages:
            raise ValueError(
                f"Answerable question {question_id} must have expected pages."
            )
        if not answerable and expected_pages:
            raise ValueError(
                f"Unanswerable question {question_id} cannot have expected pages."
            )

        question_ids.add(question_id)
        questions.append(
            EvaluationQuestion(
                id=question_id,
                question=question,
                answerable=answerable,
                expected_pages=frozenset(expected_pages),
            )
        )

    if not any(question.answerable for question in questions):
        raise ValueError("Evaluation file must include an answerable question.")

    return EvaluationSet(source_pdf=source_pdf, questions=questions)


def evaluate_retrieval(
    evaluation_set: EvaluationSet,
    top_k: int = DEFAULT_TOP_K,
) -> list[RetrievalEvaluationResult]:
    if top_k < 1:
        raise ValueError("top_k must be at least one.")

    results: list[RetrievalEvaluationResult] = []
    for question in evaluation_set.questions:
        matches = retrieve_chunks(question.question, top_k=top_k)
        hit = None
        precision_at_k = None
        recall_at_k = None
        if question.answerable:
            relevant_pages = {
                match.page_number
                for match in matches
                if match.source == evaluation_set.source_pdf
                and match.page_number in question.expected_pages
            }
            hit = bool(relevant_pages)
            precision_at_k = len(relevant_pages) / top_k
            recall_at_k = len(relevant_pages) / len(question.expected_pages)
        results.append(
            RetrievalEvaluationResult(
                question=question,
                matches=matches,
                hit=hit,
                precision_at_k=precision_at_k,
                recall_at_k=recall_at_k,
            )
        )
    return results


def main() -> None:
    evaluation_set = load_evaluation_set()
    if get_collection().count() == 0:
        raise SystemExit(
            "The vector store is empty. Index the source PDF in the app first."
        )

    results = evaluate_retrieval(evaluation_set)
    for result in results:
        expected = ", ".join(str(page) for page in sorted(result.question.expected_pages))
        retrieved = ", ".join(
            f"{match.source} p.{match.page_number}" for match in result.matches
        )
        if result.hit is None:
            status = "unanswerable (not scored)"
        else:
            if result.precision_at_k is None or result.recall_at_k is None:
                raise RuntimeError("An answerable result is missing its metrics.")
            status = (
                f"{'hit' if result.hit else 'miss'}; "
                f"Precision@{DEFAULT_TOP_K}={result.precision_at_k:.2f}; "
                f"Recall@{DEFAULT_TOP_K}={result.recall_at_k:.2f}"
            )
        print(
            f"{result.question.id}: {status}; "
            f"expected pages [{expected or 'none'}]; "
            f"retrieved [{retrieved or 'none'}]"
        )

    answerable_results = [result for result in results if result.hit is not None]
    precision_values: list[float] = []
    recall_values: list[float] = []
    for result in answerable_results:
        if result.precision_at_k is None or result.recall_at_k is None:
            raise RuntimeError("An answerable result is missing its metrics.")
        precision_values.append(result.precision_at_k)
        recall_values.append(result.recall_at_k)

    hit_count = sum(result.hit is True for result in answerable_results)
    hit_rate = hit_count / len(answerable_results)
    mean_precision = sum(precision_values) / len(precision_values)
    mean_recall = sum(recall_values) / len(recall_values)
    print(
        f"\nHit@{DEFAULT_TOP_K}: {hit_count}/{len(answerable_results)} "
        f"({hit_rate:.0%}); "
        f"mean Precision@{DEFAULT_TOP_K}: {mean_precision:.2f}; "
        f"mean Recall@{DEFAULT_TOP_K}: {mean_recall:.2f}"
    )


if __name__ == "__main__":
    main()

"""Sanity tests for Phase 7 evaluation dataset and helper functions."""

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.retrieval.hybrid import RetrievedChunk  # noqa: E402
from eval.run_retrieval_eval import _is_match  # noqa: E402
from eval.run_stt_eval import _normalize_text  # noqa: E402


def test_eval_questions_dataset_structure() -> None:
    """Verify eval/questions.json contains 50+ questions across all required categories."""
    questions_path = BACKEND_DIR / "eval" / "questions.json"
    items = json.loads(questions_path.read_text(encoding="utf-8"))

    assert len(items) >= 50
    categories = {item["category"] for item in items}
    assert {"factual", "multi_chunk", "follow_up", "out_of_scope"}.issubset(categories)
    oos = [item for item in items if item["category"] == "out_of_scope"]
    assert len(oos) >= 10


def test_eval_match_and_text_normalization() -> None:
    """Verify substring normalization handles PDF line wraps and punctuation."""
    chunk = RetrievedChunk(
        id="d1:0",
        doc_id="d1",
        file_name="acme_employee_handbook.pdf",
        page=4,
        chunk_index=0,
        text="Home internet\nreimbursement is capped at $75 per\nmonth.",
        score=0.9,
    )
    case = {
        "category": "factual",
        "expected_file": "acme_employee_handbook.pdf",
        "expected_page": 4,
        "expected_substrings": ["$75 per month"],
    }
    assert _is_match(chunk, case) is True
    assert _normalize_text("Hello, World!") == "hello world"

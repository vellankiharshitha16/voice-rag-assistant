"""RAGAS end-to-end generation evaluation (faithfulness, answer relevancy, context recall)."""

import asyncio
import json
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings  # noqa: E402
from app.ingestion.indexer import DocumentIndexer  # noqa: E402
from app.llm.base import LLMMessage  # noqa: E402
from app.llm.generator import RAGGenerator, create_llm_provider  # noqa: E402
from app.retrieval.bm25 import BM25Index  # noqa: E402
from app.retrieval.hybrid import Retriever  # noqa: E402
from app.retrieval.query_rewriter import QueryRewriter  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from app.retrieval.vector_store import ChromaVectorStore, SentenceTransformerEmbedder  # noqa: E402


def _has_live_llm(settings: Settings) -> bool:
    if settings.LLM_PROVIDER == "gemini":
        return bool(settings.GEMINI_API_KEY.strip())
    if settings.LLM_PROVIDER == "openai":
        return bool(settings.OPENAI_API_KEY.strip())
    if settings.LLM_PROVIDER == "anthropic":
        return bool(settings.ANTHROPIC_API_KEY.strip())
    if settings.LLM_PROVIDER == "ollama":
        import httpx

        try:
            resp = httpx.get(f"{settings.OLLAMA_URL.rstrip('/')}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            return False
    return False


async def run_ragas_eval(
    docs_dir: Path | None = None,
    questions_path: Path | None = None,
) -> dict[str, object]:
    """Run RAGAS evaluation when a live LLM is configured; report status cleanly otherwise."""
    settings = get_settings()
    if not _has_live_llm(settings):
        return {
            "status": "skipped",
            "reason": (
                f"No live LLM configured for LLM_PROVIDER={settings.LLM_PROVIDER}. "
                "Set OPENAI_API_KEY, ANTHROPIC_API_KEY, or start Ollama to run RAGAS metrics."
            ),
        }

    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    resolved_docs = docs_dir or (BACKEND_DIR / "data" / "sample_docs")
    resolved_questions = questions_path or (BACKEND_DIR / "eval" / "questions.json")
    all_cases: list[dict[str, object]] = json.loads(resolved_questions.read_text(encoding="utf-8"))
    in_scope = [c for c in all_cases if c.get("category") != "out_of_scope"]

    embedder = SentenceTransformerEmbedder(settings.EMBED_MODEL, settings.EMBED_BATCH_SIZE)
    embedder.warmup()
    reranker = CrossEncoderReranker(settings.RERANK_MODEL)
    reranker.warmup()
    llm_provider = create_llm_provider(settings)

    questions_col: list[str] = []
    answers_col: list[str] = []
    contexts_col: list[list[str]] = []
    ground_truth_col: list[str] = []

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        vector_store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
        bm25_index = BM25Index(index_dir=tmp_path / "bm25")
        indexer = DocumentIndexer(settings, embedder, vector_store, bm25_index)
        for idx, file_path in enumerate(sorted(resolved_docs.iterdir())):
            if file_path.suffix.lower() in {".pdf", ".docx", ".txt"}:
                indexer.index_file(f"ragas-{idx}", file_path.name, file_path)

        retriever = Retriever(embedder, vector_store, bm25_index, reranker, settings)
        generator = RAGGenerator(settings, retriever, llm_provider, QueryRewriter(llm_provider))

        for case in in_scope:
            history_raw = case.get("history") or []
            history = [
                LLMMessage(role=h["role"], content=h["content"])  # type: ignore[index]
                for h in history_raw
            ]
            result = await generator.answer(str(case["question"]), history=history or None)
            questions_col.append(str(case.get("standalone_question") or case["question"]))
            answers_col.append(result.answer)
            contexts_col.append([src.text for src in result.sources])
            ground_truth_col.append(str(case["reference_answer"]))

    await llm_provider.aclose()

    dataset = Dataset.from_dict(
        {
            "question": questions_col,
            "answer": answers_col,
            "contexts": contexts_col,
            "ground_truth": ground_truth_col,
        }
    )
    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    return {"status": "completed", "scores": dict(scores)}


def main() -> int:
    """Execute RAGAS evaluation and print summary."""
    result = asyncio.run(run_ragas_eval())
    if result["status"] != "completed":
        print(f"RAGAS skipped: {result['reason']}")
        return 0

    scores: dict[str, float] = result["scores"]  # type: ignore[assignment]
    print("| Metric | Score |")
    print("| --- | ---: |")
    for key, val in scores.items():
        print(f"| {key} | {val:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

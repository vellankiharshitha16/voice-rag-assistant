"""Retrieval ablation evaluation script computing Hit@1, Hit@4, MRR@4, and OOS refusal."""

import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.ingestion.indexer import DocumentIndexer  # noqa: E402
from app.retrieval.bm25 import BM25Index  # noqa: E402
from app.retrieval.hybrid import RetrievedChunk, Retriever  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from app.retrieval.vector_store import ChromaVectorStore, SentenceTransformerEmbedder  # noqa: E402


@dataclass(slots=True)
class EvalMetrics:
    """Aggregated retrieval quality metrics for one ablation configuration."""

    name: str
    hit_at_1: float
    hit_at_4: float
    mrr_at_4: float
    avg_latency_ms: float


def _is_match(chunk: RetrievedChunk, case: dict[str, object]) -> bool:
    if chunk.file_name != case["expected_file"]:
        return False
    expected_page = case.get("expected_page")
    if expected_page is not None and chunk.page != int(expected_page):  # type: ignore[arg-type]
        return False
    expected_subs = [str(s).lower() for s in (case.get("expected_substrings") or [])]  # type: ignore[attr-defined]
    if not expected_subs:
        single_sub = str(case.get("expected_substring", "")).lower()
        expected_subs = [single_sub] if single_sub else []
    if not expected_subs:
        return True
    normalized_text = " ".join(chunk.text.split()).lower()
    if case.get("category") == "multi_chunk":
        return any(sub in normalized_text for sub in expected_subs)
    return all(sub in normalized_text for sub in expected_subs)


def evaluate_configuration(
    name: str,
    retriever: Retriever,
    cases: list[dict[str, object]],
    *,
    enable_bm25: bool,
    enable_rerank: bool,
    top_k_final: int = 4,
) -> EvalMetrics:
    """Run all in-scope evaluation queries against a single retrieval configuration."""
    hits_1 = 0
    hits_4 = 0
    rr_sum = 0.0
    latencies: list[float] = []

    for case in cases:
        question = str(case.get("standalone_question") or case["question"])
        t0 = time.perf_counter()
        results = retriever.retrieve(
            question,
            k=top_k_final,
            enable_bm25=enable_bm25,
            enable_rerank=enable_rerank,
        )
        latencies.append((time.perf_counter() - t0) * 1000)

        rank_found: int | None = None
        for idx, chunk in enumerate(results, start=1):
            if _is_match(chunk, case):
                rank_found = idx
                break

        if rank_found == 1:
            hits_1 += 1
        if rank_found is not None and rank_found <= 4:
            hits_4 += 1
            rr_sum += 1.0 / rank_found

    total = max(1, len(cases))
    return EvalMetrics(
        name=name,
        hit_at_1=hits_1 / total,
        hit_at_4=hits_4 / total,
        mrr_at_4=rr_sum / total,
        avg_latency_ms=sum(latencies) / total,
    )


def evaluate_oos_refusal(
    retriever: Retriever,
    oos_cases: list[dict[str, object]],
    *,
    rerank_threshold: float,
    sim_threshold: float,
) -> tuple[int, int]:
    """Return (correctly_refused, total_oos) using configured relevance gates."""
    refused = 0
    for case in oos_cases:
        chunks = retriever.retrieve(
            str(case["question"]), k=4, enable_bm25=True, enable_rerank=True
        )
        if not chunks:
            refused += 1
            continue
        if chunks[0].rerank_score is not None:
            best = max(c.rerank_score for c in chunks if c.rerank_score is not None)
            if best < rerank_threshold:
                refused += 1
        else:
            best = max(c.vector_score for c in chunks)
            if best < sim_threshold:
                refused += 1
    return refused, len(oos_cases)


def _build_index_and_retriever(
    docs_dir: Path,
    tmp_path: Path,
    embedder: SentenceTransformerEmbedder,
    reranker: CrossEncoderReranker,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[Retriever, Settings]:
    settings = Settings(
        DATABASE_URL=f"sqlite:///{tmp_path / 'eval.db'}",
        CHROMA_DIR=tmp_path / "chroma",
        BM25_DIR=tmp_path / "bm25",
        CHUNK_SIZE=chunk_size,
        CHUNK_OVERLAP=chunk_overlap,
        TOP_K_RETRIEVE=20,
        TOP_K_FINAL=4,
    )
    vector_store = ChromaVectorStore(persist_dir=settings.CHROMA_DIR)
    bm25_index = BM25Index(index_dir=settings.BM25_DIR)
    indexer = DocumentIndexer(
        settings=settings,
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
    )
    for idx, file_path in enumerate(sorted(docs_dir.iterdir())):
        if file_path.suffix.lower() in {".pdf", ".docx", ".txt"}:
            indexer.index_file(
                doc_id=f"eval-doc-{idx}",
                file_name=file_path.name,
                file_path=file_path,
            )
    retriever = Retriever(
        embedder=embedder,
        vector_store=vector_store,
        bm25_index=bm25_index,
        reranker=reranker,
        settings=settings,
    )
    return retriever, settings


def run_eval(
    docs_dir: Path | None = None,
    questions_path: Path | None = None,
    chunk_size: int = 150,
    chunk_overlap: int = 25,
) -> dict[str, object]:
    """Run retrieval ablations, chunk-size ablations, and OOS refusal check."""
    resolved_docs = docs_dir or (BACKEND_DIR / "data" / "sample_docs")
    resolved_questions = questions_path or (BACKEND_DIR / "eval" / "questions.json")
    all_cases: list[dict[str, object]] = json.loads(resolved_questions.read_text(encoding="utf-8"))

    in_scope = [c for c in all_cases if c.get("category") != "out_of_scope"]
    oos_cases = [c for c in all_cases if c.get("category") == "out_of_scope"]

    base_settings = Settings()
    embedder = SentenceTransformerEmbedder(
        base_settings.EMBED_MODEL, base_settings.EMBED_BATCH_SIZE
    )
    embedder.warmup()
    reranker = CrossEncoderReranker(base_settings.RERANK_MODEL)
    reranker.warmup()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        retriever, settings = _build_index_and_retriever(
            resolved_docs,
            tmp_path / "default",
            embedder,
            reranker,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        stage_ablations = [
            evaluate_configuration(
                "Vector only",
                retriever,
                in_scope,
                enable_bm25=False,
                enable_rerank=False,
            ),
            evaluate_configuration(
                "Vector + BM25 (RRF)",
                retriever,
                in_scope,
                enable_bm25=True,
                enable_rerank=False,
            ),
            evaluate_configuration(
                "Hybrid + Rerank",
                retriever,
                in_scope,
                enable_bm25=True,
                enable_rerank=True,
            ),
        ]

        oos_refused, oos_total = evaluate_oos_refusal(
            retriever,
            oos_cases,
            rerank_threshold=settings.RERANK_THRESHOLD,
            sim_threshold=settings.SIM_THRESHOLD,
        )

        chunk_ablations: list[EvalMetrics] = []
        for size, overlap in [(300, 45), (500, 75), (800, 100)]:
            c_ret, _ = _build_index_and_retriever(
                resolved_docs,
                tmp_path / f"chunk_{size}",
                embedder,
                reranker,
                chunk_size=size,
                chunk_overlap=overlap,
            )
            chunk_ablations.append(
                evaluate_configuration(
                    f"Hybrid + Rerank (chunk={size}, overlap={overlap})",
                    c_ret,
                    in_scope,
                    enable_bm25=True,
                    enable_rerank=True,
                )
            )

    return {
        "in_scope_count": len(in_scope),
        "oos_refused": oos_refused,
        "oos_total": oos_total,
        "stage_ablations": stage_ablations,
        "chunk_ablations": chunk_ablations,
    }


def main() -> int:
    """Print markdown comparison tables for stage and chunk-size ablations."""
    report = run_eval()
    stage_rows: list[EvalMetrics] = report["stage_ablations"]  # type: ignore[assignment]
    chunk_rows: list[EvalMetrics] = report["chunk_ablations"]  # type: ignore[assignment]

    print(f"Evaluated {report['in_scope_count']} in-scope queries:\n")
    print("| Configuration | Hit@1 | Hit@4 | MRR@4 | Avg Latency (ms) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for row in stage_rows:
        print(
            f"| {row.name} | {row.hit_at_1:.3f} | {row.hit_at_4:.3f} | "
            f"{row.mrr_at_4:.3f} | {row.avg_latency_ms:.1f} |"
        )

    print("\nChunk Size Ablation (Hybrid + Rerank):\n")
    print("| Chunk Config | Hit@1 | Hit@4 | MRR@4 | Avg Latency (ms) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for row in chunk_rows:
        print(
            f"| {row.name} | {row.hit_at_1:.3f} | {row.hit_at_4:.3f} | "
            f"{row.mrr_at_4:.3f} | {row.avg_latency_ms:.1f} |"
        )

    refused = report["oos_refused"]
    total = report["oos_total"]
    rate = (refused / total * 100) if total else 0.0  # type: ignore[operator]
    print(f"\nOut-of-scope refusal: {refused}/{total} ({rate:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

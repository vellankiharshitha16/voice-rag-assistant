"""Speech-to-text WER (jiwer) and stage latency benchmark script."""

import asyncio
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from jiwer import wer

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings  # noqa: E402
from app.ingestion.indexer import DocumentIndexer  # noqa: E402
from app.retrieval.bm25 import BM25Index  # noqa: E402
from app.retrieval.hybrid import Retriever  # noqa: E402
from app.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from app.retrieval.vector_store import ChromaVectorStore, SentenceTransformerEmbedder  # noqa: E402
from app.speech.stt import FasterWhisperSTT  # noqa: E402
from app.speech.tts import create_tts_provider  # noqa: E402

STT_BENCHMARK_UTT: list[tuple[str, str]] = [
    ("u1", "How many days of paid time off do employees receive?"),
    ("u2", "What are the core collaboration hours at Acme Cloud?"),
    ("u3", "How much is the monthly reimbursement cap for home internet?"),
    ("u4", "What is the maximum PTO carryover cap into the next calendar year?"),
    ("u5", "Which speech to text model and voice activity filter does the assistant use?"),
]


@dataclass(slots=True)
class STTSampleResult:
    """WER and latency measurement for a single spoken utterance."""

    sample_id: str
    reference: str
    hypothesis: str
    wer_score: float
    duration_s: float
    stt_latency_ms: float


def _normalize_text(text: str) -> str:
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def _synthesize_wav_samples(target_dir: Path) -> list[tuple[str, str, Path]]:
    """Generate clean spoken WAV test samples using Windows SAPI when available."""
    fixture = BACKEND_DIR / "tests" / "fixtures" / "sample_question.wav"
    samples: list[tuple[str, str, Path]] = []

    if sys.platform == "win32":
        ps_lines = ["Add-Type -AssemblyName System.Speech"]
        for sample_id, text in STT_BENCHMARK_UTT:
            wav_path = target_dir / f"{sample_id}.wav"
            escaped_path = str(wav_path).replace('"', '`"')
            escaped_text = text.replace('"', '`"')
            ps_lines.append(
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = -1; "
                f'$s.SetOutputToWaveFile("{escaped_path}"); '
                f'$s.Speak("{escaped_text}"); '
                "$s.Dispose()"
            )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "; ".join(ps_lines)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 0:
            for sample_id, text in STT_BENCHMARK_UTT:
                wav_path = target_dir / f"{sample_id}.wav"
                if wav_path.exists() and wav_path.stat().st_size > 0:
                    samples.append((sample_id, text, wav_path))

    if not samples and fixture.exists():
        samples.append(("u1", STT_BENCHMARK_UTT[0][1], fixture))

    return samples


def run_stt_and_latency_eval() -> dict[str, object]:
    """Measure STT WER, transcription latency, retrieval latency, and first-sentence TTS."""
    settings = Settings()
    stt = FasterWhisperSTT(model_size=settings.STT_MODEL)
    stt.warmup()

    results: list[STTSampleResult] = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        samples = _synthesize_wav_samples(tmp_path)
        if samples:
            # Warm up CTranslate2 execution buffers on one call before timing.
            stt.transcribe(samples[0][2].read_bytes(), filename=samples[0][2].name)
        for sample_id, ref, wav_path in samples:
            res = stt.transcribe(wav_path.read_bytes(), filename=wav_path.name)
            score = wer(_normalize_text(ref), _normalize_text(res.text))
            results.append(
                STTSampleResult(
                    sample_id=sample_id,
                    reference=ref,
                    hypothesis=res.text,
                    wer_score=score,
                    duration_s=res.duration,
                    stt_latency_ms=res.latency_ms,
                )
            )

        # Measure retrieval + first-sentence TTS stage latencies on the sample corpus.
        embedder = SentenceTransformerEmbedder(settings.EMBED_MODEL, settings.EMBED_BATCH_SIZE)
        embedder.warmup()
        reranker = CrossEncoderReranker(settings.RERANK_MODEL)
        reranker.warmup()
        vs = ChromaVectorStore(persist_dir=tmp_path / "chroma")
        bm25 = BM25Index(index_dir=tmp_path / "bm25")
        indexer = DocumentIndexer(settings, embedder, vs, bm25)
        for idx, file_path in enumerate(sorted((BACKEND_DIR / "data" / "sample_docs").iterdir())):
            if file_path.suffix.lower() in {".pdf", ".docx", ".txt"}:
                indexer.index_file(f"lat-{idx}", file_path.name, file_path)
        retriever = Retriever(embedder, vs, bm25, reranker, settings)

        # Warm up one query, then measure steady-state retrieval latency.
        retriever.retrieve("Warmup query", k=4)
        t_ret = time.perf_counter()
        retriever.retrieve("How many days of paid time off do employees receive?", k=4)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000

        tts = create_tts_provider(settings)
        tts_ms: float | None = None
        try:
            audio = asyncio.run(
                tts.synthesize("Full-time employees accrue 20 days of paid time off per year.")
            )
            tts_ms = audio.latency_ms
        except Exception:
            tts_ms = None

    avg_wer = sum(r.wer_score for r in results) / len(results) if results else 0.0
    avg_stt_ms = sum(r.stt_latency_ms for r in results) / len(results) if results else 0.0
    return {
        "samples": results,
        "avg_wer": avg_wer,
        "avg_stt_ms": avg_stt_ms,
        "retrieval_ms": round(retrieval_ms, 1),
        "tts_first_sentence_ms": round(tts_ms, 1) if tts_ms is not None else None,
    }


def main() -> int:
    """Run STT WER & latency evaluation and print markdown tables."""
    report = run_stt_and_latency_eval()
    samples: list[STTSampleResult] = report["samples"]  # type: ignore[assignment]

    print("| Sample | Duration (s) | STT Latency (ms) | WER | Transcript |")
    print("| --- | ---: | ---: | ---: | --- |")
    for row in samples:
        print(
            f"| {row.sample_id} | {row.duration_s:.2f} | {row.stt_latency_ms:.1f} | "
            f"{row.wer_score * 100:.1f}% | {row.hypothesis} |"
        )

    print(
        f"\nAverage WER: {report['avg_wer'] * 100:.2f}% | "
        f"Avg STT Latency: {report['avg_stt_ms']:.1f} ms | "
        f"Hybrid+Rerank Retrieval: {report['retrieval_ms']} ms | "
        f"First-Sentence TTS: {report['tts_first_sentence_ms']} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

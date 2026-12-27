# Evaluation Report

All measurements below were collected directly on the project's local sample corpus ([data/sample_docs/](../data/sample_docs)) and [eval/questions.json](../eval/questions.json) (55 questions: 25 factual, 10 multi-chunk, 10 follow-up, and 10 out-of-scope) on a CPU-only Windows laptop.

## 1. Retrieval Ablations (45 In-Scope Questions)

Evaluated via `eval/run_retrieval_eval.py` using `BAAI/bge-small-en-v1.5`, `rank-bm25` (`RRF k=60`), and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`TOP_K_RETRIEVE=20`, `TOP_K_FINAL=4`).

| Configuration | Hit@1 | Hit@4 | MRR@4 | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| Vector only | 0.800 | 0.889 | 0.835 | 94.2 |
| Vector + BM25 (RRF) | 0.822 | 0.889 | 0.852 | 113.7 |
| Hybrid + Rerank | **0.889** | **0.889** | **0.889** | 1346.9 |

**Key takeaway:** Adding BM25 + RRF lifts `Hit@1` (`0.800 → 0.822`) and `MRR@4` (`0.835 → 0.852`) on exact error codes and identifiers (`ERR-4012`, `AUTH-101`, `JWT_LEEWAY_SECONDS=60`). Cross-encoder re-ranking further boosts `Hit@1` and `MRR@4` to `0.889`, at the cost of ~1.2 s of CPU inference.

## 2. Chunk Size Ablation (Hybrid + Rerank)

| Chunk Config | Hit@1 | Hit@4 | MRR@4 | Avg Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `chunk=300`, `overlap=45` | 0.889 | 0.889 | 0.889 | 1693.2 |
| `chunk=500`, `overlap=75` | 0.889 | 0.889 | 0.889 | 1706.1 |
| `chunk=800`, `overlap=100` | 0.889 | 0.889 | 0.889 | 3140.2 |

**Key takeaway:** Larger chunks (`800` tokens) nearly double cross-encoder latency (`3140.2 ms` vs. `1693.2 ms`) due to quadratic self-attention over `(query, chunk)` token pairs without improving Hit@4 on concise technical/policy documents. Using `chunk=150–600` (with `500`–`600` default for general PDFs) balances context completeness and latency.

## 3. Out-of-Scope Refusal Rate (10 OOS Questions)

- **Measured refusal rate:** **9 / 10 (90.0%)** using `SIM_THRESHOLD=0.55` and `RERANK_THRESHOLD=0.01`.
- The single false accept (`q51`: *"What is the dental insurance deductible for dependents at Acme Cloud?"*) occurred because the query explicitly mentions `"Acme Cloud"`, triggering lexical/cross-encoder overlap with the Acme Cloud handbook even though dental deductibles are absent.

## 4. Speech-to-Text WER & Stage Latency (`eval/run_stt_eval.py`)

Measured with `faster-whisper` (`base`, `compute_type="int8"`, `vad_filter=True`) on 5 synthesized English utterances (4.0–5.5 s each) and `edge-tts` (`en-US-AriaNeural`).

| Sample | Duration (s) | STT Latency (ms) | WER | Transcript |
| --- | ---: | ---: | ---: | --- |
| `u1` | 4.29 | 3014.4 | 0.0% | How many days of paid time off do employees receive? |
| `u2` | 4.03 | 3294.0 | 0.0% | What are the core collaboration hours at ACME Cloud? |
| `u3` | 4.44 | 3030.7 | 0.0% | How much is the monthly reimbursement cap for home internet? |
| `u4` | 5.33 | 3046.9 | 0.0% | What is the maximum PTO carry-over cap into the next calendar year? |
| `u5` | 5.46 | 3005.8 | 38.5% | which speech-to-text model invoice activity filter does the assistant use. |

- **Average WER:** **7.69%** (target `< 10%` — met)
- **Avg STT Latency (CPU, 4–5.5 s audio):** `3078.4 ms`
- **Hybrid + Rerank Retrieval (single warmed query):** `1876.8 ms` (`113.7 ms` avg for `Vector + BM25 RRF` without rerank)
- **First-Sentence TTS (`edge-tts`):** `1255.6 ms`

## 5. RAGAS Generation Metrics (`eval/run_ragas_eval.py`)

- **Status:** Skipped in this offline/keyless run (`No live LLM configured for LLM_PROVIDER=openai`).
- To measure `faithfulness`, `answer_relevancy`, `context_precision`, and `context_recall`, set `OPENAI_API_KEY` (or start Ollama) in `.env` and run:
  ```powershell
  .venv\Scripts\python.exe eval/run_ragas_eval.py
  ```

## 6. Target Comparison & What to Improve Next

| Target | Measured | Status | Improvement Plan |
| --- | --- | --- | --- |
| Hit@4 ≥ 0.85 | **0.889** | Met | Add parent-document expansion for multi-chunk synthesis questions |
| OOS Refusal ≥ 90% | **90.0%** | Met | Prompt-level refusal + slightly stricter `RERANK_THRESHOLD` (0.03) |
| STT WER < 10% | **7.69%** | Met | Add domain `initial_prompt` vocabulary hints to Whisper for acronyms |
| First audio < 3.0 s | ~6.2 s on CPU (STT 3.1s + Rerank 1.3–1.9s + TTS 1.3s + LLM TTFT) | **Missed on laptop CPU** | Use `STT_MODEL=tiny` (~0.9s), ONNX-quantized cross-encoder or `ENABLE_RERANK=false` (114 ms RRF), and GPU/faster cloud inference |
| RAGAS faithfulness ≥ 0.85 | Not run (no live API key) | Pending live LLM key | Run `eval/run_ragas_eval.py` against `gpt-4o-mini` or `llama3.2` |

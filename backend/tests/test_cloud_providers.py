"""Unit tests for cloud embeddings, cloud STT, ChromaDB adapter, and lexical reranker."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from app.config import DEFAULT_GEMINI_EMBED_MODEL, DEFAULT_OPENAI_EMBED_MODEL, Settings
from app.retrieval.hybrid import RetrievedChunk
from app.retrieval.reranker import CrossEncoderReranker, LexicalReranker, create_reranker
from app.retrieval.vector_store import (
    ChromaVectorStore,
    Embedder,
    GeminiEmbedder,
    OpenAIEmbedder,
    create_embedder,
)
from app.speech.stt import (
    FasterWhisperSTT,
    GeminiSTT,
    InvalidAudioError,
    OpenAIWhisperSTT,
    create_stt_provider,
)


def test_embedder_factory_auto_and_explicit_selection() -> None:
    """Verify create_embedder selects cloud providers cleanly without loading torch."""
    s_gemini = Settings(_env_file=None, LLM_PROVIDER="gemini", GEMINI_API_KEY="AIzaDummyKey123456")
    e_gemini = create_embedder(s_gemini)
    assert isinstance(e_gemini, GeminiEmbedder)
    assert e_gemini.model_name == DEFAULT_GEMINI_EMBED_MODEL

    s_openai = Settings(
        _env_file=None,
        LLM_PROVIDER="openai",
        GEMINI_API_KEY="",
        OPENAI_API_KEY="sk-dummy",
        OPENAI_BASE_URL="https://api.groq.com/openai/v1",
    )
    e_openai = create_embedder(s_openai)
    assert isinstance(e_openai, OpenAIEmbedder)
    assert e_openai.model_name == DEFAULT_OPENAI_EMBED_MODEL
    assert e_openai.base_url == "https://api.groq.com/openai/v1"


def test_gemini_embedder_batches_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify GeminiEmbedder batches embed_content calls and L2-normalizes vectors."""
    calls: list[tuple[str, object, object]] = []

    class FakeModels:
        def embed_content(self, *, model: str, contents: object, config: object = None):
            calls.append((model, contents, config))
            if isinstance(contents, list):
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[3.0, 4.0]) for _ in contents]
                )
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.0, 5.0])])

    fake_client = SimpleNamespace(models=FakeModels())
    embedder = GeminiEmbedder(api_key="AIzaDummyTestKey123456", batch_size=2)
    monkeypatch.setattr(embedder, "_require_client", lambda: fake_client)

    doc_vecs = embedder.embed_documents(["a", "b", "c"])
    assert len(doc_vecs) == 3
    assert len(calls) == 2
    assert doc_vecs[0] == pytest.approx([0.6, 0.8])

    query_vec = embedder.embed_query("search term")
    assert query_vec == pytest.approx([0.0, 1.0])


def test_openai_embedder_orders_and_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OpenAIEmbedder restores response order and normalizes vectors."""

    class FakeEmbeddings:
        def create(self, *, model: str, input: object):
            if isinstance(input, list):
                return SimpleNamespace(
                    data=[
                        SimpleNamespace(index=1, embedding=[0.0, 5.0]),
                        SimpleNamespace(index=0, embedding=[3.0, 4.0]),
                    ]
                )
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[3.0, 4.0])])

    fake_client = SimpleNamespace(embeddings=FakeEmbeddings())
    embedder = OpenAIEmbedder(api_key="sk-dummy", batch_size=4)
    monkeypatch.setattr(embedder, "_require_client", lambda: fake_client)

    docs = embedder.embed_documents(["first", "second"])
    assert docs[0] == pytest.approx([0.6, 0.8])
    assert docs[1] == pytest.approx([0.0, 1.0])
    assert embedder.embed_query("q") == pytest.approx([0.6, 0.8])


def test_chroma_explicitly_uses_api_embedder_never_default_onnx(tmp_path: Path) -> None:
    """ChromaVectorStore uses our API adapter or None so DefaultEmbeddingFunction never runs."""

    class StubEmbedder(Embedder):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [1.0, 0.0]

    store_with_adapter = ChromaVectorStore(persist_dir=tmp_path / "c1", embedder=StubEmbedder())
    assert store_with_adapter._collection._embedding_function is not None
    assert store_with_adapter._collection._embedding_function.name() == "app-api-embedder"

    store_none = ChromaVectorStore(persist_dir=tmp_path / "c2")
    assert store_none._collection._embedding_function is None


def test_stt_provider_factory_and_mocked_cloud_transcription() -> None:
    """Verify cloud STT factories and Gemini/OpenAI mocked transcriptions without faster-whisper."""
    s_gem = Settings(_env_file=None, LLM_PROVIDER="gemini", GEMINI_API_KEY="AIzaDummyKey123456")
    assert isinstance(create_stt_provider(s_gem), GeminiSTT)

    s_oai = Settings(
        _env_file=None,
        LLM_PROVIDER="openai",
        GEMINI_API_KEY="",
        OPENAI_API_KEY="sk-dummy",
        OPENAI_BASE_URL="https://api.groq.com/openai/v1",
    )
    stt_oai = create_stt_provider(s_oai)
    assert isinstance(stt_oai, OpenAIWhisperSTT)
    assert stt_oai.model == "whisper-large-v3-turbo"

    s_local = Settings(_env_file=None, STT_PROVIDER="local", STT_MODEL="tiny")
    assert isinstance(create_stt_provider(s_local), FasterWhisperSTT)

    gem_stt = GeminiSTT(api_key="AIzaDummyTestKey123456")
    gem_models = MagicMock()
    gem_models.generate_content.return_value = SimpleNamespace(
        text='{"text": "Core hours are 10 to 3.", "language": "en"}'
    )
    gem_stt._require_client = lambda: SimpleNamespace(models=gem_models)  # type: ignore[method-assign]

    res = gem_stt.transcribe(b"RIFF....", filename="clip.wav")
    assert res.text == "Core hours are 10 to 3."
    assert res.language == "en"

    oai_stt = OpenAIWhisperSTT(api_key="sk-dummy")
    oai_audio = MagicMock()
    oai_audio.transcriptions.create.return_value = SimpleNamespace(
        text="Parental leave is 16 weeks.",
        language="en",
        duration=2.1,
    )
    oai_stt._require_client = lambda: SimpleNamespace(audio=oai_audio)  # type: ignore[method-assign]
    res2 = oai_stt.transcribe(b"webm-bytes", filename="clip.webm", language="auto")
    assert res2.text == "Parental leave is 16 weeks."
    assert res2.duration == 2.1

    with pytest.raises(InvalidAudioError):
        gem_stt.transcribe(b"", filename="clip.wav")
    with pytest.raises(InvalidAudioError):
        gem_stt.transcribe(b"bytes", filename="notes.txt")


def test_reranker_factory_defaults_disabled_for_low_ram() -> None:
    """ENABLE_RERANK defaults False; True without local uses LexicalReranker (zero torch)."""
    default_settings = Settings(_env_file=None)
    assert default_settings.ENABLE_RERANK is False
    assert create_reranker(default_settings) is None

    light_settings = Settings(_env_file=None, ENABLE_RERANK=True)
    reranker = create_reranker(light_settings)
    assert isinstance(reranker, LexicalReranker)

    chunks = [
        RetrievedChunk("c1", "d1", "doc.txt", 1, 0, "unrelated weather text", 0.5),
        RetrievedChunk("c2", "d1", "doc.txt", 1, 1, "parental leave is 16 weeks", 0.4),
    ]
    ranked = reranker.rerank("parental leave", chunks, top_k=1)
    assert ranked[0].id == "c2"

    local_settings = Settings(_env_file=None, ENABLE_RERANK=True, RERANK_PROVIDER="local")
    assert isinstance(create_reranker(local_settings), CrossEncoderReranker)

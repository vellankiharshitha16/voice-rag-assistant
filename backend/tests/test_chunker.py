"""Tests for token-aware recursive chunking and metadata generation."""

import pytest
from app.ingestion.chunker import RecursiveTokenSplitter, TokenCounter
from app.ingestion.loaders import PageContent


def test_chunk_sizes_and_overlap() -> None:
    """Verify chunks respect token ceiling and consecutive chunks overlap."""
    counter = TokenCounter()
    splitter = RecursiveTokenSplitter(chunk_size=60, chunk_overlap=15, counter=counter)

    sentences = [
        f"Sentence number {i} explains how voice retrieval works across documents."
        for i in range(1, 25)
    ]
    text = " ".join(sentences)
    chunks = splitter.split_text(text)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert counter.count(chunk) <= 60

    # Verify the tail of chunk 0 appears at the start of chunk 1.
    first_tail = counter.tail_tokens(chunks[0], 10)
    assert first_tail in chunks[1]


def test_chunk_pages_metadata_correctness() -> None:
    """Verify every chunk carries {doc_id, file_name, page, chunk_index}."""
    splitter = RecursiveTokenSplitter(chunk_size=40, chunk_overlap=8)
    pages = [
        PageContent(page=1, text=" ".join([f"Alpha sentence {i}." for i in range(15)])),
        PageContent(page=4, text="Short page four note."),
    ]
    chunks = splitter.chunk_pages(pages, doc_id="doc-123", file_name="guide.pdf")

    assert len(chunks) >= 2
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk.metadata["doc_id"] == "doc-123"
        assert chunk.metadata["file_name"] == "guide.pdf"
        assert chunk.metadata["page"] in {1, 4}
    assert chunks[-1].metadata["page"] == 4


def test_invalid_chunk_config_raises() -> None:
    """Reject invalid chunk_size or chunk_overlap configurations."""
    with pytest.raises(ValueError):
        RecursiveTokenSplitter(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        RecursiveTokenSplitter(chunk_size=50, chunk_overlap=50)
    with pytest.raises(ValueError):
        RecursiveTokenSplitter(chunk_size=50, chunk_overlap=-1)

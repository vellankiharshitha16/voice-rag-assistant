"""Token-aware recursive text splitter with overlap and citation metadata."""

import logging
import re
from dataclasses import dataclass
from typing import Any

import tiktoken

from app.ingestion.loaders import PageContent

logger = logging.getLogger(__name__)

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", "")
_FALLBACK_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass(slots=True)
class TextChunk:
    """A single chunk ready for embedding and indexing."""

    text: str
    metadata: dict[str, Any]


class TokenCounter:
    """Count and slice text using tiktoken cl100k_base with an offline regex fallback."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding_name = encoding_name
        self._encoding: tiktoken.Encoding | None = None
        self._encoding_failed = False

    def _get_encoding(self) -> tiktoken.Encoding | None:
        if self._encoding is None and not self._encoding_failed:
            try:
                self._encoding = tiktoken.get_encoding(self._encoding_name)
            except Exception as exc:
                self._encoding_failed = True
                logger.warning(
                    "Unable to load tiktoken encoding '%s' (%s); using regex token fallback.",
                    self._encoding_name,
                    exc,
                )
        return self._encoding

    def count(self, text: str) -> int:
        """Return token count for text."""
        if not text:
            return 0
        encoding = self._get_encoding()
        if encoding is not None:
            return len(encoding.encode(text, disallowed_special=()))
        return len(_FALLBACK_TOKEN_RE.findall(text))

    def tail_tokens(self, text: str, max_tokens: int) -> str:
        """Return the trailing max_tokens decoded back to text."""
        if max_tokens <= 0 or not text:
            return ""
        encoding = self._get_encoding()
        if encoding is not None:
            tokens = encoding.encode(text, disallowed_special=())
            if len(tokens) <= max_tokens:
                return text
            return encoding.decode(tokens[-max_tokens:]).strip()
        words = text.split()
        if len(words) <= max_tokens:
            return text
        return " ".join(words[-max_tokens:]).strip()

    def split_by_tokens(self, text: str, chunk_size: int) -> list[str]:
        """Hard-split an oversized segment directly by token count."""
        encoding = self._get_encoding()
        if encoding is not None:
            tokens = encoding.encode(text, disallowed_special=())
            parts: list[str] = []
            for start in range(0, len(tokens), chunk_size):
                segment = encoding.decode(tokens[start : start + chunk_size]).strip()
                if segment:
                    parts.append(segment)
            return parts
        words = text.split()
        return [
            " ".join(words[start : start + chunk_size]).strip()
            for start in range(0, len(words), chunk_size)
            if words[start : start + chunk_size]
        ]


class RecursiveTokenSplitter:
    """Split text recursively by structural separators while respecting token budgets."""

    def __init__(
        self,
        chunk_size: int = 600,
        chunk_overlap: int = 80,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
        counter: TokenCounter | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators
        self._counter = counter or TokenCounter()

    def split_text(self, text: str) -> list[str]:
        """Split a single block of text into token-bounded overlapping chunks."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if self._counter.count(cleaned) <= self.chunk_size:
            return [cleaned]

        atomic_pieces = self._recursive_split(cleaned, list(self.separators))
        return self._merge_with_overlap(atomic_pieces)

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        if self._counter.count(text) <= self.chunk_size:
            return [text]

        if not separators:
            return self._counter.split_by_tokens(text, self.chunk_size)

        sep = separators[0]
        remaining_seps = separators[1:]
        if sep == "":
            return self._counter.split_by_tokens(text, self.chunk_size)

        if sep not in text:
            return self._recursive_split(text, remaining_seps)

        raw_parts = text.split(sep)
        pieces: list[str] = []
        for idx, part in enumerate(raw_parts):
            candidate = part if idx == len(raw_parts) - 1 or sep.startswith("\n") else part + sep
            candidate = candidate.strip()
            if not candidate:
                continue
            if self._counter.count(candidate) <= self.chunk_size:
                pieces.append(candidate)
            else:
                pieces.extend(self._recursive_split(candidate, remaining_seps))
        return pieces

    def _merge_with_overlap(self, pieces: list[str]) -> list[str]:
        chunks: list[str] = []
        current_parts: list[str] = []

        for piece in pieces:
            candidate = " ".join([*current_parts, piece]).strip() if current_parts else piece
            if self._counter.count(candidate) <= self.chunk_size:
                current_parts.append(piece)
                continue

            if current_parts:
                finished = " ".join(current_parts).strip()
                chunks.append(finished)
                overlap_text = self._counter.tail_tokens(finished, self.chunk_overlap)
                if overlap_text:
                    # Ensure overlap + new piece does not exceed chunk_size.
                    combined = f"{overlap_text} {piece}".strip()
                    if self._counter.count(combined) <= self.chunk_size:
                        current_parts = [overlap_text, piece]
                    else:
                        current_parts = [piece]
                else:
                    current_parts = [piece]
            else:
                current_parts = [piece]

        if current_parts:
            chunks.append(" ".join(current_parts).strip())

        return chunks

    def chunk_pages(
        self,
        pages: list[PageContent],
        doc_id: str,
        file_name: str,
    ) -> list[TextChunk]:
        """Chunk a list of document pages and attach required citation metadata."""
        result: list[TextChunk] = []
        chunk_index = 0
        for page_item in pages:
            for chunk_text in self.split_text(page_item.text):
                result.append(
                    TextChunk(
                        text=chunk_text,
                        metadata={
                            "doc_id": doc_id,
                            "file_name": file_name,
                            "page": page_item.page,
                            "chunk_index": chunk_index,
                        },
                    )
                )
                chunk_index += 1
        return result

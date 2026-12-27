"""Conversation-aware query rewriting for standalone retrieval."""

import logging

from app.llm.base import LLMMessage, LLMProvider
from app.llm.prompts import QUERY_REWRITE_PROMPT

logger = logging.getLogger(__name__)


class QueryRewriter:
    """Rewrites follow-up questions into standalone queries using recent chat history."""

    def __init__(self, llm_provider: LLMProvider, max_history_messages: int = 6) -> None:
        self._llm = llm_provider
        self._max_history_messages = max_history_messages

    async def rewrite(self, question: str, history: list[LLMMessage] | None) -> str:
        """Return a standalone question; skips the LLM when no history exists."""
        cleaned = question.strip()
        if not cleaned or not history:
            return cleaned

        recent = history[-self._max_history_messages :]
        history_lines = [
            f"{'User' if msg.role == 'user' else 'Assistant'}: {msg.content.strip()}"
            for msg in recent
            if msg.role in {"user", "assistant"} and msg.content.strip()
        ]
        if not history_lines:
            return cleaned

        prompt = (
            "Chat history:\n"
            + "\n".join(history_lines)
            + f"\n\nLatest question: {cleaned}\nStandalone question:"
        )
        messages = [
            LLMMessage(role="system", content=QUERY_REWRITE_PROMPT),
            LLMMessage(role="user", content=prompt),
        ]

        try:
            rewritten = (
                await self._llm.generate(messages, temperature=0.0, max_tokens=128)
            ).strip()
            rewritten = rewritten.strip("\"' ")
            return rewritten or cleaned
        except Exception as exc:
            logger.warning("Query rewrite failed (%s); falling back to original question.", exc)
            return cleaned

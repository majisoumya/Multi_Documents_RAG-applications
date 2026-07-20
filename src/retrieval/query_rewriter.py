"""
Conversation-aware query rewriting component (`ConversationQueryRewriter`).

Reformulates ambiguous, co-referential, or pronoun-heavy user questions into fully
standalone, self-contained search queries suitable for vector search while strictly
preserving the original user intent.

Supports Mistral AI (`mistral-large-latest`), custom callable hooks (`rewriter_func`),
and offline heuristic fallback resolution.
"""

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Union
from langchain_core.documents import Document

from src.memory.models import ChatMessage, ConversationContext
from src.models.schemas import QueryRewriteResult

logger = logging.getLogger(__name__)

# Pronouns and reference terms indicating context dependence
_ANAPHORIC_PRONOUNS = {
    "it",
    "its",
    "it's",
    "they",
    "them",
    "their",
    "theirs",
    "this",
    "these",
    "that",
    "those",
    "he",
    "his",
    "him",
    "she",
    "her",
    "hers",
    "former",
    "latter",
    "both",
}


class ConversationQueryRewriter:
    """Disambiguates conversational turns into standalone search queries."""

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        rewriter_func: Optional[Callable[[str, str], str]] = None,
    ):
        """Initialize the query rewriter.

        Args:
            llm_client (Optional[Any]): LangChain ChatMistralAI or compatible LLM client.
            rewriter_func (Optional[Callable[[str, str], str]]): Hook accepting `(latest_question, formatted_history)` and returning the rewritten standalone query string.
        """
        self.llm_client = llm_client
        self.rewriter_func = rewriter_func

    def rewrite_query(
        self,
        query: Optional[str] = None,
        history: Any = None,
        latest_question: Optional[str] = None,
        chat_history: Any = None,
    ) -> str:
        """Helper method returning only the standalone rewritten query string.

        Args:
            query (Optional[str]): Latest user question (`latest_question`).
            history (Any): Dialogue history (`chat_history`).
            latest_question (Optional[str]): Alias for `query`.
            chat_history (Any): Alias for `history`.

        Returns:
            str: Standalone search query string.
        """
        result = self.rewrite(query=query, history=history, latest_question=latest_question, chat_history=chat_history)
        return result.rewritten_query

    def rewrite(
        self,
        query: Optional[str] = None,
        history: Any = None,
        latest_question: Optional[str] = None,
        chat_history: Any = None,
    ) -> QueryRewriteResult:
        """Reformulate a user question into a standalone search query using conversation context.

        Args:
            query (Optional[str]): Latest user question (`latest_question`).
            history (Any): Dialogue history (`chat_history`).
            latest_question (Optional[str]): Alias for `query`.
            chat_history (Any): Alias for `history`.

        Returns:
            QueryRewriteResult: Strongly typed result containing original query, rewritten query, and reasoning.

        Raises:
            ValueError: If `query` is empty or whitespace.
        """
        effective_query = query or latest_question
        effective_history = history if history is not None else chat_history

        if not effective_query or not isinstance(effective_query, str) or not effective_query.strip():
            raise ValueError("Latest user question cannot be empty.")

        clean_query = effective_query.strip()
        formatted_history = self._format_history(effective_history)

        # Fast short-circuit if no history exists or if query is already standalone
        if not formatted_history or not self._requires_rewriting(clean_query, formatted_history):
            logger.debug(f"Query '{clean_query}' is already standalone or no history exists. Skipping rewrite.")
            return QueryRewriteResult(
                original_query=clean_query,
                rewritten_query=clean_query,
                was_rewritten=False,
                reasoning="already_standalone",
            )

        # 1. Custom hook override if supplied
        if self.rewriter_func:
            logger.info("Using custom rewriter_func to reformulate query.")
            try:
                rewritten = self.rewriter_func(clean_query, formatted_history)
                clean_rewritten = rewritten.strip() if rewritten else clean_query
                return QueryRewriteResult(
                    original_query=clean_query,
                    rewritten_query=clean_rewritten,
                    was_rewritten=clean_rewritten != clean_query,
                    reasoning="custom_rewriter_func",
                )
            except Exception as exc:
                logger.warning(f"Custom rewriter_func failed ({exc}). Falling back to alternative methods.")

        # 2. Mistral / LLM Client if supplied
        if self.llm_client:
            logger.info("Using LLM client to reformulate conversational query.")
            try:
                system_prompt = (
                    "You are an expert query rewriter for a Retrieval-Augmented Generation (RAG) system. "
                    "Your sole task is to reformulate the latest user question into a completely standalone search query "
                    "that resolves all pronouns (`it`, `they`, `this`) and implicit co-references using the provided conversation history. "
                    "RULES:\n"
                    "1. Output ONLY the standalone rewritten query string.\n"
                    "2. Strictly preserve the original intent, tone, and keywords.\n"
                    "3. Do NOT answer the question."
                )
                user_prompt = (
                    f"Conversation History:\n{formatted_history}\n\n"
                    f"Latest User Question:\n{clean_query}\n\n"
                    "Standalone Search Query:"
                )
                if hasattr(self.llm_client, "invoke"):
                    response = self.llm_client.invoke([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
                    rewritten_text = response.content.strip() if hasattr(response, "content") else str(response).strip()
                else:
                    rewritten_text = str(self.llm_client(system_prompt + "\n" + user_prompt)).strip()

                if rewritten_text:
                    return QueryRewriteResult(
                        original_query=clean_query,
                        rewritten_query=rewritten_text,
                        was_rewritten=rewritten_text != clean_query,
                        reasoning="llm_mistral",
                    )
            except Exception as exc:
                logger.warning(f"LLM query rewriting failed ({exc}). Falling back to heuristic resolution.")

        # 3. Deterministic Heuristic Fallback Resolution
        logger.info("Applying heuristic co-reference resolution fallback.")
        rewritten_heuristic = self._rule_based_fallback(clean_query, formatted_history)
        return QueryRewriteResult(
            original_query=clean_query,
            rewritten_query=rewritten_heuristic,
            was_rewritten=rewritten_heuristic != clean_query,
            reasoning="rule_based_fallback",
        )

    @staticmethod
    def _format_history(history: Any) -> str:
        """Normalize various dialogue history formats into a clean, readable text block."""
        if history is None:
            return ""
        if isinstance(history, str):
            return history.strip()
        if isinstance(history, ConversationContext):
            parts = []
            if history.summary:
                parts.append(f"Summary of Earlier Dialogue: {history.summary.strip()}")
            for m in history.messages:
                role_str = m.role.value.capitalize() if hasattr(m.role, "value") else str(m.role).capitalize()
                parts.append(f"{role_str}: {m.content.strip()}")
            return "\n".join(parts)
        if isinstance(history, list):
            lines = []
            for item in history:
                if isinstance(item, ChatMessage):
                    role_str = item.role.value.capitalize() if hasattr(item.role, "value") else str(item.role).capitalize()
                    lines.append(f"{role_str}: {item.content.strip()}")
                elif isinstance(item, dict):
                    role_str = str(item.get("role", "User")).capitalize()
                    content_str = str(item.get("content", "")).strip()
                    if content_str:
                        lines.append(f"{role_str}: {content_str}")
                elif isinstance(item, str) and item.strip():
                    lines.append(item.strip())
            return "\n".join(lines)
        return str(history).strip()

    @staticmethod
    def _requires_rewriting(query: str, formatted_history: str) -> bool:
        """Check whether the query contains pronouns or brief references requiring resolution."""
        tokens = set(re.findall(r"\b\w+\b", query.lower()))
        # Check for anaphoric pronouns
        if tokens & _ANAPHORIC_PRONOUNS:
            return True
        # Check if query is extremely short relative follow-up (e.g. "And why?", "What about cost?")
        if len(query.split()) <= 3 and any(k in query.lower() for k in ("and", "what about", "how about", "why", "when")):
            return True
        return False

    @staticmethod
    def _rule_based_fallback(query: str, formatted_history: str) -> str:
        """Perform deterministic heuristic resolution of common pronoun patterns."""
        lines = [line.strip() for line in formatted_history.splitlines() if line.strip()]
        if not lines:
            return query

        # Identify primary topic definition from last assistant turn or definition phrase ("X means Y")
        definition_target = None
        for line in reversed(lines):
            # Check for patterns like "RAG means Retrieval-Augmented Generation." or "RAG is..."
            match = re.search(r"\b([A-Z0-9\-]{2,10})\s+(?:means|is|stands for)\s+([A-Z][a-zA-Z\s\-]+?)(?:\.|\,|$)", line)
            if match:
                definition_target = match.group(2).strip()
                break
            # Or extract noun phrase after colon / Assistant answer
            if line.startswith("Assistant:") and ":" in line:
                content = line.split(":", 1)[1].strip()
                # If short definition phrase exists
                if 3 < len(content.split()) <= 15:
                    definition_target = content.rstrip(".")

        if not definition_target:
            # Fallback to extracting the primary subject of the last question (User turn)
            for line in reversed(lines):
                if line.startswith("User:") and "What is " in line:
                    definition_target = line.split("What is ", 1)[1].rstrip("?.").strip()
                    break

        if not definition_target:
            return query

        # Replace common pronoun patterns like "What are its benefits?" -> "What are the benefits of [Target]?"
        # Pattern 1: "What are its X?" -> "What are the X of [Target]?"
        its_match = re.search(r"^(What|Where|How|Why|When) are its ([a-zA-Z\s]+)\??$", query, re.IGNORECASE)
        if its_match:
            question_word = its_match.group(1)
            attribute = its_match.group(2).strip()
            return f"{question_word} are the {attribute} of {definition_target}?"

        # Pattern 2: General replacement of "it" / "its" / "this" with the target entity
        rewritten = re.sub(r"\bits\b", f"{definition_target}'s", query, flags=re.IGNORECASE)
        rewritten = re.sub(r"\b(?:it|this|that)\b", definition_target, rewritten, flags=re.IGNORECASE)

        return rewritten

"""
Prompts package (`src/prompts/`) isolating prompt templates and formatting helpers
from retrieval and generation business logic.
"""

from src.prompts.rag_prompts import (
    RAG_SYSTEM_PROMPT,
    RAG_USER_PROMPT_TEMPLATE,
    build_rag_prompt,
    format_chat_history,
    format_context_passages,
)

__all__ = [
    "RAG_SYSTEM_PROMPT",
    "RAG_USER_PROMPT_TEMPLATE",
    "format_context_passages",
    "format_chat_history",
    "build_rag_prompt",
]

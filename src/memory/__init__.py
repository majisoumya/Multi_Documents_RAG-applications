"""
Conversation management package (`src/memory/`) responsible for dialogue sessions,
message turns, sliding history windows, and automatic running summarization.

Cleanly separated from retrieval and vector store operations.
"""

from src.memory.base import BaseConversationManager
from src.memory.chat_history import SQLAlchemyConversationManager
from src.memory.models import (
    ChatMessage,
    ConversationContext,
    ConversationSession,
    MessageRole,
)

__all__ = [
    "BaseConversationManager",
    "SQLAlchemyConversationManager",
    "MessageRole",
    "ChatMessage",
    "ConversationSession",
    "ConversationContext",
]

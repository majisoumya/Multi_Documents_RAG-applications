"""
Abstract base interface for conversation management (`BaseConversationManager`).

Ensures clean separation of dialogue management, persistence, sliding window limiting,
and running summarization from vector retrieval and embedding operations.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from src.memory.models import (
    ChatMessage,
    ConversationContext,
    ConversationSession,
    MessageRole,
)


class BaseConversationManager(ABC):
    """Abstract interface for managing dialogue sessions and limiting message history."""

    @abstractmethod
    def create_conversation(
        self,
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConversationSession:
        """Create and initialize a new conversation session.

        Args:
            conversation_id (Optional[str]): Optional custom session ID. If None, derives a UUID.
            metadata (Optional[Dict[str, Any]]): Optional initial session metadata.

        Returns:
            ConversationSession: The created session model.
        """
        pass

    @abstractmethod
    def get_conversation(self, conversation_id: str) -> Optional[ConversationSession]:
        """Retrieve a conversation session by its ID.

        Args:
            conversation_id (str): The target session identifier.

        Returns:
            Optional[ConversationSession]: The session model or None if not found.
        """
        pass

    @abstractmethod
    def list_conversations(self) -> List[Dict[str, Any]]:
        """List all active conversation sessions along with title, summary, and message counts.

        Returns:
            List[Dict[str, Any]]: List of session summary dictionaries.
        """
        pass

    @abstractmethod
    def add_message(
        self,
        conversation_id: str,
        role: MessageRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ChatMessage:
        """Append a user, assistant, or system message to the conversation history.

        Args:
            conversation_id (str): Target session ID.
            role (MessageRole): Role classification ('user', 'assistant', etc.).
            content (str): Text content of the message.
            metadata (Optional[Dict[str, Any]]): Additional attributes or citations.

        Returns:
            ChatMessage: The persisted message model.
        """
        pass

    @abstractmethod
    def get_messages(
        self, conversation_id: str, limit: Optional[int] = None
    ) -> List[ChatMessage]:
        """Retrieve chronological messages for a conversation session.

        Args:
            conversation_id (str): Target session ID.
            limit (Optional[int]): Optional maximum number of recent messages to return.

        Returns:
            List[ChatMessage]: Chronological list of messages.
        """
        pass

    def get_conversation_history(
        self, conversation_id: str, max_turns: Optional[int] = None, limit: Optional[int] = None
    ) -> List[ChatMessage]:
        """Convenience alias to retrieve chronological messages for a conversation session.

        Args:
            conversation_id (str): Target session ID.
            max_turns (Optional[int]): Maximum number of recent dialogue turns (each turn = 2 messages).
            limit (Optional[int]): Maximum number of individual messages.

        Returns:
            List[ChatMessage]: Chronological list of messages.
        """
        effective_limit = limit if limit is not None else (max_turns * 2 if max_turns is not None else None)
        return self.get_messages(conversation_id=conversation_id, limit=effective_limit)

    @abstractmethod
    def get_context_for_llm(
        self, conversation_id: str, window_size: Optional[int] = None
    ) -> ConversationContext:
        """Retrieve bounded conversation context (running summary + recent verbatim turns).

        Args:
            conversation_id (str): Target session ID.
            window_size (Optional[int]): Number of recent turns to keep verbatim.

        Returns:
            ConversationContext: Bounded context containing summary of older turns and recent messages.
        """
        pass

    @abstractmethod
    def summarize_conversation(self, conversation_id: str) -> Optional[str]:
        """Trigger summary generation for older messages outside the active sliding window.

        Args:
            conversation_id (str): Target session ID.

        Returns:
            Optional[str]: The updated running summary string.
        """
        pass

    @abstractmethod
    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation session and all its accumulated messages.

        Args:
            conversation_id (str): Target session ID.

        Returns:
            bool: True if deleted successfully.
        """
        pass

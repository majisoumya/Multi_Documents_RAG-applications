"""
Domain models for conversation sessions, dialogue turns, and bounded context windows.

Decoupled from retrieval models to ensure single responsibility and modularity across the RAG system.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, Field


class MessageRole(str, Enum):
    """Role classification of the conversation participant."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class ChatMessage(BaseModel):
    """Represents a single message turn within a conversation session."""

    message_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for the message.",
    )
    conversation_id: str = Field(
        ..., description="Identifier of the parent conversation session."
    )
    role: MessageRole = Field(
        ..., description="Role of the sender ('user', 'assistant', 'system')."
    )
    content: str = Field(..., description="Text content of the message.")
    timestamp: datetime = Field(
        default_factory=datetime.utcnow, description="Creation timestamp."
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata (e.g., token usage, retrieved source citations).",
    )


class ConversationSession(BaseModel):
    """Represents a conversation dialogue session and its accumulated summary and metadata."""

    conversation_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique session identifier (`conversation_id`).",
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    summary: Optional[str] = Field(
        default=None,
        description="Running summary of older conversation turns beyond the active sliding window.",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConversationContext(BaseModel):
    """Bounded conversation context returned for LLM prompt construction and memory limiting."""

    conversation_id: str
    summary: Optional[str] = Field(
        default=None,
        description="Summary of earlier dialogue turns prior to the sliding window.",
    )
    messages: List[ChatMessage] = Field(
        default_factory=list,
        description="Most recent verbatim dialogue turns within the active sliding window.",
    )

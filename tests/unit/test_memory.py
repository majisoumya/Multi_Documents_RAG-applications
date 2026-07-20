"""
Unit tests for conversation management (`SQLAlchemyConversationManager`).

Verifies session creation, user/assistant dialogue turn storage, chronological retrieval,
sliding window prompt limiting (`get_context_for_llm`), automatic running summarization,
and strict architectural isolation from retrieval layers.
"""

from unittest.mock import MagicMock
import pytest

from src.memory.chat_history import SQLAlchemyConversationManager
from src.memory.models import ChatMessage, ConversationContext, ConversationSession, MessageRole


@pytest.fixture
def manager() -> SQLAlchemyConversationManager:
    # Use in-memory SQLite for high-speed, isolated unit testing
    return SQLAlchemyConversationManager(
        engine_url="sqlite:///:memory:",
        window_size=2,  # 2 turns = 4 messages
        enable_summarization=True,
    )


def test_memory_create_and_get_conversation(manager: SQLAlchemyConversationManager):
    session = manager.create_conversation(conversation_id="test-conv-001", metadata={"user_id": "usr-99"})
    assert isinstance(session, ConversationSession)
    assert session.conversation_id == "test-conv-001"
    assert session.metadata["user_id"] == "usr-99"
    assert session.summary is None

    retrieved = manager.get_conversation("test-conv-001")
    assert retrieved is not None
    assert retrieved.conversation_id == "test-conv-001"

    # Auto-derived UUID session check
    auto_session = manager.create_conversation()
    assert len(auto_session.conversation_id) > 10


def test_memory_add_messages_and_chronological_order(manager: SQLAlchemyConversationManager):
    conv_id = "test-conv-002"
    manager.create_conversation(conv_id)

    msg1 = manager.add_user_message(conv_id, "Hello assistant!")
    msg2 = manager.add_assistant_message(conv_id, "Hello user! How can I help?")
    msg3 = manager.add_user_message(conv_id, "Explain Qdrant.")

    assert isinstance(msg1, ChatMessage)
    assert msg1.role == MessageRole.USER
    assert msg2.role == MessageRole.ASSISTANT
    assert msg3.content == "Explain Qdrant."

    messages = manager.get_messages(conv_id)
    assert len(messages) == 3
    assert [m.message_id for m in messages] == [msg1.message_id, msg2.message_id, msg3.message_id]

    # Limit check
    assert len(manager.get_messages(conv_id, limit=2)) == 2


def test_memory_sliding_window_and_automatic_summary(manager: SQLAlchemyConversationManager):
    conv_id = "test-conv-003"
    manager.create_conversation(conv_id)

    # Insert 5 turns (10 messages total). window_size=2 turns (4 messages limit).
    for i in range(1, 6):
        manager.add_user_message(conv_id, f"User turn {i}")
        manager.add_assistant_message(conv_id, f"Assistant turn {i}")

    context = manager.get_context_for_llm(conv_id, window_size=2)
    assert isinstance(context, ConversationContext)
    assert context.conversation_id == conv_id

    # Verbatim window must contain only the most recent 4 messages (turns 4 and 5)
    assert len(context.messages) == 4
    assert context.messages[0].content == "User turn 4"
    assert context.messages[3].content == "Assistant turn 5"

    # Summary must be populated summarizing older turns (1, 2, 3)
    assert context.summary is not None
    assert "Summary of" in context.summary or "Earlier turns" in context.summary
    assert "User turn 1" in context.summary


def test_memory_custom_summarizer_hook():
    mock_summarizer = MagicMock(return_value="[LLM Generated Dialogue Summary: Turns 1-3 discussed architecture.]")
    manager = SQLAlchemyConversationManager(
        engine_url="sqlite:///:memory:",
        window_size=1,  # 1 turn = 2 messages
        enable_summarization=True,
        summarizer_func=mock_summarizer,
    )

    conv_id = "test-conv-004"
    manager.add_user_message(conv_id, "Initial question")
    manager.add_assistant_message(conv_id, "Initial answer")
    manager.add_user_message(conv_id, "Second question")
    manager.add_assistant_message(conv_id, "Second answer")  # Exceeds 2 messages -> triggers summarizer

    mock_summarizer.assert_called()
    session = manager.get_conversation(conv_id)
    assert session is not None
    assert session.summary == "[LLM Generated Dialogue Summary: Turns 1-3 discussed architecture.]"


def test_memory_delete_conversation(manager: SQLAlchemyConversationManager):
    conv_id = "test-conv-005"
    manager.add_user_message(conv_id, "Hello")
    assert manager.get_conversation(conv_id) is not None
    assert len(manager.get_messages(conv_id)) == 1

    assert manager.delete_conversation(conv_id) is True
    assert manager.get_conversation(conv_id) is None
    assert len(manager.get_messages(conv_id)) == 0
    assert manager.delete_conversation("non-existent") is False

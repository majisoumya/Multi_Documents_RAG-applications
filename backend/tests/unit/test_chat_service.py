"""
Unit tests for the end-to-end Conversational RAG Service (`ChatService`).

Verifies exact execution sequence:
1. Session creation / registration
2. Dialogue history loading
3. Retrieval Pipeline delegation (`RetrievalResult`)
4. Structured Generation delegation (`RAGResponse`)
5. Turn persistence (`add_message`)
6. Typed `ChatResponse` output formatting.
"""

from unittest.mock import MagicMock
import pytest
from langchain_core.documents import Document

from src.memory.models import ChatMessage, ConversationSession
from src.models.schemas import ChatResponse, RAGResponse, RetrievalResult
from src.orchestrator.chat_service import ChatService


@pytest.fixture
def mock_retrieval() -> MagicMock:
    pipeline = MagicMock()
    doc = Document(page_content="Qdrant supports HNSW indexing.", metadata={"title": "Qdrant Doc"})
    pipeline.run.return_value = RetrievalResult(
        original_question="How does Qdrant index?",
        rewritten_question="How does Qdrant index vectors?",
        generated_queries=["Qdrant HNSW indexing"],
        selected_chunks=[doc],
        relevance_scores=[0.95],
        source_metadata=[{"title": "Qdrant Doc"}],
    )
    return pipeline


@pytest.fixture
def mock_generator() -> MagicMock:
    generator = MagicMock()
    generator.generate.return_value = RAGResponse(
        answer="Qdrant uses HNSW indexing for fast search.",
        summary="Qdrant relies on HNSW.",
        key_points=["HNSW vector indexing"],
        sources=["[Source 1] Qdrant Doc"],
        confidence=0.95,
        follow_up_questions=["Can I configure HNSW parameters?"],
    )
    return generator


@pytest.fixture
def mock_memory() -> MagicMock:
    memory = MagicMock()
    # Mock create_conversation returning a clean session
    memory.create_conversation.return_value = ConversationSession(
        conversation_id="session-456",
        metadata={},
    )
    return memory


def test_chat_service_new_session(
    mock_retrieval: MagicMock,
    mock_generator: MagicMock,
    mock_memory: MagicMock,
):
    # No prior history when creating a new session
    mock_memory.get_conversation_history.return_value = []

    service = ChatService(
        retrieval_pipeline=mock_retrieval,
        generator=mock_generator,
        memory_manager=mock_memory,
    )

    response = service.chat(question="How does Qdrant index?")

    # 1. Verify response structure
    assert isinstance(response, ChatResponse)
    assert response.conversation_id == "session-456"
    assert response.question == "How does Qdrant index?"
    assert response.answer == "Qdrant uses HNSW indexing for fast search."
    assert response.confidence == 0.95
    assert len(response.sources) == 1

    # 2. Verify memory interactions
    mock_memory.create_conversation.assert_called_once()
    assert mock_memory.add_message.call_count == 2
    mock_memory.add_message.assert_any_call(conversation_id="session-456", role="user", content="How does Qdrant index?")
    mock_memory.add_message.assert_any_call(conversation_id="session-456", role="assistant", content="Qdrant uses HNSW indexing for fast search.")


def test_chat_service_existing_session_with_history(
    mock_retrieval: MagicMock,
    mock_generator: MagicMock,
    mock_memory: MagicMock,
):
    mock_memory.get_conversation.return_value = ConversationSession(conversation_id="existing-abc", metadata={})
    mock_memory.get_conversation_history.return_value = [
        ChatMessage(message_id="msg-1", conversation_id="existing-abc", role="user", content="Tell me about Qdrant."),
        ChatMessage(message_id="msg-2", conversation_id="existing-abc", role="assistant", content="It is a vector db."),
    ]

    service = ChatService(
        retrieval_pipeline=mock_retrieval,
        generator=mock_generator,
        memory_manager=mock_memory,
    )

    response = service.chat(question="How does it index?", conversation_id="existing-abc", window_size=4)

    assert response.conversation_id == "existing-abc"
    # Verify exact dialogue history passed to retrieval pipeline
    _, retrieval_kwargs = mock_retrieval.run.call_args
    assert retrieval_kwargs["chat_history"] == [
        {"role": "user", "content": "Tell me about Qdrant."},
        {"role": "assistant", "content": "It is a vector db."},
    ]


def test_chat_service_validation(mock_retrieval: MagicMock, mock_generator: MagicMock, mock_memory: MagicMock):
    service = ChatService(retrieval_pipeline=mock_retrieval, generator=mock_generator, memory_manager=mock_memory)
    with pytest.raises(ValueError, match="cannot be empty"):
        service.chat("")
    with pytest.raises(ValueError, match="cannot be empty"):
        service.chat("   ")

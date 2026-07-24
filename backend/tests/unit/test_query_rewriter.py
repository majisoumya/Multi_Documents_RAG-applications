"""
Unit tests for conversation-aware query rewriter (`ConversationQueryRewriter`).

Verifies standalone short-circuiting, pronoun disambiguation (`"What are its benefits?"` ->
`"What are the benefits of Retrieval-Augmented Generation?"`), custom hook callbacks,
Mistral LLM invocation, and deterministic fallback heuristics using `unittest.mock`.
"""

from unittest.mock import MagicMock
import pytest

from src.memory.models import ChatMessage, ConversationContext, MessageRole
from src.models.schemas import QueryRewriteResult
from src.retrieval.query_rewriter import ConversationQueryRewriter


@pytest.fixture
def rewriter() -> ConversationQueryRewriter:
    return ConversationQueryRewriter()


def test_query_rewriter_already_standalone_short_circuit(rewriter: ConversationQueryRewriter):
    query = "What is Retrieval-Augmented Generation?"
    history = "User: Hello\nAssistant: Hi there!"

    result = rewriter.rewrite(query, history)
    assert isinstance(result, QueryRewriteResult)
    assert result.original_query == query
    assert result.rewritten_query == query
    assert result.was_rewritten is False
    assert result.reasoning == "already_standalone"

    # Also test rewrite_query helper
    assert rewriter.rewrite_query(query, history) == query


def test_query_rewriter_exact_user_example_heuristic(rewriter: ConversationQueryRewriter):
    history = (
        "User: What is RAG?\n"
        "Assistant: RAG means Retrieval-Augmented Generation."
    )
    query = "What are its benefits?"

    result = rewriter.rewrite(query, history)
    assert result.was_rewritten is True
    assert result.rewritten_query == "What are the benefits of Retrieval-Augmented Generation?"
    assert result.reasoning == "rule_based_fallback"


def test_query_rewriter_general_pronoun_heuristic(rewriter: ConversationQueryRewriter):
    history = [
        {"role": "user", "content": "What is Qdrant?"},
        {"role": "assistant", "content": "Qdrant is a high-performance vector engine."},
    ]
    query = "How fast is it?"

    result = rewriter.rewrite(query, history)
    assert result.was_rewritten is True
    assert "Qdrant" in result.rewritten_query


def test_query_rewriter_custom_rewriter_func():
    mock_func = MagicMock(return_value="Disambiguated Standalone Search Query")
    rewriter = ConversationQueryRewriter(rewriter_func=mock_func)

    history = [
        ChatMessage(conversation_id="c-1", role=MessageRole.USER, content="Tell me about FastAPI."),
        ChatMessage(conversation_id="c-1", role=MessageRole.ASSISTANT, content="FastAPI is a Python web framework."),
    ]
    query = "Is it asynchronous?"

    result = rewriter.rewrite(query, history)
    mock_func.assert_called_once()
    assert result.was_rewritten is True
    assert result.rewritten_query == "Disambiguated Standalone Search Query"
    assert result.reasoning == "custom_rewriter_func"


def test_query_rewriter_mistral_llm_client():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "What is the memory usage of the Qdrant vector database?"
    mock_llm.invoke.return_value = mock_response

    rewriter = ConversationQueryRewriter(llm_client=mock_llm)
    history = ConversationContext(
        conversation_id="c-2",
        summary="Earlier chat covered Qdrant installation.",
        messages=[
            ChatMessage(conversation_id="c-2", role=MessageRole.USER, content="We installed Qdrant."),
            ChatMessage(conversation_id="c-2", role=MessageRole.ASSISTANT, content="Great, Qdrant is ready."),
        ],
    )
    query = "And what about its memory?"

    result = rewriter.rewrite(query, history)
    mock_llm.invoke.assert_called_once()
    assert result.was_rewritten is True
    assert result.rewritten_query == "What is the memory usage of the Qdrant vector database?"
    assert result.reasoning == "llm_mistral"


def test_query_rewriter_validation(rewriter: ConversationQueryRewriter):
    with pytest.raises(ValueError, match="cannot be empty"):
        rewriter.rewrite("")
    with pytest.raises(ValueError, match="cannot be empty"):
        rewriter.rewrite("   ")

"""
Unit tests for the GeminiEmbeddingService (`src/embeddings/embedder.py`).

Verifies encapsulation behind `BaseEmbeddingService`, batch slicing (`embed_documents`),
singleton model caching (`get_embedding_service`), input validation, and API exception
handling using `unittest.mock`.
"""

from unittest.mock import MagicMock, patch
import pytest

from src.embeddings.base import BaseEmbeddingService
from src.embeddings.embedder import GeminiEmbeddingService, get_embedding_service


@pytest.fixture
def mock_google_client() -> MagicMock:
    """Fixture returning a mock GoogleGenerativeAIEmbeddings client."""
    mock = MagicMock()
    mock.embed_query.return_value = [0.1] * 768
    mock.embed_documents.side_effect = lambda texts: [[0.2] * 768 for _ in texts]
    return mock


@patch("src.embeddings.embedder.GoogleGenerativeAIEmbeddings")
def test_embedder_initialization_and_interface(mock_genai_cls: MagicMock, mock_google_client: MagicMock):
    mock_genai_cls.return_value = mock_google_client

    service = GeminiEmbeddingService(
        model_name="models/text-embedding-004",
        dimensions=768,
        api_key="test-key",
        batch_size=32,
    )
    assert isinstance(service, BaseEmbeddingService)
    assert service.model_name == "models/text-embedding-004"
    assert service.dimensions == 768
    assert service.batch_size == 32

    mock_genai_cls.assert_called_once_with(
        model="models/text-embedding-004",
        output_dimensionality=768,
        google_api_key="test-key",
    )


@patch("src.embeddings.embedder.GoogleGenerativeAIEmbeddings")
def test_embedder_initialization_validation_and_error(mock_genai_cls: MagicMock):
    with pytest.raises(ValueError, match="batch_size must be positive"):
        GeminiEmbeddingService(batch_size=0)

    with pytest.raises(ValueError, match="dimensions must be positive"):
        GeminiEmbeddingService(dimensions=0)

    mock_genai_cls.side_effect = Exception("API connection refused")
    with pytest.raises(RuntimeError, match="Initialization of Gemini embedding model.*failed"):
        GeminiEmbeddingService()


@patch("src.embeddings.embedder.GoogleGenerativeAIEmbeddings")
def test_embedder_embed_query(mock_genai_cls: MagicMock, mock_google_client: MagicMock):
    mock_genai_cls.return_value = mock_google_client
    service = GeminiEmbeddingService()

    vector = service.embed_query("  What is Reciprocal Rank Fusion?  ")
    assert len(vector) == 768
    mock_google_client.embed_query.assert_called_once_with("What is Reciprocal Rank Fusion?")

    with pytest.raises(ValueError, match="cannot be empty or whitespace"):
        service.embed_query("   ")

    mock_google_client.embed_query.side_effect = Exception("Quota exceeded")
    with pytest.raises(RuntimeError, match="Failed to embed query via Gemini model"):
        service.embed_query("Valid query string")


@patch("src.embeddings.embedder.GoogleGenerativeAIEmbeddings")
def test_embedder_embed_documents_batching(mock_genai_cls: MagicMock, mock_google_client: MagicMock):
    mock_genai_cls.return_value = mock_google_client
    service = GeminiEmbeddingService(batch_size=2)

    texts = ["Doc 1", "Doc 2", "Doc 3", "Doc 4", "Doc 5"]
    vectors = service.embed_documents(texts)

    assert len(vectors) == 5
    # With batch_size=2 and 5 items, embed_documents on the underlying client is called exactly 3 times
    assert mock_google_client.embed_documents.call_count == 3
    mock_google_client.embed_documents.assert_any_call(["Doc 1", "Doc 2"])
    mock_google_client.embed_documents.assert_any_call(["Doc 3", "Doc 4"])
    mock_google_client.embed_documents.assert_any_call(["Doc 5"])


@patch("src.embeddings.embedder.GoogleGenerativeAIEmbeddings")
def test_embedder_embed_documents_validation_and_errors(mock_genai_cls: MagicMock, mock_google_client: MagicMock):
    mock_genai_cls.return_value = mock_google_client
    service = GeminiEmbeddingService()

    with pytest.raises(ValueError, match="must be a non-empty list"):
        service.embed_documents([])  # type: ignore

    # List containing only empty strings should return empty list gracefully without calling API
    res = service.embed_documents(["", "   "])
    assert res == []
    mock_google_client.embed_documents.assert_not_called()

    mock_google_client.embed_documents.side_effect = Exception("Network error during batch")
    with pytest.raises(RuntimeError, match="Failed to batch embed documents via Gemini model"):
        service.embed_documents(["Valid document text"])


@patch("src.embeddings.embedder.GoogleGenerativeAIEmbeddings")
def test_embedder_singleton_caching(mock_genai_cls: MagicMock, mock_google_client: MagicMock):
    mock_genai_cls.return_value = mock_google_client

    # Clear lru_cache for testing
    get_embedding_service.cache_clear()

    service1 = get_embedding_service()
    service2 = get_embedding_service()

    assert id(service1) == id(service2)
    # Underlying client should only be instantiated once
    mock_genai_cls.assert_called_once()

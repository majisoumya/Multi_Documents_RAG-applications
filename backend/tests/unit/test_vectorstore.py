"""
Unit tests for QdrantVectorStore (`src/vectorstore/store.py`).

Verifies collection initialization, deterministic UUID5 generation from `chunk_id`,
upserting embeddings/content/metadata, payload filter deletion by `document_id`, and
similarity search scoring (`query_points`) using `unittest.mock`.
"""

from unittest.mock import MagicMock, patch
import uuid
import pytest
from langchain_core.documents import Document
from qdrant_client import models

from src.vectorstore.store import QdrantVectorStore


@pytest.fixture
def mock_qdrant_client() -> MagicMock:
    client = MagicMock()
    client.collection_exists.return_value = False
    return client


@pytest.fixture
def mock_embedding_service() -> MagicMock:
    service = MagicMock()
    service.dimensions = 768
    service.embed_query.return_value = [0.1] * 768
    service.embed_documents.side_effect = lambda texts: [[0.2] * 768 for _ in texts]
    return service


@pytest.fixture
def store(mock_qdrant_client: MagicMock, mock_embedding_service: MagicMock) -> QdrantVectorStore:
    return QdrantVectorStore(
        client=mock_qdrant_client,
        embedding_service=mock_embedding_service,
        collection_name="test_collection",
        dense_vector_name="dense",
    )


def test_vectorstore_collection_creation_and_check(store: QdrantVectorStore, mock_qdrant_client: MagicMock):
    # Collection does not exist initially
    assert store.create_collection_if_not_exists() is True
    mock_qdrant_client.collection_exists.assert_called_once_with("test_collection")
    mock_qdrant_client.create_collection.assert_called_once_with(
        collection_name="test_collection",
        vectors_config={"dense": models.VectorParams(size=768, distance=models.Distance.COSINE)},
    )

    # When collection already exists
    mock_qdrant_client.reset_mock()
    mock_qdrant_client.collection_exists.return_value = True
    assert store.create_collection_if_not_exists() is True
    mock_qdrant_client.create_collection.assert_not_called()


def test_vectorstore_insert_documents_auto_embedding(store: QdrantVectorStore, mock_qdrant_client: MagicMock, mock_embedding_service: MagicMock):
    docs = [
        Document(
            page_content="Chunk content A",
            metadata={"chunk_id": "chunk-101", "document_id": "parent-1", "source_type": "pdf"},
        ),
        Document(
            page_content="Chunk content B",
            metadata={"chunk_id": "chunk-102", "document_id": "parent-1", "source_type": "pdf"},
        ),
    ]

    point_ids = store.insert_documents(docs)
    assert len(point_ids) == 2

    expected_id_1 = str(uuid.uuid5(uuid.NAMESPACE_DNS, "chunk-101"))
    expected_id_2 = str(uuid.uuid5(uuid.NAMESPACE_DNS, "chunk-102"))
    assert point_ids == [expected_id_1, expected_id_2]

    mock_embedding_service.embed_documents.assert_called_once_with(["Chunk content A", "Chunk content B"])
    mock_qdrant_client.upsert.assert_called_once()

    call_kwargs = mock_qdrant_client.upsert.call_args.kwargs
    assert call_kwargs["collection_name"] == "test_collection"
    points = call_kwargs["points"]
    assert len(points) == 2

    p1 = points[0]
    assert p1.id == expected_id_1
    assert p1.payload["chunk_id"] == "chunk-101"
    assert p1.payload["document_id"] == "parent-1"
    assert p1.payload["page_content"] == "Chunk content A"
    assert p1.vector == {"dense": [0.2] * 768}


def test_vectorstore_insert_documents_validation_and_empty(store: QdrantVectorStore):
    assert store.insert_documents([]) == []

    doc = Document(page_content="Text")
    with pytest.raises(ValueError, match="Number of embeddings.*must exactly match number of documents"):
        store.insert_documents([doc], embeddings=[[0.1] * 768, [0.2] * 768])


def test_vectorstore_delete_by_document_id(store: QdrantVectorStore, mock_qdrant_client: MagicMock):
    assert store.delete_by_document_id("parent-doc-777") is True

    mock_qdrant_client.delete.assert_called_once()
    call_kwargs = mock_qdrant_client.delete.call_args.kwargs
    assert call_kwargs["collection_name"] == "test_collection"

    selector = call_kwargs["points_selector"]
    assert isinstance(selector, models.Filter)
    condition = selector.must[0]
    assert condition.key == "document_id"
    assert condition.match.value == "parent-doc-777"

    with pytest.raises(ValueError, match="document_id must be a non-empty string"):
        store.delete_by_document_id("   ")


def test_vectorstore_search_similarity(store: QdrantVectorStore, mock_qdrant_client: MagicMock, mock_embedding_service: MagicMock):
    # Mock query_points response
    mock_response = MagicMock()
    mock_response.points = [
        models.ScoredPoint(
            id="uuid-1",
            version=1,
            score=0.91,
            payload={
                "page_content": "Retrieved passage text.",
                "document_id": "doc-888",
                "source_type": "pdf",
                "page_number": 5,
            },
            vector=None,
        )
    ]
    mock_qdrant_client.query_points.return_value = mock_response

    results = store.search_similarity(
        query="What is Qdrant?",
        top_k=3,
        score_threshold=0.75,
        filter_conditions={"source_type": "pdf"},
    )

    assert len(results) == 1
    doc, score = results[0]
    assert isinstance(doc, Document)
    assert doc.page_content == "Retrieved passage text."
    assert doc.metadata["document_id"] == "doc-888"
    assert doc.metadata["page_number"] == 5
    assert "page_content" not in doc.metadata  # Popped out cleanly during extraction
    assert score == 0.91

    mock_embedding_service.embed_query.assert_called_once_with("What is Qdrant?")
    mock_qdrant_client.query_points.assert_called_once()
    call_kwargs = mock_qdrant_client.query_points.call_args.kwargs
    assert call_kwargs["collection_name"] == "test_collection"
    assert call_kwargs["query"] == [0.1] * 768
    assert call_kwargs["using"] == "dense"
    assert call_kwargs["limit"] == 3
    assert call_kwargs["score_threshold"] == 0.75
    assert call_kwargs["with_payload"] is True

    q_filter = call_kwargs["query_filter"]
    assert isinstance(q_filter, models.Filter)
    assert q_filter.must[0].key == "source_type"
    assert q_filter.must[0].match.value == "pdf"


def test_vectorstore_search_similarity_validation(store: QdrantVectorStore):
    with pytest.raises(ValueError, match="cannot be empty"):
        store.search_similarity("")
    with pytest.raises(ValueError, match="top_k must be positive"):
        store.search_similarity("valid query", top_k=0)

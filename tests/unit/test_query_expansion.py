"""
Unit tests for Multi-Query Retriever (`MultiQueryRetriever`).

Verifies generation of 3 to 5 semantic alternative queries (`generate_queries`), preservation
of the original question, chunk deduplication across queries (`retrieve`), and maximum
similarity score retention using `unittest.mock`.
"""

from unittest.mock import MagicMock
import pytest
from langchain_core.documents import Document

from src.models.schemas import MultiQueryResult
from src.retrieval.query_expansion import MultiQueryRetriever


@pytest.fixture
def mock_vector_store() -> MagicMock:
    store = MagicMock()
    return store


@pytest.fixture
def retriever(mock_vector_store: MagicMock) -> MultiQueryRetriever:
    return MultiQueryRetriever(vector_store=mock_vector_store, num_queries=4)


def test_multi_query_generate_queries_bounds_and_filtering(retriever: MultiQueryRetriever):
    original = "What is Retrieval-Augmented Generation?"
    queries = retriever.generate_queries(original)

    # Requirement: Generate 3 to 5 alternative search queries
    assert 3 <= len(queries) <= 5
    # Requirement: Avoid duplicate of original query in alternative variations
    assert original not in queries
    assert all(isinstance(q, str) and len(q.strip()) > 0 for q in queries)


def test_multi_query_generate_queries_custom_hook():
    mock_hook = MagicMock(return_value=[
        "1. Qdrant vector database architecture",
        "2. Qdrant key features and indexing speed",
        "3. How to use Qdrant for semantic search",
    ])
    retriever = MultiQueryRetriever(generator_func=mock_hook, num_queries=3)

    queries = retriever.generate_queries("Explain Qdrant.")
    mock_hook.assert_called_once_with("Explain Qdrant.")
    assert len(queries) == 3
    # Ensure numbering prefix (1., 2.) was stripped cleanly during normalization
    assert queries[0] == "Qdrant vector database architecture"
    assert queries[1] == "Qdrant key features and indexing speed"
    assert queries[2] == "How to use Qdrant for semantic search"


def test_multi_query_generate_queries_mistral_llm():
    mock_llm = MagicMock()
    mock_response = MagicMock()
    mock_response.content = (
        "1. Benefits of hierarchical chunking in RAG\n"
        "2. Why recursive text splitting improves retrieval accuracy\n"
        "3. Semantic boundary detection for document chunks\n"
    )
    mock_llm.invoke.return_value = mock_response

    retriever = MultiQueryRetriever(llm_client=mock_llm, num_queries=3)
    queries = retriever.generate_queries("Why use hierarchical chunking?")

    mock_llm.invoke.assert_called_once()
    assert len(queries) == 3
    assert queries[0] == "Benefits of hierarchical chunking in RAG"
    assert queries[1] == "Why recursive text splitting improves retrieval accuracy"


def test_multi_query_retrieve_deduplication_and_score_maximization(
    retriever: MultiQueryRetriever, mock_vector_store: MagicMock
):
    # Mock search side effects for original query and generated variations
    def fake_search(query: str, top_k: int, score_threshold: float = None, filter_conditions: dict = None):
        if "What is Qdrant?" in query:
            return [
                (Document(page_content="Qdrant overview text", metadata={"chunk_id": "c-001"}), 0.82),
                (Document(page_content="Qdrant installation", metadata={"chunk_id": "c-002"}), 0.71),
            ]
        else:
            # Generated variation matches c-001 with HIGHER score (0.94 vs 0.82) plus a new chunk c-003
            return [
                (Document(page_content="Qdrant overview text", metadata={"chunk_id": "c-001"}), 0.94),
                (Document(page_content="Qdrant HNSW graph index", metadata={"chunk_id": "c-003"}), 0.88),
            ]

    mock_vector_store.search_similarity.side_effect = fake_search

    result = retriever.retrieve("What is Qdrant?", top_k_per_query=2)

    assert isinstance(result, MultiQueryResult)
    assert result.original_query == "What is Qdrant?"
    assert 3 <= len(result.generated_queries) <= 5

    # Requirement 4 & 5: Deduplicate chunks and preserve maximum similarity score
    docs = result.retrieved_documents
    assert len(docs) == 3  # c-001, c-002, and c-003

    # Sorted descending by score: c-001 (0.94), c-003 (0.88), c-002 (0.71)
    assert docs[0].metadata["chunk_id"] == "c-001"
    assert docs[0].metadata["retrieval_score"] == 0.94  # Maximized across queries (0.94 vs 0.82)
    assert docs[1].metadata["chunk_id"] == "c-003"
    assert docs[1].metadata["retrieval_score"] == 0.88
    assert docs[2].metadata["chunk_id"] == "c-002"
    assert docs[2].metadata["retrieval_score"] == 0.71

    # Verify original question plus generated queries were all searched
    assert mock_vector_store.search_similarity.call_count >= 4


def test_multi_query_validation(retriever: MultiQueryRetriever):
    with pytest.raises(ValueError, match="cannot be empty"):
        retriever.generate_queries("")
    with pytest.raises(ValueError, match="cannot be empty"):
        retriever.retrieve("   ")
    with pytest.raises(ValueError, match="top_k_per_query must be positive"):
        retriever.retrieve("valid query", top_k_per_query=0)

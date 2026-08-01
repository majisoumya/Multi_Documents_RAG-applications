"""
Unit tests for Hybrid Retrieval (`DenseRetriever`, `KeywordRetriever`, `HybridRetriever`).

Verifies strict separation of dense and keyword classes, Okapi BM25 calculation,
scroll fallback indexing, candidate merging, chunk deduplication (`chunk_id`), and
Reciprocal Rank Fusion (RRF) calculation accuracy using `unittest.mock`.
"""

from unittest.mock import MagicMock
import pytest
from langchain_core.documents import Document

from src.retrieval.retriever import DenseRetriever, HybridRetriever, KeywordRetriever


@pytest.fixture
def mock_vector_store() -> MagicMock:
    return MagicMock()


def test_dense_retriever_delegates_to_vector_store(mock_vector_store: MagicMock):
    retriever = DenseRetriever(vector_store=mock_vector_store)
    mock_vector_store.search_similarity.return_value = [
        (Document(page_content="Dense hit 1", metadata={"chunk_id": "c1"}), 0.89)
    ]

    results = retriever.search("dense query", top_k=3)
    mock_vector_store.search_similarity.assert_called_once_with(
        query="dense query", top_k=3, score_threshold=None, filter_conditions=None
    )
    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == "c1"


def test_keyword_retriever_bm25_scoring():
    docs = [
        Document(page_content="Qdrant is a high performance vector search engine.", metadata={"chunk_id": "k1"}),
        Document(page_content="FastAPI is a modern asynchronous Python web framework.", metadata={"chunk_id": "k2"}),
        Document(page_content="Qdrant supports HNSW graph indexing and payload filtering.", metadata={"chunk_id": "k3"}),
    ]
    retriever = KeywordRetriever(documents=docs)

    results = retriever.search("Qdrant indexing", top_k=2)
    assert len(results) == 2
    # k3 ("Qdrant supports HNSW graph indexing...") matches both 'Qdrant' and 'indexing'
    assert results[0][0].metadata["chunk_id"] == "k3"
    # k1 matches 'Qdrant'
    assert results[1][0].metadata["chunk_id"] == "k1"
    assert results[0][1] > results[1][1] > 0.0


def test_keyword_retriever_scroll_fallback(mock_vector_store: MagicMock):
    mock_vector_store.scroll_documents.return_value = [
        Document(page_content="Scrolled chunk about hierarchical splitting", metadata={"chunk_id": "s1"}),
        Document(page_content="Scrolled chunk about something else", metadata={"chunk_id": "s2"}),
    ]
    retriever = KeywordRetriever(vector_store=mock_vector_store)

    results = retriever.search("hierarchical splitting", top_k=5)
    mock_vector_store.scroll_documents.assert_called_once()
    assert len(results) == 1
    assert results[0][0].metadata["chunk_id"] == "s1"


def test_hybrid_retriever_merge_dedup_and_rrf_ranking():
    # Setup mock dense hits (rank 1: doc_a, rank 2: doc_b)
    doc_a = Document(page_content="Doc A text", metadata={"chunk_id": "chunk_a"})
    doc_b = Document(page_content="Doc B text", metadata={"chunk_id": "chunk_b"})
    doc_c = Document(page_content="Doc C text", metadata={"chunk_id": "chunk_c"})

    mock_dense = MagicMock()
    mock_dense.search.return_value = [(doc_a, 0.90), (doc_b, 0.80)]

    # Setup mock keyword hits (rank 1: doc_b, rank 2: doc_c)
    mock_keyword = MagicMock()
    mock_keyword.search.return_value = [(doc_b, 15.2), (doc_c, 8.4)]

    hybrid = HybridRetriever(
        dense_retriever=mock_dense,
        keyword_retriever=mock_keyword,
        rrf_k=60,
    )

    results = hybrid.search("test hybrid query", top_k=3, use_rrf=True)

    # Requirement 3 & 4: Merge results and remove duplicates (chunk_b appears in both lists!)
    assert len(results) == 3
    ids = [doc.metadata["chunk_id"] for doc, _ in results]
    assert set(ids) == {"chunk_a", "chunk_b", "chunk_c"}

    # Requirement 5: Rank candidates using RRF formula
    # chunk_b is rank 2 in dense (1/62) and rank 1 in keyword (1/61) => 1/62 + 1/61 ≈ 0.032522
    # chunk_a is rank 1 in dense (1/61) and not in keyword => 1/61 ≈ 0.016393
    # chunk_c is not in dense and rank 2 in keyword (1/62) => 1/62 ≈ 0.016129
    assert results[0][0].metadata["chunk_id"] == "chunk_b"
    assert results[1][0].metadata["chunk_id"] == "chunk_a"
    assert results[2][0].metadata["chunk_id"] == "chunk_c"

    # Verify RRF scores attached to metadata
    assert results[0][0].metadata["dense_rank"] == 2
    assert results[0][0].metadata["keyword_rank"] == 1
    assert pytest.approx(results[0][1], 1e-5) == (1.0 / 62.0 + 1.0 / 61.0) / (2.0 / 61.0)


def test_retriever_validation():
    dense = DenseRetriever()
    keyword = KeywordRetriever()
    hybrid = HybridRetriever()

    for ret in (dense, keyword, hybrid):
        with pytest.raises(ValueError, match="cannot be empty"):
            ret.search("")
        with pytest.raises(ValueError, match="top_k must be positive"):
            ret.search("valid query", top_k=0)

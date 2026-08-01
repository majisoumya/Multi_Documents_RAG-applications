"""
Unit tests for Candidate Document Re-ranking (`HeuristicReranker`, `CrossEncoderReranker`,
`MistralLLMReranker`, `ConfigurableReranker`).

Verifies relevance calculation accuracy, candidate sorting (`top_n`), score thresholds,
metadata injection (`rerank_score`, `prior_retrieval_score`), and strict independence from
vector databases and ingestion pipelines using `unittest.mock`.
"""

from unittest.mock import MagicMock
import pytest
from langchain_core.documents import Document

from src.retrieval.reranker import (
    ConfigurableReranker,
    CrossEncoderReranker,
    HeuristicReranker,
    MistralLLMReranker,
)


def test_heuristic_reranker_sorting_and_metadata():
    query = "What is Reciprocal Rank Fusion in Qdrant?"
    doc_exact = Document(
        page_content="Reciprocal Rank Fusion in Qdrant merges dense and sparse results.",
        metadata={"chunk_id": "c-exact", "title": "Hybrid Search Guide"},
    )
    doc_partial = Document(
        page_content="Qdrant supports dense semantic vector similarity indexing.",
        metadata={"chunk_id": "c-partial"},
    )
    doc_irrelevant = Document(
        page_content="FastAPI creates asynchronous Python APIs cleanly.",
        metadata={"chunk_id": "c-irrelevant"},
    )

    candidates = [(doc_partial, 0.75), (doc_irrelevant, 0.60), (doc_exact, 0.85)]
    reranker = HeuristicReranker()
    ranked = reranker.rerank(query, candidates, top_n=2)

    assert len(ranked) == 2
    # Exact overlap + phrase + title boost ranks c-exact #1
    assert ranked[0][0].metadata["chunk_id"] == "c-exact"
    assert ranked[0][0].metadata["rerank_score"] > ranked[1][0].metadata["rerank_score"]
    assert ranked[0][0].metadata["prior_retrieval_score"] == 0.85
    # Partial overlap ranks #2
    assert ranked[1][0].metadata["chunk_id"] == "c-partial"


def test_cross_encoder_reranker_custom_scorer():
    doc1 = Document(page_content="Low relevance passage", metadata={"chunk_id": "doc-1"})
    doc2 = Document(page_content="High relevance passage", metadata={"chunk_id": "doc-2"})

    mock_scorer = MagicMock(return_value=[0.15, 0.98])
    reranker = CrossEncoderReranker(scorer_func=mock_scorer)

    results = reranker.rerank("Query text", [doc1, doc2])
    mock_scorer.assert_called_once()
    assert len(results) == 2
    assert results[0][0].metadata["chunk_id"] == "doc-2"
    assert results[0][1] == 0.98
    assert results[1][0].metadata["chunk_id"] == "doc-1"
    assert results[1][1] == 0.15


def test_mistral_llm_reranker_parsing():
    doc_a = Document(page_content="Text A", metadata={"chunk_id": "a"})
    doc_b = Document(page_content="Text B", metadata={"chunk_id": "b"})

    mock_llm = MagicMock()
    mock_resp_a = MagicMock()
    mock_resp_a.content = "Relevance Score (0.0 to 10.0): 3.5"
    mock_resp_b = MagicMock()
    mock_resp_b.content = "Relevance Score (0.0 to 10.0): 9.2"
    mock_llm.invoke.side_effect = [mock_resp_a, mock_resp_b]

    reranker = MistralLLMReranker(llm_client=mock_llm)
    ranked = reranker.rerank("Explain RAG", [doc_a, doc_b])

    assert mock_llm.invoke.call_count == 2
    # doc_b scored 9.2/10 = 0.92, doc_a scored 3.5/10 = 0.35
    assert ranked[0][0].metadata["chunk_id"] == "b"
    assert pytest.approx(ranked[0][1], 1e-4) == 0.92
    assert ranked[1][0].metadata["chunk_id"] == "a"
    assert pytest.approx(ranked[1][1], 1e-4) == 0.35


def test_configurable_reranker_strategy_switching_and_independence():
    doc_1 = Document(page_content="Passage 1 text", metadata={"chunk_id": "c1"})
    doc_2 = Document(page_content="Passage 2 text", metadata={"chunk_id": "c2"})

    mock_cross = MagicMock()
    mock_cross.rerank.return_value = [(doc_2, 0.95), (doc_1, 0.40)]

    mock_llm = MagicMock()
    mock_llm.rerank.return_value = [(doc_1, 0.88)]

    router = ConfigurableReranker(
        strategy="cross_encoder",
        cross_encoder_reranker=mock_cross,
        llm_reranker=mock_llm,
    )

    # Test routing to cross_encoder
    docs = router.rerank_documents("query", [doc_1, doc_2])
    assert len(docs) == 2
    assert docs[0].metadata["chunk_id"] == "c2"
    mock_cross.rerank.assert_called_once()

    # Switch strategy to llm on the fly
    router.strategy = "llm"
    docs_llm = router.rerank_documents("query", [doc_1, doc_2])
    assert len(docs_llm) == 1
    assert docs_llm[0].metadata["chunk_id"] == "c1"
    mock_llm.rerank.assert_called_once()


def test_reranker_validation_and_threshold():
    reranker = HeuristicReranker()

    with pytest.raises(ValueError, match="cannot be empty"):
        reranker.rerank("", [Document(page_content="text")])

    docs = [
        Document(page_content="match query exactly", metadata={"chunk_id": "high"}),
        Document(page_content="completely unrelated passage", metadata={"chunk_id": "low"}),
    ]
    # Test score threshold filtering out the low scoring document
    candidates = [(docs[0], 0.9), (docs[1], 0.1)]
    filtered = reranker.rerank("match query exactly", candidates, score_threshold=0.50)
    assert len(filtered) == 1
    assert filtered[0][0].metadata["chunk_id"] == "high"


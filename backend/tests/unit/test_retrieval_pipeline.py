"""
Unit tests for the end-to-end Retrieval Pipeline (`RetrievalPipeline`).

Verifies exact execution sequence (Query Rewriting → Multi-Query Generation →
Hybrid Retrieval across variations → Fusion & Deduplication by `chunk_id` →
Candidate Re-ranking → Typed `RetrievalResult` output) using `unittest.mock`.
"""

from unittest.mock import MagicMock
import pytest
from langchain_core.documents import Document

from src.models.schemas import QueryRewriteResult, RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline


@pytest.fixture
def mock_rewriter() -> MagicMock:
    rewriter = MagicMock()
    rewriter.rewrite_query.return_value = QueryRewriteResult(
        original_query="What are its key features?",
        rewritten_query="What are the key features of Qdrant?",
        was_rewritten=True,
        reasoning="general_pronoun",
    )
    return rewriter


@pytest.fixture
def mock_multi_query() -> MagicMock:
    mq = MagicMock()
    mq.generate_queries.return_value = [
        "Qdrant vector database features",
        "Qdrant indexing capabilities and performance",
        "Why choose Qdrant for semantic search",
    ]
    return mq


@pytest.fixture
def mock_hybrid() -> MagicMock:
    hybrid = MagicMock()
    doc_1 = Document(page_content="Qdrant features HNSW indexing", metadata={"chunk_id": "chunk-1", "source_type": "pdf"})
    doc_2 = Document(page_content="Qdrant payload filtering performance", metadata={"chunk_id": "chunk-2", "source_type": "docx"})
    doc_3 = Document(page_content="General architecture details", metadata={"chunk_id": "chunk-3", "source_type": "web"})

    # Return overlapping chunks across different query variations
    def fake_hybrid_search(query: str, top_k: int, **kwargs):
        if "features of Qdrant" in query:
            return [(doc_1, 0.85), (doc_2, 0.70)]
        elif "vector database features" in query:
            # chunk-1 appears again with a higher score!
            return [(doc_1, 0.92), (doc_3, 0.65)]
        else:
            return [(doc_2, 0.78), (doc_3, 0.60)]

    hybrid.search.side_effect = fake_hybrid_search
    return hybrid


@pytest.fixture
def mock_reranker() -> MagicMock:
    reranker = MagicMock()
    doc_1 = Document(page_content="Qdrant features HNSW indexing", metadata={"chunk_id": "chunk-1", "source_type": "pdf"})
    doc_2 = Document(page_content="Qdrant payload filtering performance", metadata={"chunk_id": "chunk-2", "source_type": "docx"})
    # Reranker scores and reorders candidates against the standalone query
    reranker.rerank.return_value = [(doc_2, 0.96), (doc_1, 0.88)]
    return reranker


def test_retrieval_pipeline_end_to_end_flow(
    mock_rewriter: MagicMock,
    mock_multi_query: MagicMock,
    mock_hybrid: MagicMock,
    mock_reranker: MagicMock,
):
    pipeline = RetrievalPipeline(
        query_rewriter=mock_rewriter,
        multi_query_retriever=mock_multi_query,
        hybrid_retriever=mock_hybrid,
        reranker=mock_reranker,
    )

    chat_history = [{"role": "user", "content": "Tell me about Qdrant vector store."}]
    result = pipeline.run(
        question="What are its key features?",
        chat_history=chat_history,
        top_k=2,
        fetch_k_per_query=5,
    )

    # 1. Verify typed return structure
    assert isinstance(result, RetrievalResult)
    assert result.original_question == "What are its key features?"
    assert result.rewritten_question == "What are the key features of Qdrant?"
    assert len(result.generated_queries) == 3
    assert result.generated_queries[0] == "Qdrant vector database features"

    # 2. Verify selected chunks, relevance scores, and source metadata
    assert len(result.selected_chunks) == 2
    assert result.selected_chunks[0].metadata["chunk_id"] == "chunk-2"
    assert result.selected_chunks[1].metadata["chunk_id"] == "chunk-1"
    assert result.relevance_scores == [0.96, 0.88]
    assert len(result.source_metadata) == 2
    assert result.source_metadata[0]["source_type"] == "docx"
    assert result.source_metadata[1]["source_type"] == "pdf"

    # 3. Verify component invocation sequence
    mock_rewriter.rewrite_query.assert_called_once_with(
        chat_history=chat_history, latest_question="What are its key features?"
    )
    mock_multi_query.generate_queries.assert_called_once_with(query="What are the key features of Qdrant?")
    # Hybrid search called 4 times (1 rewritten + 3 generated variations)
    assert mock_hybrid.search.call_count == 4

    # 4. Verify fusion and deduplication before reranking
    # Total hits across 4 calls: (doc_1, doc_2) + (doc_1, doc_3) + (doc_2, doc_3) + (doc_2, doc_3)
    # Deduplicated unique chunks should be exactly 3 (chunk-1, chunk-2, chunk-3)
    rerank_args, rerank_kwargs = mock_reranker.rerank.call_args
    assert rerank_kwargs["query"] == "What are the key features of Qdrant?"
    assert len(rerank_kwargs["candidates"]) == 3
    assert rerank_kwargs["top_n"] == 2


def test_retrieval_pipeline_validation():
    pipeline = RetrievalPipeline()

    with pytest.raises(ValueError, match="cannot be empty"):
        pipeline.run("")
    with pytest.raises(ValueError, match="top_k must be positive"):
        pipeline.run("valid query", top_k=0)
    with pytest.raises(ValueError, match="fetch_k_per_query must be positive"):
        pipeline.run("valid query", fetch_k_per_query=-1)

"""
Unit tests for Structured LLM Output generation (`StructuredGenerator` & `RAGResponse`).

Verifies Pydantic validation and field normalization (`confidence`, `sources`),
native structured generation (`with_structured_output`), JSON extraction from markdown
code blocks, and graceful fallback handling when LLM output is malformed or errors.
"""

from unittest.mock import MagicMock
import pytest
from langchain_core.documents import Document

from src.generation.generator import StructuredGenerator
from src.models.schemas import RAGResponse, RetrievalResult


@pytest.fixture
def sample_retrieval_result() -> RetrievalResult:
    doc = Document(
        page_content="Qdrant supports HNSW vector indexing.",
        metadata={"title": "Qdrant Guide", "source_location": "https://qdrant.tech/docs"},
    )
    return RetrievalResult(
        original_question="What indexing does Qdrant use?",
        rewritten_question="What vector indexing does Qdrant use?",
        generated_queries=["Qdrant indexing algorithm"],
        selected_chunks=[doc],
        relevance_scores=[0.95],
        source_metadata=[{"title": "Qdrant Guide", "source_location": "https://qdrant.tech/docs"}],
    )


def test_rag_response_pydantic_validation_and_normalization():
    # Test confidence normalization across floats, percentages, and labels
    resp_float = RAGResponse(answer="Ans", summary="Sum", confidence=0.95)
    assert resp_float.confidence == 0.95

    resp_pct = RAGResponse(answer="Ans", summary="Sum", confidence="85%")
    assert resp_pct.confidence == 0.85

    resp_label = RAGResponse(answer="Ans", summary="Sum", confidence="High")
    assert resp_label.confidence == "High"

    # Test normalization when sources or key_points are passed as dicts
    resp_dict_sources = RAGResponse(
        answer="Ans",
        summary="Sum",
        sources=[{"id": 1, "title": "Qdrant Guide"}],
    )
    assert resp_dict_sources.sources == ["id: 1 | title: Qdrant Guide"]


def test_structured_generator_native_output(sample_retrieval_result: RetrievalResult):
    mock_llm = MagicMock()
    expected_resp = RAGResponse(
        answer="Qdrant uses HNSW vector indexing.",
        summary="Qdrant uses HNSW.",
        key_points=["HNSW algorithm"],
        sources=["[Source 1] Qdrant Guide (https://qdrant.tech/docs)"],
        confidence=0.95,
        follow_up_questions=["How fast is HNSW?"],
    )
    mock_structured = MagicMock()
    mock_structured.invoke.return_value = expected_resp
    mock_llm.with_structured_output.return_value = mock_structured

    generator = StructuredGenerator(llm_client=mock_llm)
    result = generator.generate("What indexing does Qdrant use?", sample_retrieval_result)

    assert result == expected_resp
    mock_llm.with_structured_output.assert_called_once_with(RAGResponse)
    mock_structured.invoke.assert_called_once()


def test_structured_generator_json_extraction_fallback(sample_retrieval_result: RetrievalResult):
    # Mock LLM without with_structured_output (or where it raises AttributeError) returning markdown JSON
    mock_llm = MagicMock(spec=["invoke"])
    mock_resp = MagicMock()
    mock_resp.content = """Here is your validated structured output:
```json
{
  "answer": "Qdrant supports HNSW vector indexing.",
  "summary": "HNSW indexing is supported.",
  "key_points": ["HNSW indexing"],
  "sources": ["[Source 1] Qdrant Guide"],
  "confidence": 0.92,
  "follow_up_questions": ["Can I tune HNSW parameters?"]
}
```"""
    mock_llm.invoke.return_value = mock_resp

    generator = StructuredGenerator(llm_client=mock_llm)
    result = generator.generate("What indexing does Qdrant use?", sample_retrieval_result)

    assert isinstance(result, RAGResponse)
    assert result.answer == "Qdrant supports HNSW vector indexing."
    assert result.confidence == 0.92
    assert result.key_points == ["HNSW indexing"]


def test_structured_generator_graceful_fallback_and_error(sample_retrieval_result: RetrievalResult):
    mock_llm = MagicMock(spec=["invoke"])
    # 1. Test when LLM returns raw unstructured text without JSON
    mock_resp = MagicMock()
    mock_resp.content = "Qdrant uses HNSW indexing.\n- High speed\n- Scalable memory"
    mock_llm.invoke.return_value = mock_resp

    generator = StructuredGenerator(llm_client=mock_llm)
    result = generator.generate("What indexing does Qdrant use?", sample_retrieval_result)

    assert isinstance(result, RAGResponse)
    assert result.answer == "Qdrant uses HNSW indexing.\n- High speed\n- Scalable memory"
    assert "High speed" in result.key_points
    assert len(result.sources) == 1
    assert result.confidence == 0.85

    # 2. Test graceful handling when LLM client raises an exception
    mock_llm.invoke.side_effect = RuntimeError("API Rate Limit Exceeded")
    result_err = generator.generate("What indexing does Qdrant use?", sample_retrieval_result)

    assert isinstance(result_err, RAGResponse)
    assert "I cannot answer this question based on the provided context." in result_err.answer
    assert result_err.confidence == 0.0

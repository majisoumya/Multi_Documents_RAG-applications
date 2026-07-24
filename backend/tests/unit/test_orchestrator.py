"""
Unit tests for IngestionOrchestrator (`src/orchestrator/pipeline.py`).

Verifies the complete end-to-end chaining (`SourceDetector -> Loader -> Cleaner -> Chunker -> VectorStore`),
duplicate document skipping (`skipped_duplicate`), re-ingestion deletion (`re_ingested`),
and error propagation across all subsystem stages using `unittest.mock`.
"""

from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document

from src.models.schemas import IngestionResult, SourceDetectionResult, SourceType
from src.orchestrator.pipeline import IngestionOrchestrator


@pytest.fixture
def mock_ingestion_pipeline() -> MagicMock:
    pipeline = MagicMock()
    detection = SourceDetectionResult(
        source_type=SourceType.PDF,
        input_uri="docs/architecture.pdf",
        is_url=False,
    )
    pipeline.detect_source.return_value = detection

    mock_loader_cls = MagicMock()
    mock_loader = MagicMock()
    mock_loader.document_id = "doc-pdf-888"
    mock_loader.load.return_value = [
        Document(
            page_content="Raw PDF text",
            metadata={"document_id": "doc-pdf-888", "source_type": "pdf", "page_number": 1},
        )
    ]
    mock_loader_cls.return_value = mock_loader
    pipeline._registry = {SourceType.PDF: mock_loader_cls}

    pipeline._normalize_metadata.side_effect = lambda doc, det, doc_id: doc
    return pipeline


@pytest.fixture
def mock_cleaner() -> MagicMock:
    cleaner = MagicMock()
    cleaner.clean_documents.return_value = [
        Document(
            page_content="Cleaned PDF text",
            metadata={"document_id": "doc-pdf-888", "source_type": "pdf", "page_number": 1},
        )
    ]
    return cleaner


@pytest.fixture
def mock_chunker() -> MagicMock:
    chunker = MagicMock()
    chunker.chunk_documents.return_value = [
        Document(
            page_content="Chunk 1",
            metadata={"document_id": "doc-pdf-888", "chunk_id": "doc-pdf-888_chunk_0"},
        ),
        Document(
            page_content="Chunk 2",
            metadata={"document_id": "doc-pdf-888", "chunk_id": "doc-pdf-888_chunk_1"},
        ),
    ]
    return chunker


@pytest.fixture
def mock_vector_store() -> MagicMock:
    store = MagicMock()
    store.insert_documents.return_value = ["uuid-point-1", "uuid-point-2"]
    store.delete_by_document_id.return_value = True

    # Mock client collection check returning no existing points by default
    store.client.collection_exists.return_value = True
    count_mock = MagicMock()
    count_mock.count = 0
    store.client.count.return_value = count_mock
    store.collection_name = "test_col"
    return store


@pytest.fixture
def orchestrator(
    mock_ingestion_pipeline: MagicMock,
    mock_cleaner: MagicMock,
    mock_chunker: MagicMock,
    mock_vector_store: MagicMock,
) -> IngestionOrchestrator:
    return IngestionOrchestrator(
        ingestion_pipeline=mock_ingestion_pipeline,
        cleaner=mock_cleaner,
        chunker=mock_chunker,
        vector_store=mock_vector_store,
    )


def test_orchestrator_fresh_ingestion_success(
    orchestrator: IngestionOrchestrator,
    mock_ingestion_pipeline: MagicMock,
    mock_cleaner: MagicMock,
    mock_chunker: MagicMock,
    mock_vector_store: MagicMock,
):
    result = orchestrator.ingest("docs/architecture.pdf")

    assert isinstance(result, IngestionResult)
    assert result.document_id == "doc-pdf-888"
    assert result.source_type == "pdf"
    assert result.chunks_created == 2
    assert result.status == "success"

    mock_ingestion_pipeline.detect_source.assert_called_once_with("docs/architecture.pdf")
    mock_cleaner.clean_documents.assert_called_once()
    mock_chunker.chunk_documents.assert_called_once()
    mock_vector_store.insert_documents.assert_called_once()
    mock_vector_store.delete_by_document_id.assert_not_called()


def test_orchestrator_duplicate_skipping(
    orchestrator: IngestionOrchestrator,
    mock_cleaner: MagicMock,
    mock_chunker: MagicMock,
    mock_vector_store: MagicMock,
):
    # Simulate existing points in Qdrant
    count_mock = MagicMock()
    count_mock.count = 42
    mock_vector_store.client.count.return_value = count_mock

    result = orchestrator.ingest("docs/architecture.pdf", re_ingest=False)

    assert result.status == "skipped_duplicate"
    assert result.chunks_created == 42
    assert result.document_id == "doc-pdf-888"

    # Ensure clean skips without doing any extraction/cleaning/chunking
    mock_cleaner.clean_documents.assert_not_called()
    mock_chunker.chunk_documents.assert_not_called()
    mock_vector_store.insert_documents.assert_not_called()


def test_orchestrator_re_ingestion_with_deletion(
    orchestrator: IngestionOrchestrator,
    mock_cleaner: MagicMock,
    mock_chunker: MagicMock,
    mock_vector_store: MagicMock,
):
    # Simulate existing points in Qdrant
    count_mock = MagicMock()
    count_mock.count = 10
    mock_vector_store.client.count.return_value = count_mock

    result = orchestrator.ingest("docs/architecture.pdf", re_ingest=True)

    assert result.status == "re_ingested"
    assert result.chunks_created == 2

    # Verify existing points were deleted prior to re-inserting fresh chunks
    mock_vector_store.delete_by_document_id.assert_called_once_with("doc-pdf-888")
    mock_cleaner.clean_documents.assert_called_once()
    mock_chunker.chunk_documents.assert_called_once()
    mock_vector_store.insert_documents.assert_called_once()


def test_orchestrator_empty_stages_error_propagation(
    orchestrator: IngestionOrchestrator,
    mock_ingestion_pipeline: MagicMock,
    mock_cleaner: MagicMock,
    mock_chunker: MagicMock,
):
    # Case 1: Loader yields 0 documents
    loader_cls = mock_ingestion_pipeline._registry[SourceType.PDF]
    loader_cls.return_value.load.return_value = []

    res1 = orchestrator.ingest("docs/architecture.pdf")
    assert res1.status == "error"
    assert res1.chunks_created == 0
    assert "Loader yielded 0 documents" in str(res1.message)

    # Case 2: Cleaner yields 0 documents
    loader_cls.return_value.load.return_value = [Document(page_content="Text")]
    mock_cleaner.clean_documents.return_value = []

    res2 = orchestrator.ingest("docs/architecture.pdf")
    assert res2.status == "error"
    assert res2.chunks_created == 0
    assert "empty after cleaning" in str(res2.message)

    # Case 3: Chunker yields 0 chunks
    mock_cleaner.clean_documents.return_value = [Document(page_content="Text")]
    mock_chunker.chunk_documents.return_value = []

    res3 = orchestrator.ingest("docs/architecture.pdf")
    assert res3.status == "error"
    assert res3.chunks_created == 0
    assert "Chunker produced 0 chunks" in str(res3.message)

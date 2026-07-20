"""
Unit tests for the unified IngestionPipeline (`src/ingestion/pipeline.py`).

Verifies source detection, automatic loader selection across all supported sources,
extensible custom loader registration, and metadata normalization into standardized Documents.
"""

from pathlib import Path
from typing import Iterator, Optional
from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document

from src.ingestion.loaders.base import BaseLoader
from src.ingestion.pipeline import IngestionPipeline
from src.models.schemas import SourceType


class DummyCustomLoader(BaseLoader):
    """Custom mock loader for testing registry extensibility."""
    def __init__(self, file_path: str, document_id: Optional[str] = None, **kwargs):
        self.file_path = file_path
        self.document_id = document_id or "dummy-doc-123"

    def lazy_load(self) -> Iterator[Document]:
        yield Document(
            page_content="Dummy content loaded via custom loader.",
            metadata={"custom_key": "custom_val", "document_id": self.document_id},
        )


@pytest.fixture
def pipeline() -> IngestionPipeline:
    return IngestionPipeline()


def test_pipeline_detect_source(pipeline: IngestionPipeline, tmp_path: Path):
    pdf_file = tmp_path / "report.pdf"
    pdf_file.touch()

    res_pdf = pipeline.detect_source(pdf_file)
    assert res_pdf.source_type == SourceType.PDF
    assert not res_pdf.is_url

    res_web = pipeline.detect_source("https://example.com/blog")
    assert res_web.source_type == SourceType.WEBSITE
    assert res_web.is_url


def test_pipeline_detect_unknown_source_raises(pipeline: IngestionPipeline):
    with pytest.raises(ValueError, match="Unsupported or unknown source type"):
        pipeline.detect_source("unknown_file.bin")


def test_pipeline_load_local_txt_and_normalize_metadata(pipeline: IngestionPipeline, tmp_path: Path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Hello from unified ingestion pipeline.", encoding="utf-8")

    docs = pipeline.load(txt_file, document_id="unified-txt-001")
    assert len(docs) == 1
    doc = docs[0]
    assert doc.page_content == "Hello from unified ingestion pipeline."
    assert doc.metadata["document_id"] == "unified-txt-001"
    assert doc.metadata["source_type"] == SourceType.TXT.value
    assert doc.metadata["source_uri"] == str(txt_file)
    assert doc.metadata["source_name"] == "notes.txt"
    assert doc.metadata["is_url"] is False


@patch("src.ingestion.loaders.web_loader.WebLoader.load")
def test_pipeline_load_url_with_normalized_metadata(mock_load: MagicMock, pipeline: IngestionPipeline):
    mock_load.return_value = [
        Document(
            page_content="Extracted website content.",
            metadata={"title": "Example Domain", "source_name": "Example Domain", "document_id": "web-hash-999"},
        )
    ]

    docs = pipeline.load("https://example.com/page")
    assert len(docs) == 1
    doc = docs[0]
    assert doc.page_content == "Extracted website content."
    assert doc.metadata["source_type"] == SourceType.WEBSITE.value
    assert doc.metadata["source_uri"] == "https://example.com/page"
    assert doc.metadata["is_url"] is True
    assert doc.metadata["source_name"] == "Example Domain"
    assert doc.metadata["document_id"] == "web-hash-999"


def test_pipeline_extensible_register_loader(pipeline: IngestionPipeline, tmp_path: Path):
    # Register DummyCustomLoader for PDF
    pipeline.register_loader(SourceType.PDF, DummyCustomLoader)

    pdf_file = tmp_path / "custom.pdf"
    pdf_file.touch()

    docs = pipeline.load(pdf_file)
    assert len(docs) == 1
    assert docs[0].page_content == "Dummy content loaded via custom loader."
    assert docs[0].metadata["custom_key"] == "custom_val"
    assert docs[0].metadata["source_type"] == SourceType.PDF.value
    assert docs[0].metadata["document_id"] == "dummy-doc-123"


def test_pipeline_register_loader_invalid_type_raises(pipeline: IngestionPipeline):
    class NotALoader:
        pass

    with pytest.raises(TypeError, match="must be a subclass of BaseLoader"):
        pipeline.register_loader(SourceType.PDF, NotALoader)  # type: ignore

"""
Unit tests for the PDFLoader component (`src/ingestion/loaders/pdf_loader.py`).

Verifies text extraction accuracy, page number preservation, deterministic document IDs,
and proper LangChain `Document` formatting using PyMuPDF (`fitz`).
"""

import pytest
from pathlib import Path
from typing import Iterator
import fitz
from langchain_core.documents import Document

from src.ingestion.loaders.pdf_loader import PDFLoader
from src.models.schemas import SourceType


@pytest.fixture
def sample_pdf_path(tmp_path: Path) -> Path:
    """Fixture that generates a temporary 2-page PDF document for testing."""
    pdf_path = tmp_path / "sample_test.pdf"
    doc = fitz.open()

    # Page 1
    page1 = doc.new_page()
    page1.insert_text((50, 50), "This is the first page of our multi-source RAG application test.")

    # Page 2
    page2 = doc.new_page()
    page2.insert_text((50, 50), "Second page contains details about PyMuPDF layout extraction.")

    doc.save(pdf_path)
    doc.close()
    return pdf_path


def test_pdf_loader_initialization_and_deterministic_id(sample_pdf_path: Path):
    loader1 = PDFLoader(sample_pdf_path)
    loader2 = PDFLoader(sample_pdf_path)

    assert loader1.source_name == "sample_test.pdf"
    assert loader1.document_id == loader2.document_id
    assert len(loader1.document_id) == 16


def test_pdf_loader_custom_document_id(sample_pdf_path: Path):
    loader = PDFLoader(sample_pdf_path, document_id="custom-pdf-id-999")
    assert loader.document_id == "custom-pdf-id-999"


def test_pdf_loader_file_not_found():
    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        PDFLoader("non_existent_document_xyz.pdf")


def test_pdf_loader_lazy_load_returns_iterator(sample_pdf_path: Path):
    loader = PDFLoader(sample_pdf_path)
    iterator = loader.lazy_load()
    assert isinstance(iterator, Iterator)
    first_doc = next(iterator)
    assert isinstance(first_doc, Document)


def test_pdf_loader_load_extraction_and_metadata(sample_pdf_path: Path):
    loader = PDFLoader(sample_pdf_path)
    docs = loader.load()

    # Check total documents matches page count
    assert len(docs) == 2

    # Check Page 1
    doc1 = docs[0]
    assert isinstance(doc1, Document)
    assert "first page of our multi-source RAG application test" in doc1.page_content
    assert doc1.metadata["source_type"] == SourceType.PDF.value
    assert doc1.metadata["source_name"] == "sample_test.pdf"
    assert doc1.metadata["page_number"] == 1
    assert doc1.metadata["document_id"] == loader.document_id
    assert doc1.metadata["total_pages"] == 2

    # Check Page 2
    doc2 = docs[1]
    assert isinstance(doc2, Document)
    assert "Second page contains details about PyMuPDF" in doc2.page_content
    assert doc2.metadata["source_type"] == SourceType.PDF.value
    assert doc2.metadata["source_name"] == "sample_test.pdf"
    assert doc2.metadata["page_number"] == 2
    assert doc2.metadata["document_id"] == loader.document_id
    assert doc2.metadata["total_pages"] == 2

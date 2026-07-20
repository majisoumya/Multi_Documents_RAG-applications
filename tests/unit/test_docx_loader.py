"""
Unit tests for the DOCXLoader component (`src/ingestion/loaders/docx_loader.py`).

Verifies extraction of headings, paragraphs, and tables in reading order, running
heading hierarchy preservation, deterministic ID generation, and LangChain `Document`
formatting using `python-docx`.
"""

import pytest
from pathlib import Path
from typing import Iterator
import docx
from langchain_core.documents import Document

from src.ingestion.loaders.docx_loader import DOCXLoader
from src.models.schemas import SourceType


@pytest.fixture
def sample_docx_path(tmp_path: Path) -> Path:
    """Fixture that generates a temporary structured DOCX document for testing."""
    docx_path = tmp_path / "sample_test.docx"
    doc = docx.Document()

    # Title (Level 0)
    doc.add_heading("Architecture Design Document", level=0)
    doc.add_paragraph("This is the introductory overview paragraph.")

    # Heading 1 (Level 1)
    doc.add_heading("Section 1: Ingestion Engine", level=1)
    doc.add_paragraph("We support PDF and DOCX multi-source loaders.")

    # Heading 2 (Level 2)
    doc.add_heading("Subsection 1.1: DOCX Loader details", level=2)
    doc.add_paragraph("We extract paragraphs and tables maintaining hierarchy.")

    # Table
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Feature"
    table.cell(0, 1).text = "Status"
    table.cell(1, 0).text = "Tables"
    table.cell(1, 1).text = "Supported"

    doc.save(docx_path)
    return docx_path


def test_docx_loader_initialization_and_deterministic_id(sample_docx_path: Path):
    loader1 = DOCXLoader(sample_docx_path)
    loader2 = DOCXLoader(sample_docx_path)

    assert loader1.source_name == "sample_test.docx"
    assert loader1.document_id == loader2.document_id
    assert len(loader1.document_id) == 16


def test_docx_loader_custom_document_id(sample_docx_path: Path):
    loader = DOCXLoader(sample_docx_path, document_id="custom-docx-id-789")
    assert loader.document_id == "custom-docx-id-789"


def test_docx_loader_file_not_found():
    with pytest.raises(FileNotFoundError, match="DOCX file not found"):
        DOCXLoader("non_existent_file_abc.docx")


def test_docx_loader_lazy_load_returns_iterator(sample_docx_path: Path):
    loader = DOCXLoader(sample_docx_path)
    iterator = loader.lazy_load()
    assert isinstance(iterator, Iterator)
    first_doc = next(iterator)
    assert isinstance(first_doc, Document)


def test_docx_loader_load_extraction_and_hierarchy(sample_docx_path: Path):
    loader = DOCXLoader(sample_docx_path)
    docs = loader.load()

    # 3 Headings + 3 Paragraphs + 1 Table = 7 total elements
    assert len(docs) == 7

    # 1. Title Heading
    doc0 = docs[0]
    assert doc0.page_content == "Architecture Design Document"
    assert doc0.metadata["element_type"] == "heading"
    assert doc0.metadata["source_type"] == SourceType.DOCX.value
    assert doc0.metadata["section_title"] == "Architecture Design Document"
    assert doc0.metadata["heading_hierarchy"] == ["Architecture Design Document"]

    # 2. Introductory Paragraph
    doc1 = docs[1]
    assert doc1.page_content == "This is the introductory overview paragraph."
    assert doc1.metadata["element_type"] == "paragraph"
    assert doc1.metadata["section_title"] == "Architecture Design Document"
    assert doc1.metadata["heading_hierarchy"] == ["Architecture Design Document"]

    # 3. Section 1 Heading
    doc2 = docs[2]
    assert doc2.page_content == "Section 1: Ingestion Engine"
    assert doc2.metadata["element_type"] == "heading"
    assert doc2.metadata["section_title"] == "Section 1: Ingestion Engine"
    assert doc2.metadata["heading_hierarchy"] == [
        "Architecture Design Document",
        "Section 1: Ingestion Engine",
    ]

    # 4. Paragraph under Section 1
    doc3 = docs[3]
    assert doc3.page_content == "We support PDF and DOCX multi-source loaders."
    assert doc3.metadata["element_type"] == "paragraph"
    assert doc3.metadata["section_title"] == "Section 1: Ingestion Engine"

    # 5. Subsection 1.1 Heading
    doc4 = docs[4]
    assert doc4.page_content == "Subsection 1.1: DOCX Loader details"
    assert doc4.metadata["element_type"] == "heading"
    assert doc4.metadata["heading_hierarchy"] == [
        "Architecture Design Document",
        "Section 1: Ingestion Engine",
        "Subsection 1.1: DOCX Loader details",
    ]

    # 6. Paragraph under Subsection 1.1
    doc5 = docs[5]
    assert doc5.page_content == "We extract paragraphs and tables maintaining hierarchy."
    assert doc5.metadata["element_type"] == "paragraph"
    assert doc5.metadata["section_title"] == "Subsection 1.1: DOCX Loader details"

    # 7. Table under Subsection 1.1
    doc6 = docs[6]
    assert "Feature | Status" in doc6.page_content
    assert "Tables | Supported" in doc6.page_content
    assert doc6.metadata["element_type"] == "table"
    assert doc6.metadata["section_title"] == "Subsection 1.1: DOCX Loader details"

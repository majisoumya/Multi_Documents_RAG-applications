"""
Unit tests for the DocumentCleaner (`src/ingestion/cleaners/text_cleaner.py`).

Verifies removal of excessive whitespace, duplicate blank lines, and invisible Unicode
characters, while protecting code blocks, tables, headings, and preserving exact metadata across
sample PDF, DOCX, Website, and YouTube Document inputs.
"""

import unicodedata
import pytest
from langchain_core.documents import Document

from src.ingestion.cleaners.text_cleaner import DocumentCleaner
from src.models.schemas import SourceType


@pytest.fixture
def cleaner() -> DocumentCleaner:
    return DocumentCleaner()


def test_cleaner_preserve_metadata(cleaner: DocumentCleaner):
    doc = Document(
        page_content="Some narrative text   with   spaces.",
        metadata={"source_type": SourceType.PDF.value, "page_number": 3, "document_id": "meta-hash-123"},
    )
    cleaned = cleaner.clean(doc)
    assert cleaned.metadata == doc.metadata
    assert cleaned.page_content == "Some narrative text with spaces."


def test_cleaner_excessive_whitespace_and_blank_lines(cleaner: DocumentCleaner):
    raw_text = (
        "First line   has multiple   spaces and trailing whitespace.    \n\n\n\n\n"
        "Second line follows \u00a0 non-breaking spaces \u200b and zero-width space.\n\n\n"
        "Third line."
    )
    doc = Document(page_content=raw_text, metadata={"id": 1})
    cleaned = cleaner.clean(doc)

    expected_text = (
        "First line has multiple spaces and trailing whitespace.\n\n"
        "Second line follows non-breaking spaces and zero-width space.\n\n"
        "Third line."
    )
    assert cleaned.page_content == expected_text


def test_cleaner_unicode_normalization(cleaner: DocumentCleaner):
    # Decomposed e + combining acute accent (NFD)
    decomposed_é = "e\u0301"
    assert len(decomposed_é) == 2

    doc = Document(page_content=f"Decomposed Unicode character: {decomposed_é}", metadata={})
    cleaned = cleaner.clean(doc)

    # NFC composed form é
    composed_é = unicodedata.normalize("NFC", decomposed_é)
    assert len(composed_é) == 1
    assert cleaned.page_content == f"Decomposed Unicode character: {composed_é}"


def test_cleaner_preserve_code_blocks_and_tables(cleaner: DocumentCleaner):
    raw_text = (
        "Here is   some narrative text before code.\n"
        "```python\n"
        "def compute_embedding(text: str) -> list[float]:\n"
        "    # Indented code   with   multiple spaces inside must not be collapsed\n"
        "    return [0.1,   0.2,   0.3]\n"
        "```\n"
        "And here is a table:\n"
        "| Feature   | Status    |\n"
        "| --------- | --------- |\n"
        "| Cleaning  | Preserved |\n"
        "After table   narrative   text."
    )
    doc = Document(page_content=raw_text, metadata={"has_code": True})
    cleaned = cleaner.clean(doc)

    assert "narrative text before code." in cleaned.page_content
    assert "After table narrative text." in cleaned.page_content
    # Code block indentation and multiple spaces preserved inside fenced block
    assert "    # Indented code   with   multiple spaces inside must not be collapsed" in cleaned.page_content
    assert "return [0.1,   0.2,   0.3]" in cleaned.page_content
    # Table rows preserved
    assert "| Feature   | Status    |" in cleaned.page_content


def test_cleaner_pdf_sample_content(cleaner: DocumentCleaner):
    """Test cleaning on simulated layout-aware PDFLoader output."""
    pdf_text = (
        "# 1. System Architecture Overview\n\n\n\n"
        "The RAG application   ingests multi-source documents.\n"
        "Page break header artifacts\u00a0\u00a0\n\n\n"
        "- Item 1: High accuracy\n"
        "- Item 2:   Preserves citations"
    )
    doc = Document(
        page_content=pdf_text,
        metadata={
            "source_type": SourceType.PDF.value,
            "source_name": "architecture.pdf",
            "page_number": 1,
            "total_pages": 15,
            "document_id": "pdf-id-001",
        },
    )
    cleaned = cleaner.clean(doc)

    assert cleaned.metadata["page_number"] == 1
    assert cleaned.metadata["source_name"] == "architecture.pdf"
    assert "# 1. System Architecture Overview\n\nThe RAG application ingests multi-source documents." in cleaned.page_content
    assert "- Item 1: High accuracy\n- Item 2:   Preserves citations" in cleaned.page_content


def test_cleaner_docx_sample_content(cleaner: DocumentCleaner):
    """Test cleaning on simulated structured DOCXLoader output."""
    docx_text = "Section 2:   Vector Retrieval Pipeline   uses Qdrant."
    doc = Document(
        page_content=docx_text,
        metadata={
            "source_type": SourceType.DOCX.value,
            "source_name": "spec.docx",
            "element_type": "paragraph",
            "section_title": "Section 2: Vector Retrieval Pipeline",
            "heading_hierarchy": ["Architecture Design", "Section 2: Vector Retrieval Pipeline"],
            "document_id": "docx-id-002",
        },
    )
    cleaned = cleaner.clean(doc)

    assert cleaned.page_content == "Section 2: Vector Retrieval Pipeline uses Qdrant."
    assert cleaned.metadata["heading_hierarchy"] == ["Architecture Design", "Section 2: Vector Retrieval Pipeline"]


def test_cleaner_website_sample_content(cleaner: DocumentCleaner):
    """Test cleaning on simulated WebLoader output with zero-width spaces and double spaces."""
    web_text = (
        "Hybrid Search\n\n\n\n"
        "We combine dense vector similarity \u200b with sparse BM25   keyword matching.\n\n\n"
        "Reciprocal Rank Fusion (RRF)   normalizes and merges rankings."
    )
    doc = Document(
        page_content=web_text,
        metadata={
            "source_type": SourceType.WEBSITE.value,
            "source_name": "Hybrid Search Guide",
            "title": "Hybrid Search Guide",
            "url": "https://example.com/hybrid-search",
            "document_id": "web-id-003",
        },
    )
    cleaned = cleaner.clean(doc)

    expected = (
        "Hybrid Search\n\n"
        "We combine dense vector similarity with sparse BM25 keyword matching.\n\n"
        "Reciprocal Rank Fusion (RRF) normalizes and merges rankings."
    )
    assert cleaned.page_content == expected
    assert cleaned.metadata["url"] == "https://example.com/hybrid-search"


def test_cleaner_youtube_sample_content(cleaner: DocumentCleaner):
    """Test cleaning on simulated YouTubeLoader transcript block."""
    yt_text = "Welcome everyone to our tutorial.   In this session we will   explore embeddings."
    doc = Document(
        page_content=yt_text,
        metadata={
            "source_type": SourceType.YOUTUBE.value,
            "source_name": "Vector Embeddings Tutorial",
            "video_id": "dQw4w9WgXcQ",
            "start_time": 10.5,
            "end_time": 45.2,
            "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s",
            "document_id": "yt-id-004",
        },
    )
    cleaned = cleaner.clean(doc)

    assert cleaned.page_content == "Welcome everyone to our tutorial. In this session we will explore embeddings."
    assert cleaned.metadata["start_time"] == 10.5
    assert cleaned.metadata["source_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=10s"


def test_cleaner_clean_documents_batch(cleaner: DocumentCleaner):
    docs = [
        Document(page_content="Doc 1   spaces", metadata={"i": 1}),
        Document(page_content="", metadata={"i": 2}),  # Empty content should be filtered out
        Document(page_content="Doc 3 \n\n\n lines", metadata={"i": 3}),
    ]
    cleaned_batch = cleaner.clean_documents(docs)
    assert len(cleaned_batch) == 2
    assert cleaned_batch[0].page_content == "Doc 1 spaces"
    assert cleaned_batch[1].page_content == "Doc 3\n\nlines"

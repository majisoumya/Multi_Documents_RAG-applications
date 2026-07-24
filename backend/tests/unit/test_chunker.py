"""
Unit tests for the HierarchicalChunker (`src/ingestion/chunkers/chunker.py`).

Verifies hierarchical splitting on Markdown headers, recursive character splitting fallback,
metadata preservation, and exact generation of `document_id`, `chunk_id`, `parent_section`,
`source_type`, and `source_location` across PDF, DOCX, Website, YouTube, and Markdown inputs.
"""

import pytest
from langchain_core.documents import Document

from src.ingestion.chunkers.chunker import HierarchicalChunker
from src.models.schemas import SourceType


@pytest.fixture
def chunker() -> HierarchicalChunker:
    return HierarchicalChunker(chunk_size=1000, chunk_overlap=200)


def test_chunker_initialization_and_validation():
    chunker = HierarchicalChunker(chunk_size=500, chunk_overlap=50)
    assert chunker.chunk_size == 500
    assert chunker.chunk_overlap == 50

    with pytest.raises(ValueError, match="chunk_size must be positive"):
        HierarchicalChunker(chunk_size=0)

    with pytest.raises(ValueError, match="chunk_overlap.*must be >= 0 and < chunk_size"):
        HierarchicalChunker(chunk_size=100, chunk_overlap=100)


def test_chunker_preserve_parent_metadata_and_required_keys(chunker: HierarchicalChunker):
    doc = Document(
        page_content="Simple text below chunk size limit.",
        metadata={
            "document_id": "test-doc-001",
            "source_type": SourceType.TXT.value,
            "source_name": "readme.txt",
            "custom_key": "custom_value",
        },
    )
    chunks = chunker.chunk(doc)
    assert len(chunks) == 1

    chunk = chunks[0]
    assert chunk.page_content == "Simple text below chunk size limit."
    assert chunk.metadata["document_id"] == "test-doc-001"
    assert chunk.metadata["chunk_id"] == "test-doc-001_chunk_0"
    assert chunk.metadata["parent_section"] == "readme.txt"
    assert chunk.metadata["source_type"] == "txt"
    assert chunk.metadata["source_location"] == "readme.txt"
    assert chunk.metadata["custom_key"] == "custom_value"


def test_chunker_hierarchical_markdown_splitting(chunker: HierarchicalChunker):
    md_content = (
        "# System Architecture\n\n"
        "Overview of the vector retrieval layer.\n\n"
        "## Ingestion Layer\n\n"
        "Details about loaders and splitters."
    )
    doc = Document(
        page_content=md_content,
        metadata={"document_id": "md-hash-999", "source_type": SourceType.MARKDOWN.value, "source_name": "spec.md"},
    )
    chunks = chunker.chunk(doc)

    assert len(chunks) == 2

    # Chunk 0 under `# System Architecture`
    assert chunks[0].metadata["parent_section"] == "System Architecture"
    assert chunks[0].metadata["chunk_id"] == "md-hash-999_chunk_0"
    assert "Overview of the vector retrieval layer." in chunks[0].page_content

    # Chunk 1 under `## Ingestion Layer`
    assert chunks[1].metadata["parent_section"] == "System Architecture > Ingestion Layer"
    assert chunks[1].metadata["chunk_id"] == "md-hash-999_chunk_1"
    assert "Details about loaders and splitters." in chunks[1].page_content


def test_chunker_recursive_fallback():
    # Use a small chunk_size to force recursive fallback on long narrative text without markdown headers
    small_chunker = HierarchicalChunker(chunk_size=50, chunk_overlap=10)
    long_text = (
        "Vector databases index high dimensional embeddings using HNSW graphs. "
        "They enable approximate nearest neighbor search with sub millisecond latency."
    )
    doc = Document(page_content=long_text, metadata={"document_id": "long-001", "source_name": "vector_intro.txt"})
    chunks = small_chunker.chunk(doc)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= 50
        assert chunk.metadata["chunk_id"] == f"long-001_chunk_{idx}"
        assert chunk.metadata["parent_section"] == "vector_intro.txt"


def test_chunker_pdf_sample_content(chunker: HierarchicalChunker):
    doc = Document(
        page_content="Extracted text from page 4 of the architecture PDF.",
        metadata={
            "document_id": "pdf-id-444",
            "source_type": SourceType.PDF.value,
            "source_name": "architecture.pdf",
            "page_number": 4,
        },
    )
    chunks = chunker.chunk(doc)
    assert chunks[0].metadata["source_location"] == "Page 4"
    assert chunks[0].metadata["source_type"] == "pdf"
    assert chunks[0].metadata["chunk_id"] == "pdf-id-444_chunk_0"


def test_chunker_docx_sample_content(chunker: HierarchicalChunker):
    doc = Document(
        page_content="Paragraph discussing embedding model choices.",
        metadata={
            "document_id": "docx-id-555",
            "source_type": SourceType.DOCX.value,
            "source_name": "design.docx",
            "heading_hierarchy": ["Design Spec", "Module 3: Retrieval"],
        },
    )
    chunks = chunker.chunk(doc)
    assert chunks[0].metadata["source_location"] == "Section: Design Spec > Module 3: Retrieval"
    assert chunks[0].metadata["parent_section"] == "Design Spec > Module 3: Retrieval"


def test_chunker_youtube_sample_content(chunker: HierarchicalChunker):
    doc = Document(
        page_content="We now examine how to build custom LangChain loaders.",
        metadata={
            "document_id": "yt-id-777",
            "source_type": SourceType.YOUTUBE.value,
            "source_name": "LangChain Tutorial Video",
            "title": "LangChain Tutorial Video",
            "start_time": 120.0,
            "end_time": 175.5,
            "source_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=120s",
        },
    )
    chunks = chunker.chunk(doc)
    assert chunks[0].metadata["source_location"] == "120.0s - 175.5s"
    assert chunks[0].metadata["parent_section"] == "LangChain Tutorial Video"


def test_chunker_website_sample_content(chunker: HierarchicalChunker):
    doc = Document(
        page_content="Website documentation on Qdrant collections.",
        metadata={
            "document_id": "web-id-888",
            "source_type": SourceType.WEBSITE.value,
            "source_name": "Qdrant Docs",
            "url": "https://example.com/qdrant/docs",
        },
    )
    chunks = chunker.chunk(doc)
    assert chunks[0].metadata["source_location"] == "https://example.com/qdrant/docs"
    assert chunks[0].metadata["parent_section"] == "Qdrant Docs"


def test_chunk_documents_batch(chunker: HierarchicalChunker):
    docs = [
        Document(page_content="Doc 1 content.", metadata={"document_id": "doc1"}),
        Document(page_content="", metadata={"document_id": "doc2"}),  # Empty skipped
        Document(page_content="Doc 3 content.", metadata={"document_id": "doc3"}),
    ]
    chunks = chunker.chunk_documents(docs)
    assert len(chunks) == 2
    assert chunks[0].metadata["document_id"] == "doc1"
    assert chunks[1].metadata["document_id"] == "doc3"

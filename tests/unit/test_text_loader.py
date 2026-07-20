"""
Unit tests for the TextLoader component (`src/ingestion/loaders/text_loader.py`).

Verifies loading of plain `.txt` and `.md` files with robust encoding fallback (`utf-8`,
`latin-1`) and standardized LangChain `Document` metadata formatting.
"""

import pytest
from pathlib import Path
from langchain_core.documents import Document

from src.ingestion.loaders.text_loader import TextLoader
from src.models.schemas import SourceType


@pytest.fixture
def sample_text_file(tmp_path: Path) -> Path:
    """Fixture generating a temporary UTF-8 text file."""
    txt_path = tmp_path / "sample_notes.txt"
    txt_path.write_text("Plain text notes about vector databases and embedding models.\nLine 2.", encoding="utf-8")
    return txt_path


@pytest.fixture
def sample_markdown_file(tmp_path: Path) -> Path:
    """Fixture generating a temporary Markdown file."""
    md_path = tmp_path / "README.md"
    md_path.write_text("# Project README\n\n- Multi-source RAG\n- Fast ingestion pipeline", encoding="utf-8")
    return md_path


def test_text_loader_initialization_and_type_inference(sample_text_file: Path, sample_markdown_file: Path):
    txt_loader = TextLoader(sample_text_file)
    md_loader = TextLoader(sample_markdown_file)

    assert txt_loader.source_type == SourceType.TXT.value
    assert md_loader.source_type == SourceType.MARKDOWN.value
    assert len(txt_loader.document_id) == 16
    assert txt_loader.document_id != md_loader.document_id


def test_text_loader_load_extraction(sample_text_file: Path):
    loader = TextLoader(sample_text_file)
    docs = loader.load()

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert "Plain text notes about vector databases" in doc.page_content
    assert doc.metadata["source_type"] == SourceType.TXT.value
    assert doc.metadata["source_name"] == "sample_notes.txt"
    assert doc.metadata["document_id"] == loader.document_id


def test_text_loader_encoding_fallback(tmp_path: Path):
    # Write a file using latin-1 non-utf8 characters
    file_path = tmp_path / "encoded.txt"
    with open(file_path, "w", encoding="latin-1") as f:
        f.write("Überprüfung des Latin-1 Encodings in RAG.")

    loader = TextLoader(file_path)
    docs = loader.load()
    assert len(docs) == 1
    assert "Überprüfung des Latin-1 Encodings" in docs[0].page_content

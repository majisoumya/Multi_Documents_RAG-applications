"""
PDF document loader implementation using high-performance PyMuPDF (`fitz`).

Extracts layout-aware text from PDF files while preserving page number granularity
and injecting standardized metadata (`source_type`, `source_name`, `page_number`, `document_id`).
"""

import hashlib
import os
from pathlib import Path
from typing import Iterator, Optional
import fitz  # PyMuPDF
from langchain_core.documents import Document

from src.ingestion.loaders.base import BaseLoader
from src.models.schemas import SourceType


class PDFLoader(BaseLoader):
    """Loads PDF files page-by-page using PyMuPDF (`fitz`) into LangChain Document objects."""

    def __init__(self, file_path: str | Path, document_id: Optional[str] = None):
        """Initialize the PDFLoader.

        Args:
            file_path (str | Path): Absolute or relative path to the PDF file.
            document_id (Optional[str]): Unique identifier for the document. If not provided,
                a deterministic SHA-256 hash of the normalized absolute file path is computed.

        Raises:
            FileNotFoundError: If the specified PDF file path does not exist on disk.
        """
        self.file_path = Path(file_path).resolve()
        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {self.file_path}")

        self.source_name = self.file_path.name
        self.document_id = document_id or self._generate_deterministic_id(self.file_path)

    @staticmethod
    def _generate_deterministic_id(file_path: Path) -> str:
        """Generate a deterministic 16-character hex ID based on the file path."""
        path_bytes = str(file_path).encode("utf-8")
        return hashlib.sha256(path_bytes).hexdigest()[:16]

    def lazy_load(self) -> Iterator[Document]:
        """Extract text from the PDF page-by-page, yielding LangChain Document objects.

        Each yielded `Document` represents exactly one page and contains:
        - `page_content`: Layout-aware text extracted by PyMuPDF (`page.get_text("text")`).
        - `metadata`: Dictionary containing `source_type`, `source_name`, `page_number`, and `document_id`.

        Yields:
            Document: LangChain Document with exact page content and metadata.

        Raises:
            RuntimeError: If PyMuPDF fails to open or parse the PDF structure.
        """
        try:
            doc = fitz.open(self.file_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to open PDF file at {self.file_path}: {exc}") from exc

        try:
            for page_idx, page in enumerate(doc):
                # Extract text preserving natural layout order
                raw_text = page.get_text("text")
                clean_text = raw_text.strip()

                metadata = {
                    "source_type": SourceType.PDF.value,
                    "source_name": self.source_name,
                    "page_number": page_idx + 1,  # 1-indexed page metadata
                    "document_id": self.document_id,
                    "total_pages": len(doc),
                }

                yield Document(
                    page_content=clean_text,
                    metadata=metadata,
                )
        finally:
            doc.close()

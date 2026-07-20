"""
Abstract base loader interface for multi-source document ingestion.

All specialized source loaders (`PDFLoader`, `DOCXLoader`, `WebLoader`, etc.)
must inherit from `BaseLoader` and implement `lazy_load()`, ensuring uniform
`langchain_core.documents.Document` output across the entire ingestion pipeline.
"""

from abc import ABC, abstractmethod
from typing import Iterator, List
from langchain_core.documents import Document


class BaseLoader(ABC):
    """Abstract base class for document and web content loaders."""

    def load(self) -> List[Document]:
        """Load and return all documents eagerly as a list.

        Returns:
            List[Document]: A list of LangChain Document objects with extracted text and metadata.
        """
        return list(self.lazy_load())

    @abstractmethod
    def lazy_load(self) -> Iterator[Document]:
        """Lazy loader generator yielding LangChain Document objects one by one.

        Yields:
            Document: LangChain Document containing `page_content` and `metadata`.
        """
        pass

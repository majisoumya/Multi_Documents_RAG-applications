"""
Abstract base chunker interface for the document chunking system.

Ensures that all chunking implementations adhere to `chunk(doc)` and `chunk_documents(docs)`
while preserving parent metadata and generating standardized chunk identifiers and locations.
"""

from abc import ABC, abstractmethod
from typing import List
from langchain_core.documents import Document


class BaseChunker(ABC):
    """Abstract base class for splitting documents into smaller semantic chunks."""

    @abstractmethod
    def chunk(self, doc: Document) -> List[Document]:
        """Split a single LangChain Document into smaller chunk Documents.

        Args:
            doc (Document): The input LangChain Document.

        Returns:
            List[Document]: List of chunk Documents with rich injected metadata.
        """
        pass

    def chunk_documents(self, docs: List[Document]) -> List[Document]:
        """Split a list of LangChain Document objects in sequence.

        Args:
            docs (List[Document]): List of input parent Documents.

        Returns:
            List[Document]: Flattened list of all generated chunk Documents.
        """
        chunks: List[Document] = []
        for doc in docs:
            if doc and doc.page_content:
                chunks.extend(self.chunk(doc))
        return chunks

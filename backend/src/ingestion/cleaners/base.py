"""
Abstract base cleaner interface for the document cleaning pipeline.

Ensures that all cleaning components (`DocumentCleaner`, custom scrubbers) adhere
to a uniform `clean(doc)` and `clean_documents(docs)` contract while preserving metadata.
"""

from abc import ABC, abstractmethod
from typing import List
from langchain_core.documents import Document


class BaseCleaner(ABC):
    """Abstract base class for document text cleaning and normalization."""

    @abstractmethod
    def clean(self, doc: Document) -> Document:
        """Clean and normalize the text content of a single LangChain Document.

        Args:
            doc (Document): The input LangChain Document to clean.

        Returns:
            Document: A new or mutated Document with cleaned `page_content` and preserved `metadata`.
        """
        pass

    def clean_documents(self, docs: List[Document]) -> List[Document]:
        """Clean a list of LangChain Document objects in sequence.

        Args:
            docs (List[Document]): List of raw Document objects.

        Returns:
            List[Document]: Cleaned Document objects.
        """
        return [self.clean(doc) for doc in docs if doc and doc.page_content]

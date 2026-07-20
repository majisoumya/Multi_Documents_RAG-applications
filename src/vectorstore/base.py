"""
Abstract base vector store interface (`BaseVectorStore`).

Ensures clean decoupling of vector repository implementations (e.g. Qdrant) with uniform
methods for collection lifecycle, document insertion, deletion by parent document_id,
and semantic similarity search.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from langchain_core.documents import Document


class BaseVectorStore(ABC):
    """Abstract base class for vector database storage and retrieval."""

    @abstractmethod
    def create_collection_if_not_exists(self) -> bool:
        """Create the vector database collection if it does not already exist.

        Returns:
            bool: True if created or exists.
        """
        pass

    @abstractmethod
    def insert_documents(
        self, docs: List[Document], embeddings: Optional[List[List[float]]] = None
    ) -> List[str]:
        """Insert or upsert document chunks along with their embeddings and metadata.

        Args:
            docs (List[Document]): List of LangChain Document objects (chunks).
            embeddings (Optional[List[List[float]]]): Pre-computed vectors matching docs 1:1.

        Returns:
            List[str]: List of point/record IDs assigned in the vector store.
        """
        pass

    @abstractmethod
    def delete_by_document_id(self, document_id: str) -> bool:
        """Delete all chunk points belonging to a parent document_id.

        Args:
            document_id (str): Original parent document identifier.

        Returns:
            bool: True if deletion command succeeded.
        """
        pass

    @abstractmethod
    def search_similarity(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Perform semantic similarity search for a query string.

        Args:
            query (str): Input search query text.
            top_k (int): Maximum number of top candidates to retrieve.
            score_threshold (Optional[float]): Minimum similarity score threshold.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.

        Returns:
            List[Tuple[Document, float]]: List of tuples containing retrieved Document and similarity score.
        """
        pass

    @abstractmethod
    def scroll_documents(
        self,
        limit: int = 1000,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Fetch stored chunk documents without dense vector similarity scoring (useful for sparse/keyword retrieval).

        Args:
            limit (int): Maximum number of chunk documents to fetch.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.

        Returns:
            List[Document]: List of LangChain Document objects stored in the collection.
        """
        pass

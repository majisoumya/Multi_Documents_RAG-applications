"""
Abstract base class for document retrieval architectures (`BaseRetriever`).

Defines uniform search contracts across dense semantic, sparse keyword, and hybrid
retrieval implementations.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
from langchain_core.documents import Document


class BaseRetriever(ABC):
    """Abstract interface for document retrieval engines."""

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Retrieve candidate documents relevant to the query along with relevance scores.

        Args:
            query (str): Input search query text.
            top_k (int): Maximum number of top candidates to retrieve.
            score_threshold (Optional[float]): Minimum score threshold for candidate retention.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.
            **kwargs (Any): Additional implementation-specific retrieval parameters.

        Returns:
            List[Tuple[Document, float]]: List of (Document, score) tuples ordered descending by relevance.
        """
        pass


class BaseReranker(ABC):
    """Abstract interface for candidate document re-ranking independent of vector databases."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: Union[List[Document], List[Tuple[Document, float]]],
        top_n: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """Evaluate candidate documents against the user query and output ranked candidates with relevance scores.

        Args:
            query (str): Input user query text.
            candidates (Union[List[Document], List[Tuple[Document, float]]]): Retrieved candidate chunks or (chunk, prior_score) tuples.
            top_n (Optional[int]): Maximum number of top re-ranked candidates to return.
            score_threshold (Optional[float]): Minimum re-ranked score threshold for retention.

        Returns:
            List[Tuple[Document, float]]: List of (Document, rerank_score) tuples ordered descending by score.
        """
        pass

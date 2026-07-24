"""
Abstract base embedding service interface.

Ensures clean encapsulation of vector embedding providers with uniform batch embedding
and query embedding capabilities without exposing underlying SDK details.
"""

from abc import ABC, abstractmethod
from typing import List


class BaseEmbeddingService(ABC):
    """Abstract base class for vector embedding generation."""

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query or text string into a dense vector.

        Args:
            text (str): Input query text.

        Returns:
            List[float]: Dense vector representation of the text.
        """
        pass

    @abstractmethod
    def embed_documents(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """Embed a list of document strings into dense vectors using batch processing.

        Args:
            texts (List[str]): List of input strings.
            batch_size (int): Number of strings processed per batch API request.

        Returns:
            List[List[float]]: List of dense vectors corresponding 1:1 to input texts.
        """
        pass

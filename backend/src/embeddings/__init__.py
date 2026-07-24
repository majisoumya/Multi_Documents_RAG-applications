"""
Vector embedding package encapsulating Google Gemini embedding service and interfaces.
"""

from src.embeddings.base import BaseEmbeddingService
from src.embeddings.embedder import GeminiEmbeddingService, get_embedding_service

__all__ = ["BaseEmbeddingService", "GeminiEmbeddingService", "get_embedding_service"]

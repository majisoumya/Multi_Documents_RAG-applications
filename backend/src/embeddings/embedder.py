"""
Gemini vector embedding service (`GeminiEmbeddingService`).

Encapsulates Google's `models/text-embedding-004` behind `BaseEmbeddingService`,
supporting efficient batch embedding (`embed_documents`), singleton caching (`get_embedding_service`)
to avoid model reloading, detailed operational logging, and robust exception handling.
"""

from functools import lru_cache
import logging
import math
from typing import Any, List, Optional
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config.settings import EmbeddingSettings, get_settings
from src.embeddings.base import BaseEmbeddingService

logger = logging.getLogger(__name__)


class GeminiEmbeddingService(BaseEmbeddingService):
    """Encapsulates Google Gemini vector embedding model with batching, caching, and error handling."""

    def __init__(
        self,
        model_name: str = "models/gemini-embedding-001",
        dimensions: int = 768,
        api_key: Optional[str] = None,
        batch_size: int = 32,
    ):
        """Initialize the Gemini embedding service.

        Args:
            model_name (str): Identifier of the Gemini embedding model (`models/gemini-embedding-001`).
            dimensions (int): Target vector output dimensionality (`768`).
            api_key (Optional[str]): Google Gemini API key (`GOOGLE_API_KEY` / `EMBEDDING_API_KEY`).
            batch_size (int): Default chunk size when batching large lists of documents.

        Raises:
            ValueError: If `batch_size` <= 0 or `dimensions` <= 0.
            RuntimeError: If initialization of the underlying Google client fails.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")

        self.model_name = model_name
        self.dimensions = dimensions
        self.api_key = api_key
        self.batch_size = batch_size

        logger.info(
            f"Initializing GeminiEmbeddingService (model='{self.model_name}', "
            f"dimensions={self.dimensions}, batch_size={self.batch_size})"
        )

        try:
            client_kwargs = {
                "model": self.model_name,
                "output_dimensionality": self.dimensions,
            }
            if self.api_key:
                client_kwargs["google_api_key"] = self.api_key

            self._client = GoogleGenerativeAIEmbeddings(**client_kwargs)
        except Exception as exc:
            logger.error(f"Failed to initialize GoogleGenerativeAIEmbeddings client: {exc}")
            raise RuntimeError(f"Initialization of Gemini embedding model '{self.model_name}' failed: {exc}") from exc

    def _try_fallback_if_404(self, exc: Exception) -> bool:
        """Attempt to re-initialize with active fallback models if 404/NOT_FOUND occurs."""
        err_str = str(exc)
        if "404" in err_str or "NOT_FOUND" in err_str or "not found for API version" in err_str:
            fallbacks = ["models/gemini-embedding-001", "models/gemini-embedding-2", "models/embedding-001"]
            for fb in fallbacks:
                if fb != self.model_name:
                    logger.warning(f"Model '{self.model_name}' returned 404 NOT_FOUND. Automatically falling back to '{fb}'.")
                    try:
                        client_kwargs = {
                            "model": fb,
                            "output_dimensionality": self.dimensions,
                        }
                        if self.api_key:
                            client_kwargs["google_api_key"] = self.api_key
                        self._client = GoogleGenerativeAIEmbeddings(**client_kwargs)
                        self.model_name = fb
                        return True
                    except Exception as fb_exc:
                        logger.debug(f"Fallback to '{fb}' failed: {fb_exc}")
        return False

    def _execute_with_retry(self, func: Any, *args: Any, max_retries: int = 4, initial_delay: float = 1.0, **kwargs: Any) -> Any:
        """Executes an embedding API call with exponential backoff retries for transient HTTP errors (503, 500, 429)."""
        import time
        delay = initial_delay
        last_exc = None

        for attempt in range(1, max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                last_exc = exc
                exc_str = str(exc)

                if "404" in exc_str or "NOT_FOUND" in exc_str:
                    if self._try_fallback_if_404(exc):
                        try:
                            return func(*args, **kwargs)
                        except Exception as fb_exc:
                            last_exc = fb_exc

                if attempt < max_retries and any(err in exc_str.upper() for err in ["503", "500", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "TEMPORARY"]):
                    logger.warning(
                        f"Gemini Embedding Service encountered transient error (attempt {attempt}/{max_retries}): {exc}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    delay *= 2.0
                else:
                    raise last_exc

        raise last_exc  # type: ignore[misc]

    def embed_query(self, text: str) -> List[float]:
        """Embed a single query or text string into a dense vector.

        Args:
            text (str): Input query text.

        Returns:
            List[float]: Dense embedding vector.

        Raises:
            ValueError: If `text` is empty or whitespace-only.
            RuntimeError: If API embedding generation fails.
        """
        if not text or not isinstance(text, str) or not text.strip():
            logger.error("Attempted to embed empty or invalid query string.")
            raise ValueError("Query string cannot be empty or whitespace.")

        clean_text = text.strip()
        if not hasattr(self, "_query_vector_cache"):
            self._query_vector_cache = {}

        if clean_text in self._query_vector_cache:
            logger.debug("⚡ Returning query embedding from in-memory cache (0ms).")
            return self._query_vector_cache[clean_text]

        logger.debug(f"Generating embedding for query (length={len(clean_text)} chars)")
        try:
            vector = self._execute_with_retry(self._client.embed_query, clean_text)
            self._query_vector_cache[clean_text] = vector
            if len(self._query_vector_cache) > 1000:
                self._query_vector_cache.clear()
            return vector
        except Exception as exc:
            logger.error(f"Gemini API embed_query error: {exc}")
            raise RuntimeError(f"Failed to embed query via Gemini model '{self.model_name}': {exc}") from exc

    def embed_documents(self, texts: List[str], batch_size: Optional[int] = None) -> List[List[float]]:
        """Embed a list of document strings using batch processing to avoid timeouts.

        Args:
            texts (List[str]): List of input document text strings.
            batch_size (Optional[int]): Optional batch size override. If None, uses `self.batch_size`.

        Returns:
            List[List[float]]: List of dense vectors corresponding 1:1 to input texts.

        Raises:
            ValueError: If `texts` is empty or not a list.
            RuntimeError: If batch embedding API calls fail.
        """
        if not texts or not isinstance(texts, list):
            logger.error("Attempted to embed empty or non-list documents input.")
            raise ValueError("Documents input must be a non-empty list of strings.")

        effective_batch_size = batch_size or self.batch_size
        if effective_batch_size <= 0:
            raise ValueError(f"effective_batch_size must be positive, got {effective_batch_size}")

        clean_texts = [str(t).strip() for t in texts if t and str(t).strip()]
        if not clean_texts:
            logger.warning("All input document strings were empty after stripping. Returning empty list.")
            return []

        total_batches = math.ceil(len(clean_texts) / effective_batch_size)
        logger.info(f"Starting batch embedding of {len(clean_texts)} documents across {total_batches} batch(es).")

        all_vectors: List[List[float]] = []
        try:
            for batch_idx in range(total_batches):
                start_idx = batch_idx * effective_batch_size
                end_idx = start_idx + effective_batch_size
                batch = clean_texts[start_idx:end_idx]

                logger.debug(f"Embedding batch {batch_idx + 1}/{total_batches} ({len(batch)} items)")
                batch_vectors = self._execute_with_retry(self._client.embed_documents, batch)
                all_vectors.extend(batch_vectors)

            logger.info(f"Successfully generated {len(all_vectors)} vectors across {total_batches} batch(es).")
            return all_vectors
        except Exception as exc:
            logger.error(f"Gemini API embed_documents error during batch processing: {exc}")
            raise RuntimeError(f"Failed to batch embed documents via Gemini model '{self.model_name}': {exc}") from exc


@lru_cache()
def get_embedding_service(
    model_name: Optional[str] = None,
    dimensions: Optional[int] = None,
    api_key: Optional[str] = None,
) -> GeminiEmbeddingService:
    """Cached factory returning a singleton GeminiEmbeddingService instance.

    Ensures the embedding model is loaded once per application lifecycle without
    reloading on every request.

    Args:
        model_name (Optional[str]): Override model name.
        dimensions (Optional[int]): Override dimensions.
        api_key (Optional[str]): Override API key.

    Returns:
        GeminiEmbeddingService: Singleton embedding service.
    """
    settings: EmbeddingSettings = get_settings().embedding
    resolved_model = model_name or settings.model_name
    resolved_dims = dimensions or settings.dimensions
    resolved_key = api_key or (settings.api_key.get_secret_value() if settings.api_key else None)
    resolved_batch = settings.batch_size

    return GeminiEmbeddingService(
        model_name=resolved_model,
        dimensions=resolved_dims,
        api_key=resolved_key,
        batch_size=resolved_batch,
    )

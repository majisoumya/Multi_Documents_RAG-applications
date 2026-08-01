"""
High-Performance In-Memory Semantic Cache (Redis + Python Memory Fallback).

Stores query embeddings and their generated ChatResponse payloads.
If an incoming user prompt is semantically similar (> 0.92 cosine similarity)
to a previously answered question, returns the response instantly (< 5ms).
Supports Redis in-memory backend for multi-worker scaling & persistence.
"""

import hashlib
import json
import math
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple
from src.models.schemas import ChatResponse
from src.config.settings import get_settings

logger = logging.getLogger(__name__)

# Dedicated background thread pool for asynchronous cache writes
_CACHE_WARMING_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="cache_warmer")


def normalize_query(text: str) -> str:
    """Normalize query text for exact match hash lookups."""
    if not text:
        return ""
    return text.strip().lower().rstrip("?.! ")


class SemanticCache:
    """High-performance Redis-backed semantic vector cache with query normalization and async warming."""

    def __init__(self, max_entries: int = 500, similarity_threshold: float = 0.92):
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        # Local fallback cache entries: List[Tuple[query_text, query_vector, ChatResponse]]
        self._entries: List[Tuple[str, List[float], ChatResponse]] = []
        # Exact query string hash index for O(1) instantaneous lookup: {normalized_hash: (query_vector, ChatResponse)}
        self._exact_hash_index: Dict[str, Tuple[List[float], ChatResponse]] = {}
        # In-memory embedding reuse cache: {normalized_hash: query_vector}
        self._embedding_reuse_cache: Dict[str, List[float]] = {}
        
        # Telemetry metrics
        self.hit_count = 0
        self.miss_count = 0

        # Redis connection initialization
        self.redis_client = None
        self.use_redis = False
        self._init_redis()

    def _init_redis(self) -> None:
        """Initialize Redis connection if enabled and available."""
        try:
            settings = get_settings()
            if settings.redis.enabled:
                import redis
                kwargs = {
                    "host": settings.redis.host,
                    "port": settings.redis.port,
                    "db": settings.redis.db,
                    "socket_timeout": 2.0,
                    "decode_responses": True,
                }
                if settings.redis.password:
                    kwargs["password"] = settings.redis.password.get_secret_value()

                client = redis.Redis(**kwargs)
                client.ping()
                self.redis_client = client
                self.use_redis = True
                logger.info(f"⚡ [SemanticCache] Connected to Redis in-memory cache at {settings.redis.host}:{settings.redis.port}")
        except Exception as exc:
            self.use_redis = False
            self.redis_client = None
            logger.info(f"[SemanticCache] Redis not available ({exc}). Using local in-memory fallback cache.")

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        if not vec1 or not vec2 or len(vec1) != len(vec2):
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))
        if norm1 == 0.0 or norm2 == 0.0:
            return 0.0
        return dot / (norm1 * norm2)

    def get_cached_embedding(self, query_text: str) -> Optional[List[float]]:
        """Reuse cached query vector for an identical query to prevent duplicate embedding API generation."""
        norm_q = normalize_query(query_text)
        q_hash = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()
        return self._embedding_reuse_cache.get(q_hash)

    def get_by_text(self, query_text: str) -> Optional[ChatResponse]:
        """O(1) exact hash match lookup before vector calculation."""
        norm_q = normalize_query(query_text)
        q_hash = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()

        if q_hash in self._exact_hash_index:
            self.hit_count += 1
            logger.info(f"⚡ [SemanticCache] O(1) EXACT MATCH HIT! (Hit Ratio={self.get_hit_ratio():.1f}%)")
            return self._exact_hash_index[q_hash][1]

        return None

    def get(self, query_vector: List[float], query_text: Optional[str] = None) -> Optional[ChatResponse]:
        """Lookup query vector in cache. Return ChatResponse if similarity > threshold."""
        if query_text:
            exact = self.get_by_text(query_text)
            if exact:
                return exact

        if not query_vector:
            self.miss_count += 1
            return None

        # 1. Redis lookup
        if self.use_redis and self.redis_client:
            try:
                keys = self.redis_client.keys("rag_cache:*")
                best_score = 0.0
                best_response: Optional[ChatResponse] = None

                for key in keys:
                    raw_data = self.redis_client.get(key)
                    if not raw_data:
                        continue
                    item = json.loads(raw_data)
                    cached_vec = item.get("vector", [])
                    score = self._cosine_similarity(query_vector, cached_vec)
                    if score > best_score:
                        best_score = score
                        best_response = ChatResponse.model_validate(item.get("response"))

                if best_score >= self.similarity_threshold and best_response:
                    self.hit_count += 1
                    logger.info(f"⚡ [SemanticCache] REDIS HIT! Cosine similarity={best_score:.4f}")
                    return best_response
            except Exception as r_err:
                logger.warning(f"[SemanticCache] Redis read error: {r_err}")

        # 2. Local memory fallback
        if not self._entries:
            self.miss_count += 1
            return None

        best_score = 0.0
        best_response: Optional[ChatResponse] = None

        for q_text, cached_vec, response in reversed(self._entries):
            score = self._cosine_similarity(query_vector, cached_vec)
            if score > best_score:
                best_score = score
                best_response = response

        if best_score >= self.similarity_threshold and best_response:
            self.hit_count += 1
            logger.info(f"⚡ [SemanticCache] LOCAL MEMORY HIT! Cosine similarity={best_score:.4f}")
            return best_response

        self.miss_count += 1
        return None

    def put(self, query_text: str, query_vector: List[float], response: ChatResponse) -> None:
        """Synchronously update cache entries."""
        if not query_vector or not response:
            return

        norm_q = normalize_query(query_text)
        q_hash = hashlib.sha256(norm_q.encode("utf-8")).hexdigest()

        # Cache embedding for reuse
        self._embedding_reuse_cache[q_hash] = query_vector
        self._exact_hash_index[q_hash] = (query_vector, response)

        # Write to Redis if active
        if self.use_redis and self.redis_client:
            try:
                redis_key = f"rag_cache:{q_hash[:16]}"
                payload = {
                    "query": query_text,
                    "vector": query_vector,
                    "response": response.model_dump(mode="json"),
                }
                settings = get_settings()
                ttl = settings.redis.ttl_seconds
                self.redis_client.setex(redis_key, ttl, json.dumps(payload))
            except Exception as r_err:
                logger.warning(f"[SemanticCache] Redis write error: {r_err}")

        # Local memory fallback
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)

        self._entries.append((query_text, query_vector, response))

    def put_async(self, query_text: str, query_vector: List[float], response: ChatResponse) -> None:
        """Asynchronously warm the cache in a background thread without blocking main turn execution."""
        _CACHE_WARMING_EXECUTOR.submit(self.put, query_text, query_vector, response)

    def get_hit_ratio(self) -> float:
        """Calculate active cache hit percentage."""
        total = self.hit_count + self.miss_count
        if total == 0:
            return 0.0
        return (self.hit_count / total) * 100.0

    def clear(self) -> None:
        """Invalidate cache upon document upload or store update."""
        count_local = len(self._entries)
        self._entries.clear()
        self._exact_hash_index.clear()
        self._embedding_reuse_cache.clear()
        self.hit_count = 0
        self.miss_count = 0

        if self.use_redis and self.redis_client:
            try:
                keys = self.redis_client.keys("rag_cache:*")
                if keys:
                    self.redis_client.delete(*keys)
            except Exception as r_err:
                logger.warning(f"[SemanticCache] Error clearing Redis keys: {r_err}")

        logger.info(f"⚡ [SemanticCache] Cache invalidated ({count_local} local entries cleared).")


# Global singleton instance
_semantic_cache_instance: Optional[SemanticCache] = None


def get_semantic_cache() -> SemanticCache:
    global _semantic_cache_instance
    if _semantic_cache_instance is None:
        _semantic_cache_instance = SemanticCache()
    return _semantic_cache_instance



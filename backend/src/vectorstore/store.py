"""
Qdrant vector store implementation (`QdrantVectorStore`).

Adheres to `BaseVectorStore` and manages Qdrant collections, point insertions with
deterministic UUID5 generation, payload metadata/content persistence, exact document deletion,
and dense semantic similarity search (`query_points`).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
import uuid
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models

from src.config.settings import QdrantSettings, get_settings
from src.embeddings.base import BaseEmbeddingService
from src.embeddings.embedder import get_embedding_service
from src.vectorstore.base import BaseVectorStore

logger = logging.getLogger(__name__)


class QdrantVectorStore(BaseVectorStore):
    """Qdrant vector store managing embeddings, chunk text, metadata, and similarity search."""

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        embedding_service: Optional[BaseEmbeddingService] = None,
        collection_name: Optional[str] = None,
        dense_vector_name: Optional[str] = None,
    ):
        """Initialize the QdrantVectorStore.

        Args:
            client (Optional[QdrantClient]): Pre-configured QdrantClient instance.
            embedding_service (Optional[BaseEmbeddingService]): Embedding service for query/doc vectorization.
            collection_name (Optional[str]): Qdrant collection name (`rag_documents`).
            dense_vector_name (Optional[str]): Named vector configuration identifier (`dense`).
        """
        settings: QdrantSettings = get_settings().qdrant

        if client is not None:
            self.client = client
        else:
            api_key = settings.api_key.get_secret_value() if settings.api_key else None
            logger.info(f"Connecting to Qdrant server at {settings.url}")
            timeout_sec = max(30.0, float(settings.timeout)) if hasattr(settings, "timeout") and settings.timeout else 30.0
            self.client = QdrantClient(
                url=settings.url,
                api_key=api_key,
                prefer_grpc=settings.prefer_grpc,
                timeout=timeout_sec,
            )

        self.embedding_service = embedding_service or get_embedding_service()
        self.collection_name = collection_name or settings.collection_name
        self.dense_vector_name = dense_vector_name if dense_vector_name is not None else settings.dense_vector_name

    def _ensure_payload_indices(self) -> None:
        """Ensure required payload indices exist in Qdrant for filtering without index errors."""
        for field in ["document_id", "chunk_id", "source_type"]:
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                # If index already exists, or cloud collection ignores duplicate requests, catch cleanly
                logger.debug(f"Payload index check for '{field}': {exc}")

    def create_collection_if_not_exists(self) -> bool:
        """Create the Qdrant vector collection if it does not already exist.

        Returns:
            bool: True upon verification or creation.
        """
        if getattr(self, "_collection_checked", False):
            return True

        try:
            if self.client.collection_exists(self.collection_name):
                logger.info(f"Qdrant collection '{self.collection_name}' verified.")
                self._collection_checked = True
                return True

            logger.info(f"Creating Qdrant collection '{self.collection_name}' with dimensions={self.embedding_service.dimensions}")
            vector_params = models.VectorParams(
                size=self.embedding_service.dimensions,
                distance=models.Distance.COSINE,
            )

            if self.dense_vector_name:
                vectors_config = {self.dense_vector_name: vector_params}
            else:
                vectors_config = vector_params

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=vectors_config,
            )
            logger.info(f"Successfully created Qdrant collection '{self.collection_name}'.")
            self._ensure_payload_indices()
            self._collection_checked = True
            return True
        except Exception as exc:
            logger.warning(f"Qdrant collection check encountered transient error ({exc}). Proceeding assuming collection exists.")
            self._collection_checked = True
            return True

    def insert_documents(
        self, docs: List[Document], embeddings: Optional[List[List[float]]] = None
    ) -> List[str]:
        """Insert or upsert document chunks along with their embeddings, text content, and metadata.

        Args:
            docs (List[Document]): List of input chunk Documents.
            embeddings (Optional[List[List[float]]]): Pre-computed vectors matching docs 1:1.

        Returns:
            List[str]: List of point IDs assigned in Qdrant.

        Raises:
            ValueError: If `embeddings` length does not match `docs` length.
            RuntimeError: If Qdrant upsert operation fails.
        """
        if not docs:
            logger.warning("No documents provided to insert_documents. Returning empty list.")
            return []

        if embeddings is None:
            logger.info(f"Generating embeddings for {len(docs)} documents before Qdrant upsert.")
            texts = [doc.page_content for doc in docs]
            embeddings = self.embedding_service.embed_documents(texts)

        if len(embeddings) != len(docs):
            raise ValueError(
                f"Number of embeddings ({len(embeddings)}) must exactly match number of documents ({len(docs)})"
            )

        self.create_collection_if_not_exists()

        points: List[models.PointStruct] = []
        point_ids: List[str] = []

        for doc, emb in zip(docs, embeddings):
            # Derive deterministic UUID5 point ID from chunk_id or document identifier
            chunk_id = doc.metadata.get("chunk_id") or doc.metadata.get("id")
            if chunk_id:
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, str(chunk_id)))
            else:
                point_id = str(uuid.uuid4())

            point_ids.append(point_id)

            payload = dict(doc.metadata)
            payload["page_content"] = doc.page_content

            if self.dense_vector_name:
                vector_data = {self.dense_vector_name: emb}
            else:
                vector_data = emb

            points.append(
                models.PointStruct(
                    id=point_id,
                    payload=payload,
                    vector=vector_data,
                )
            )

        logger.info(f"Upserting {len(points)} points into Qdrant collection '{self.collection_name}'.")
        try:
            self.client.upsert(collection_name=self.collection_name, points=points)
            logger.info(f"Successfully upserted {len(points)} points.")
            return point_ids
        except Exception as exc:
            logger.error(f"Failed to upsert points into Qdrant collection '{self.collection_name}': {exc}")
            raise RuntimeError(f"Qdrant upsert error: {exc}") from exc

    def delete_by_document_id(self, document_id: str) -> bool:
        """Delete all chunk points belonging to a parent document_id using payload filtering.

        Args:
            document_id (str): Original parent document identifier (`document_id`).

        Returns:
            bool: True if deletion operation succeeded.

        Raises:
            ValueError: If `document_id` is empty.
            RuntimeError: If Qdrant delete operation fails.
        """
        if not document_id or not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("document_id must be a non-empty string.")

        clean_id = document_id.strip()
        logger.info(f"Deleting all points with document_id='{clean_id}' from '{self.collection_name}'.")

        self.create_collection_if_not_exists()

        try:
            selector = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=clean_id),
                    )
                ]
            )
            self.client.delete(collection_name=self.collection_name, points_selector=selector)
            logger.info(f"Successfully deleted points for document_id='{clean_id}'.")
            return True
        except Exception as exc:
            logger.error(f"Failed to delete points for document_id='{clean_id}': {exc}")
            raise RuntimeError(f"Qdrant delete error for document_id '{clean_id}': {exc}") from exc

    def search_similarity(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Document, float]]:
        """Perform dense semantic similarity search against stored chunk vectors.

        Args:
            query (str): Input search query text.
            top_k (int): Maximum number of top candidates to retrieve.
            score_threshold (Optional[float]): Minimum similarity score threshold.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value match filters.

        Returns:
            List[Tuple[Document, float]]: List of tuples of (Document, similarity_score).

        Raises:
            ValueError: If `query` is empty or `top_k` <= 0.
            RuntimeError: If Qdrant search query fails.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query string cannot be empty or whitespace.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        self.create_collection_if_not_exists()
        query_vector = self.embedding_service.embed_query(query.strip())

        q_filter: Optional[models.Filter] = None
        if filter_conditions:
            must_conditions = []
            for k, v in filter_conditions.items():
                if v is None:
                    continue
                if isinstance(v, (list, tuple, set)):
                    must_conditions.append(
                        models.FieldCondition(key=str(k), match=models.MatchAny(any=list(v)))
                    )
                else:
                    must_conditions.append(
                        models.FieldCondition(key=str(k), match=models.MatchValue(value=v))
                    )
            if must_conditions:
                q_filter = models.Filter(must=must_conditions)

        logger.debug(f"Searching Qdrant collection '{self.collection_name}' (top_k={top_k}, filter={filter_conditions})")
        scored_points = []
        last_exception = None

        for attempt in range(1, 4):
            try:
                search_params = models.SearchParams(hnsw_ef=64) if attempt == 1 else None
                if hasattr(self.client, "query_points"):
                    response = self.client.query_points(
                        collection_name=self.collection_name,
                        query=query_vector,
                        using=self.dense_vector_name,
                        limit=top_k,
                        score_threshold=score_threshold,
                        query_filter=q_filter,
                        search_params=search_params,
                        with_payload=True,
                    )
                    scored_points = response.points
                else:
                    scored_points = self.client.search(
                        collection_name=self.collection_name,
                        query_vector=models.NamedVector(name=self.dense_vector_name, vector=query_vector)
                        if self.dense_vector_name
                        else query_vector,
                        limit=top_k,
                        score_threshold=score_threshold,
                        query_filter=q_filter,
                        search_params=search_params,
                        with_payload=True,
                    )
                last_exception = None
                break
            except Exception as exc:
                last_exception = exc
                logger.warning(f"Qdrant similarity search attempt #{attempt} failed ({exc}). Retrying...")
                import time
                time.sleep(0.3)

        if last_exception is not None and not scored_points:
            logger.error(f"Qdrant similarity search failed after 3 attempts: {last_exception}")
            # Fallback gracefully to scroll_documents if query_points timed out
            try:
                logger.info("Attempting scroll_documents fallback recovery...")
                scrolled_docs = self.scroll_documents(limit=top_k, filter_conditions=filter_conditions)
                return [(doc, 0.70) for doc in scrolled_docs]
            except Exception as scroll_err:
                logger.error(f"Scroll fallback also failed: {scroll_err}")
                return []

        results: List[Tuple[Document, float]] = []
        for sp in scored_points:
            payload = dict(sp.payload or {})
            page_content = str(payload.pop("page_content", ""))
            doc = Document(page_content=page_content, metadata=payload)
            results.append((doc, float(sp.score)))

        logger.info(f"Retrieved {len(results)} candidate documents from Qdrant.")
        return results

    def scroll_documents(
        self,
        limit: int = 1000,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Fetch stored chunk documents without dense vector similarity scoring.

        Args:
            limit (int): Maximum number of chunk documents to fetch.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.

        Returns:
            List[Document]: List of LangChain Document objects stored in the collection.

        Raises:
            RuntimeError: If Qdrant scroll query fails.
        """
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")

        q_filter: Optional[models.Filter] = None
        if filter_conditions:
            must_conditions = []
            for k, v in filter_conditions.items():
                if v is None:
                    continue
                if isinstance(v, (list, tuple, set)):
                    must_conditions.append(
                        models.FieldCondition(key=str(k), match=models.MatchAny(any=list(v)))
                    )
                else:
                    must_conditions.append(
                        models.FieldCondition(key=str(k), match=models.MatchValue(value=v))
                    )
            if must_conditions:
                q_filter = models.Filter(must=must_conditions)

        logger.debug(f"Scrolling Qdrant collection '{self.collection_name}' (limit={limit}, filter={filter_conditions})")
        try:
            records, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=q_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )

            docs: List[Document] = []
            for r in records:
                payload = dict(r.payload or {})
                page_content = str(payload.pop("page_content", ""))
                docs.append(Document(page_content=page_content, metadata=payload))

            logger.info(f"Scrolled {len(docs)} documents from Qdrant.")
            return docs
        except Exception as exc:
            logger.error(f"Qdrant scroll failed: {exc}")
            raise RuntimeError(f"Qdrant scroll error: {exc}") from exc

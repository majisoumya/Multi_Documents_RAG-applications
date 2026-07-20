"""
Complete end-to-end ingestion orchestrator pipeline (`IngestionOrchestrator`).

Connects and synchronizes all subsystem layers in sequence:
Source Detector -> Loader -> Cleaner -> Chunker -> Embedding Service -> Qdrant.

Features:
- Duplicate ingestion prevention (`skipped_duplicate` status if already indexed)
- Deterministic and traceable `document_id` threading across all stages
- Seamless re-ingestion support (`re_ingest=True` cleans out old points before re-indexing)
- Detailed step-by-step operational logging and execution tracing
- Strongly-typed summary return statistics (`IngestionResult`)
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from qdrant_client import models

from src.ingestion.chunkers.base import BaseChunker
from src.ingestion.chunkers.chunker import HierarchicalChunker
from src.ingestion.cleaners.base import BaseCleaner
from src.ingestion.cleaners.text_cleaner import DocumentCleaner
from src.ingestion.pipeline import IngestionPipeline
from src.models.schemas import IngestionResult, SourceType
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.store import QdrantVectorStore

logger = logging.getLogger(__name__)


class IngestionOrchestrator:
    """End-to-end multi-source document ingestion orchestrator connecting all RAG subsystems."""

    def __init__(
        self,
        ingestion_pipeline: Optional[IngestionPipeline] = None,
        cleaner: Optional[BaseCleaner] = None,
        chunker: Optional[BaseChunker] = None,
        vector_store: Optional[BaseVectorStore] = None,
    ):
        """Initialize the complete ingestion orchestrator.

        Args:
            ingestion_pipeline (Optional[IngestionPipeline]): Loader registry and source detector.
            cleaner (Optional[BaseCleaner]): Document text normalization and cleaning pipeline.
            chunker (Optional[BaseChunker]): Hierarchical and recursive document splitting engine.
            vector_store (Optional[BaseVectorStore]): Qdrant vector database storage layer.
        """
        self.ingestion_pipeline = ingestion_pipeline or IngestionPipeline()
        self.cleaner = cleaner or DocumentCleaner()
        self.chunker = chunker or HierarchicalChunker()
        self.vector_store = vector_store or QdrantVectorStore()

    def check_document_exists(self, document_id: str) -> Tuple[bool, int]:
        """Check whether a document_id already has stored chunks inside Qdrant.

        Args:
            document_id (str): Unique parent document ID.

        Returns:
            Tuple[bool, int]: (True if points exist, count of existing chunk points).
        """
        if not hasattr(self.vector_store, "client") or not hasattr(self.vector_store, "collection_name"):
            return (False, 0)

        try:
            if hasattr(self.vector_store, "create_collection_if_not_exists"):
                self.vector_store.create_collection_if_not_exists()

            client = getattr(self.vector_store, "client")
            collection_name = getattr(self.vector_store, "collection_name")

            if not client.collection_exists(collection_name):
                return (False, 0)

            count_res = client.count(
                collection_name=collection_name,
                count_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="document_id",
                            match=models.MatchValue(value=document_id),
                        )
                    ]
                ),
                exact=True,
            )
            return (count_res.count > 0, int(count_res.count))
        except Exception as exc:
            logger.warning(f"Failed to check existing point count for document_id '{document_id}': {exc}")
            return (False, 0)

    def ingest(
        self,
        input_uri: str | Path,
        document_id: Optional[str] = None,
        re_ingest: bool = False,
        loader_kwargs: Optional[Dict[str, Any]] = None,
    ) -> IngestionResult:
        """Run the complete end-to-end ingestion pipeline from URI to Qdrant storage.

        Args:
            input_uri (str | Path): Local file path or network URL (`http`/`https`).
            document_id (Optional[str]): Optional custom document ID. If None, loader derives one.
            re_ingest (bool): If True, deletes existing points for this document_id before re-indexing.
            loader_kwargs (Optional[Dict[str, Any]]): Additional keyword arguments passed to loaders.

        Returns:
            IngestionResult: Summary statistics (`document_id`, `source_type`, `chunks_created`, `status`).

        Raises:
            ValueError: If source classification fails or input URI is invalid.
            RuntimeError: If any pipeline stage encounters a fatal processing error.
        """
        clean_uri = str(input_uri)
        logger.info(f"Starting end-to-end ingestion workflow for URI: '{clean_uri}'")

        # 0. Source Detection
        detection = self.ingestion_pipeline.detect_source(clean_uri)
        source_type_str = detection.source_type.value
        logger.info(f"[Stage 0/5] Source detected as: '{source_type_str}' (is_url={detection.is_url})")

        # 1. Determine Document ID & Check Duplicate Status
        loader_cls = self.ingestion_pipeline._registry.get(detection.source_type)
        if not loader_cls:
            raise ValueError(f"No registered loader found for source type: {source_type_str}")

        kwargs = loader_kwargs or {}
        loader = loader_cls(clean_uri, document_id=document_id, **kwargs)
        resolved_doc_id = getattr(loader, "document_id", None) or document_id or "unknown-doc-id"

        exists, existing_count = self.check_document_exists(resolved_doc_id)
        if exists and not re_ingest:
            logger.info(
                f"Document '{resolved_doc_id}' ({clean_uri}) already exists in Qdrant with {existing_count} chunks. "
                f"Skipping duplicate ingestion (pass re_ingest=True to force reload)."
            )
            return IngestionResult(
                document_id=resolved_doc_id,
                source_type=source_type_str,
                chunks_created=existing_count,
                status="skipped_duplicate",
                message=f"Document already exists with {existing_count} chunks. Skipped duplicate ingestion.",
            )

        if exists and re_ingest:
            logger.info(
                f"Re-ingestion requested for document '{resolved_doc_id}'. Deleting {existing_count} old chunks from Qdrant."
            )
            self.vector_store.delete_by_document_id(resolved_doc_id)

        # 2. Stage 1: Load Content
        logger.info(f"[Stage 1/5] Loading document content using {source_type_str} loader...")
        raw_docs = loader.load()
        if not raw_docs:
            logger.error(f"Loader returned 0 documents for URI: '{clean_uri}'")
            return IngestionResult(
                document_id=resolved_doc_id,
                source_type=source_type_str,
                chunks_created=0,
                status="error",
                message="Loader yielded 0 documents.",
            )

        # Normalize parent metadata
        parent_docs = [
            self.ingestion_pipeline._normalize_metadata(doc, detection, resolved_doc_id)
            for doc in raw_docs
        ]
        logger.info(f"Loaded {len(parent_docs)} parent document(s).")

        # 3. Stage 2: Clean Text
        logger.info(f"[Stage 2/5] Cleaning and normalizing {len(parent_docs)} document(s)...")
        cleaned_docs = self.cleaner.clean_documents(parent_docs)
        if not cleaned_docs:
            logger.error(f"All document content was empty after cleaning for URI: '{clean_uri}'")
            return IngestionResult(
                document_id=resolved_doc_id,
                source_type=source_type_str,
                chunks_created=0,
                status="error",
                message="All document content was empty after cleaning.",
            )
        logger.info(f"Cleaned {len(cleaned_docs)} non-empty document(s).")

        # 4. Stage 3: Hierarchical Chunking
        logger.info(f"[Stage 3/5] Chunking {len(cleaned_docs)} document(s) hierarchically...")
        chunked_docs = self.chunker.chunk_documents(cleaned_docs)
        if not chunked_docs:
            logger.error(f"Chunker yielded 0 chunks for URI: '{clean_uri}'")
            return IngestionResult(
                document_id=resolved_doc_id,
                source_type=source_type_str,
                chunks_created=0,
                status="error",
                message="Chunker produced 0 chunks.",
            )
        logger.info(f"Generated {len(chunked_docs)} semantic chunk(s).")

        # 5. Stage 4 & 5: Vector Embedding & Qdrant Upsert
        logger.info(f"[Stage 4/5 & 5/5] Generating embeddings and storing {len(chunked_docs)} chunks inside Qdrant...")
        point_ids = self.vector_store.insert_documents(chunked_docs)

        final_status = "re_ingested" if exists and re_ingest else "success"
        logger.info(
            f"Successfully finished ingestion for document '{resolved_doc_id}' ({clean_uri}). "
            f"Stored {len(point_ids)} chunks in Qdrant with status='{final_status}'."
        )

        return IngestionResult(
            document_id=resolved_doc_id,
            source_type=source_type_str,
            chunks_created=len(point_ids),
            status=final_status,
            message=f"Successfully ingested {len(point_ids)} chunks into Qdrant.",
        )

    # Alias run to ingest for backward compatibility and interface consistency
    run = ingest

"""
Hybrid Retrieval engine implementation (`DenseRetriever`, `KeywordRetriever`, `HybridRetriever`).

Strictly maintains dense semantic retrieval and sparse keyword-based retrieval as
separate, modular classes adhering to `BaseRetriever`. `HybridRetriever` merges candidates,
removes duplicate chunks (`chunk_id`), and ranks final candidates using Reciprocal Rank Fusion (RRF).
"""

import math
import re
import logging
from typing import Any, Dict, List, Optional, Set, Tuple
from langchain_core.documents import Document

from src.retrieval.base import BaseRetriever
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.store import QdrantVectorStore

logger = logging.getLogger(__name__)


class DenseRetriever(BaseRetriever):
    """Dense semantic retriever executing vector similarity search against Qdrant."""

    def __init__(self, vector_store: Optional[BaseVectorStore] = None):
        """Initialize the DenseRetriever.

        Args:
            vector_store (Optional[BaseVectorStore]): Underlying vector store (`QdrantVectorStore`).
        """
        self.vector_store = vector_store or QdrantVectorStore()

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Search for semantically similar chunks using dense vector embeddings.

        Args:
            query (str): Input search query.
            top_k (int): Maximum number of top candidates to retrieve.
            score_threshold (Optional[float]): Minimum cosine/dot similarity threshold.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.

        Returns:
            List[Tuple[Document, float]]: List of (Document, dense_score) tuples ordered descending by score.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty or whitespace.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        logger.debug(f"Executing DenseRetriever search for '{query}' (top_k={top_k})")
        return self.vector_store.search_similarity(
            query=query.strip(),
            top_k=top_k,
            score_threshold=score_threshold,
            filter_conditions=filter_conditions,
        )


class KeywordRetriever(BaseRetriever):
    """Sparse keyword retriever calculating Okapi BM25 scores across document chunks."""

    def __init__(
        self,
        documents: Optional[List[Document]] = None,
        vector_store: Optional[BaseVectorStore] = None,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        """Initialize the KeywordRetriever.

        Args:
            documents (Optional[List[Document]]): Explicit in-memory corpus of chunk documents.
            vector_store (Optional[BaseVectorStore]): Vector store to scroll chunks from if explicit corpus is missing.
            k1 (float): Okapi BM25 term frequency saturation parameter.
            b (float): Okapi BM25 document length normalization parameter.
        """
        self.vector_store = vector_store
        self.k1 = k1
        self.b = b

        self.documents: List[Document] = []
        self.doc_terms: List[List[str]] = []
        self.doc_term_freqs: List[Dict[str, int]] = []
        self.doc_frequencies: Dict[str, int] = {}
        self.avg_doc_len: float = 1.0

        if documents is not None:
            self.index_documents(documents)

    def index_documents(self, documents: List[Document]) -> None:
        """Pre-compute term frequencies and document frequencies for fast BM25 scoring.

        Args:
            documents (List[Document]): Chunk documents to index.
        """
        self.documents = list(documents)
        self.doc_terms = []
        self.doc_term_freqs = []
        self.doc_frequencies = {}

        if not self.documents:
            self.avg_doc_len = 1.0
            return

        total_len = 0
        for doc in self.documents:
            terms = self._tokenize(doc.page_content)
            self.doc_terms.append(terms)
            total_len += len(terms)

            tf: Dict[str, int] = {}
            for term in terms:
                tf[term] = tf.get(term, 0) + 1
            self.doc_term_freqs.append(tf)

            for unique_term in set(terms):
                self.doc_frequencies[unique_term] = self.doc_frequencies.get(unique_term, 0) + 1

        self.avg_doc_len = total_len / len(self.documents) if self.documents else 1.0
        logger.debug(f"KeywordRetriever indexed {len(self.documents)} documents (avg_len={self.avg_doc_len:.2f})")

    def sync_with_vectorstore(
        self, force: bool = False, filter_conditions: Optional[Dict[str, Any]] = None
    ) -> None:
        """Synchronize in-memory BM25 index with live Qdrant points when new documents are ingested.

        Args:
            force (bool): If True, forces full re-scroll and re-index from Qdrant even if counts match.
            filter_conditions (Optional[Dict[str, Any]]): Metadata filters when scrolling.
        """
        if not self.vector_store:
            return

        # Skip redundant HTTP scrolling if documents are already warm in memory and force is False
        if self.documents and not force:
            return

        try:

            scrolled = self.vector_store.scroll_documents(limit=5000, filter_conditions=filter_conditions)
            if force or not self.documents or len(scrolled) != len(self.documents):
                logger.info(
                    f"Syncing KeywordRetriever with live Qdrant store ({len(scrolled)} vs {len(self.documents)} in memory)."
                )
                self.index_documents(scrolled)
        except Exception as exc:
            logger.warning(f"Failed to sync KeywordRetriever with vector store: {exc}")

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Search for keyword matches using Okapi BM25 scoring across indexed chunks.

        Args:
            query (str): Input search query text.
            top_k (int): Maximum number of top candidates to retrieve.
            score_threshold (Optional[float]): Minimum BM25 score threshold.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.

        Returns:
            List[Tuple[Document, float]]: List of (Document, bm25_score) tuples ordered descending by score.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty or whitespace.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        # Always check and dynamically refresh from vector store so new ingests are immediately searchable
        if self.vector_store:
            self.sync_with_vectorstore(force=kwargs.get("force_refresh", False), filter_conditions=filter_conditions)

        if not self.documents:
            return []

        query_terms = self._tokenize(query)
        if not query_terms:
            return []

        num_docs = len(self.documents)
        scored_candidates: List[Tuple[Document, float]] = []

        for idx, doc in enumerate(self.documents):
            # Apply exact metadata filters if requested
            if filter_conditions:
                match = True
                for k, v in filter_conditions.items():
                    if v is None:
                        continue
                    doc_val = doc.metadata.get(k)
                    if isinstance(v, (list, tuple, set)):
                        if doc_val not in v:
                            match = False
                            break
                    elif doc_val != v:
                        match = False
                        break
                if not match:
                    continue

            if idx >= len(self.doc_terms) or idx >= len(self.doc_term_freqs):
                continue
            doc_len = len(self.doc_terms[idx])
            tf_map = self.doc_term_freqs[idx]

            bm25_score = 0.0

            for q_term in query_terms:
                if q_term not in tf_map:
                    continue
                tf = tf_map[q_term]
                df = self.doc_frequencies.get(q_term, 0)
                # Inverse Document Frequency (Okapi formula with smoothing)
                idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                if idf < 0:
                    idf = 0.0

                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / max(self.avg_doc_len, 1e-6)))
                bm25_score += idf * (numerator / denominator)

            # Check threshold and retain positive hits
            if bm25_score > 0 and (score_threshold is None or bm25_score >= score_threshold):
                scored_candidates.append((doc, float(bm25_score)))

        scored_candidates.sort(key=lambda item: item[1], reverse=True)
        return scored_candidates[:top_k]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Normalize text into lowercase alphanumeric tokens."""
        return [t.lower() for t in re.findall(r"\b\w+\b", text)]


class HybridRetriever(BaseRetriever):
    """Hybrid retriever combining dense semantic search and sparse keyword matching using RRF."""

    def __init__(
        self,
        dense_retriever: Optional[DenseRetriever] = None,
        keyword_retriever: Optional[KeywordRetriever] = None,
        vector_store: Optional[BaseVectorStore] = None,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        keyword_weight: float = 0.5,
    ):
        """Initialize the HybridRetriever.

        Args:
            dense_retriever (Optional[DenseRetriever]): Separate dense retrieval class instance.
            keyword_retriever (Optional[KeywordRetriever]): Separate keyword retrieval class instance.
            vector_store (Optional[BaseVectorStore]): Shared vector store if instances are omitted.
            rrf_k (int): Reciprocal Rank Fusion smoothing constant (typically 60).
            dense_weight (float): Weight for dense scores when `use_rrf=False`.
            keyword_weight (float): Weight for keyword scores when `use_rrf=False`.
        """
        self.vector_store = vector_store or QdrantVectorStore()
        self.dense_retriever = dense_retriever or DenseRetriever(vector_store=self.vector_store)
        self.keyword_retriever = keyword_retriever or KeywordRetriever(vector_store=self.vector_store)
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.keyword_weight = keyword_weight

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        use_rrf: bool = True,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Combine dense and keyword search, merge results, remove duplicates, and rank candidates.

        Args:
            query (str): Input search query text.
            top_k (int): Target number of top hybrid candidates to return.
            score_threshold (Optional[float]): Minimum hybrid score threshold.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.
            use_rrf (bool): If True, ranks using Reciprocal Rank Fusion (RRF); if False, uses weighted score combination.

        Returns:
            List[Tuple[Document, float]]: Deduplicated candidates ranked by hybrid RRF or weighted score.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty or whitespace.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")

        logger.info(f"Executing HybridRetriever parallel search for '{query}' (top_k={top_k}, use_rrf={use_rrf})")

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_dense = executor.submit(
                self.dense_retriever.search,
                query=query,
                top_k=top_k * 2,
                filter_conditions=filter_conditions,
                **kwargs,
            )
            future_keyword = executor.submit(
                self.keyword_retriever.search,
                query=query,
                top_k=top_k * 2,
                filter_conditions=filter_conditions,
                **kwargs,
            )
            dense_hits = future_dense.result()
            keyword_hits = future_keyword.result()

        # Step 3 & 4: Merge results and remove duplicates by content hash or chunk_id
        candidate_docs: Dict[str, Document] = {}
        dense_ranks: Dict[str, int] = {}
        dense_scores: Dict[str, float] = {}
        keyword_ranks: Dict[str, int] = {}
        keyword_scores: Dict[str, float] = {}

        def _get_cid(document: Document) -> str:
            raw_id = str(
                document.metadata.get("chunk_id")
                or document.metadata.get("document_id")
                or hash(document.page_content.strip())
            )
            return raw_id

        for idx, (doc, score) in enumerate(dense_hits):
            cid = _get_cid(doc)
            if cid not in candidate_docs:
                candidate_docs[cid] = doc
            dense_ranks[cid] = idx + 1  # 1-indexed rank
            dense_scores[cid] = float(score)

        for idx, (doc, score) in enumerate(keyword_hits):
            cid = _get_cid(doc)
            if cid not in candidate_docs:
                candidate_docs[cid] = doc
            keyword_ranks[cid] = idx + 1
            keyword_scores[cid] = float(score)

        # Step 5: Rank candidates using normalized RRF or weighted score fusion
        ranked_results: List[Tuple[Document, float]] = []
        max_theoretical_rrf = 2.0 / (self.rrf_k + 1.0)  # Maximum possible RRF score when rank=1 in both

        if use_rrf:
            # Reciprocal Rank Fusion (RRF) normalized to [0.0, 1.0] range
            for cid, doc in candidate_docs.items():
                raw_rrf = 0.0
                if cid in dense_ranks:
                    raw_rrf += 1.0 / (self.rrf_k + dense_ranks[cid])
                if cid in keyword_ranks:
                    raw_rrf += 1.0 / (self.rrf_k + keyword_ranks[cid])

                # Normalize RRF score to 0.0 - 1.0
                norm_rrf = min(1.0, raw_rrf / max_theoretical_rrf) if max_theoretical_rrf > 0 else raw_rrf

                if score_threshold is None or norm_rrf >= score_threshold:
                    updated_meta = dict(doc.metadata)
                    updated_meta["hybrid_score"] = round(norm_rrf, 6)
                    updated_meta["raw_rrf_score"] = round(raw_rrf, 6)
                    updated_meta["dense_rank"] = dense_ranks.get(cid)
                    updated_meta["keyword_rank"] = keyword_ranks.get(cid)
                    doc.metadata = updated_meta
                    ranked_results.append((doc, float(norm_rrf)))
        else:
            # Weighted normalized score fusion
            max_d = max(dense_scores.values()) if dense_scores else 1.0
            max_k = max(keyword_scores.values()) if keyword_scores else 1.0

            for cid, doc in candidate_docs.items():
                norm_d = (dense_scores.get(cid, 0.0) / max_d) if max_d > 0 else 0.0
                norm_k = (keyword_scores.get(cid, 0.0) / max_k) if max_k > 0 else 0.0
                weighted_score = self.dense_weight * norm_d + self.keyword_weight * norm_k

                if score_threshold is None or weighted_score >= score_threshold:
                    updated_meta = dict(doc.metadata)
                    updated_meta["hybrid_score"] = round(weighted_score, 6)
                    doc.metadata = updated_meta
                    ranked_results.append((doc, float(weighted_score)))

        # Deterministic sorting: sort by descending score, then ascending chunk ID
        ranked_results.sort(key=lambda item: (-item[1], _get_cid(item[0])))
        final_slice = ranked_results[:top_k]

        logger.info(
            f"Hybrid retrieval merged {len(dense_hits)} dense hits and {len(keyword_hits)} keyword hits "
            f"into {len(candidate_docs)} unique chunks. Returning top {len(final_slice)}."
        )
        return final_slice


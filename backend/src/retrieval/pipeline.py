"""
End-to-End Retrieval Pipeline (`RetrievalPipeline`).

Orchestrates the complete, modular retrieval lifecycle without modifying ingestion:
1. Chat History & Query Rewriting (`ConversationQueryRewriter`)
2. Multi-Query Generation (`MultiQueryRetriever.generate_queries`)
3. Dense & Keyword Retrieval (`HybridRetriever.search`) across all generated query variations
4. Candidate Fusion & Deduplication by `chunk_id`
5. Candidate Re-ranking (`BaseReranker` / `ConfigurableReranker`)
6. Typed Output (`RetrievalResult`) containing context chunks, scores, and metadata.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple
from langchain_core.documents import Document

from src.models.schemas import QueryRewriteResult, RetrievalResult
from src.retrieval.base import BaseReranker
from src.retrieval.query_expansion import MultiQueryRetriever
from src.retrieval.query_rewriter import ConversationQueryRewriter
from src.retrieval.reranker import ConfigurableReranker
from src.retrieval.retriever import HybridRetriever
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.store import QdrantVectorStore

logger = logging.getLogger(__name__)


class RetrievalPipeline:
    """End-to-end orchestration pipeline connecting query rewriting, multi-query expansion, hybrid search, and re-ranking."""

    def __init__(
        self,
        query_rewriter: Optional[ConversationQueryRewriter] = None,
        multi_query_retriever: Optional[MultiQueryRetriever] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
        reranker: Optional[BaseReranker] = None,
        vector_store: Optional[BaseVectorStore] = None,
    ):
        """Initialize RetrievalPipeline.

        Args:
            query_rewriter (Optional[ConversationQueryRewriter]): Conversation-aware query rewriter.
            multi_query_retriever (Optional[MultiQueryRetriever]): Multi-query generator and variation engine.
            hybrid_retriever (Optional[HybridRetriever]): Hybrid dense + keyword retrieval engine.
            reranker (Optional[BaseReranker]): Candidate re-ranking stage independent of vector DB.
            vector_store (Optional[BaseVectorStore]): Shared Qdrant vector store instance.
        """
        self.vector_store = vector_store or QdrantVectorStore()
        self.query_rewriter = query_rewriter or ConversationQueryRewriter()
        self.multi_query_retriever = multi_query_retriever or MultiQueryRetriever(vector_store=self.vector_store)
        self.hybrid_retriever = hybrid_retriever or HybridRetriever(vector_store=self.vector_store)
        self.reranker = reranker or ConfigurableReranker()

    def run(
        self,
        question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 5,
        fetch_k_per_query: int = 10,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        use_rrf: bool = True,
        **kwargs: Any,
    ) -> RetrievalResult:
        """Execute the end-to-end retrieval lifecycle and return a strongly typed RetrievalResult.

        Args:
            question (str): The latest user question submitted.
            chat_history (Optional[List[Dict[str, str]]]): Prior conversation messages `[{"role": "user", "content": "..."}]`.
            top_k (int): Target number of final context chunks to return after re-ranking.
            fetch_k_per_query (int): Number of candidate chunks to retrieve per query variation during hybrid search.
            score_threshold (Optional[float]): Minimum re-ranked relevance score threshold for final retention.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value filters.
            use_rrf (bool): Whether to use Reciprocal Rank Fusion during hybrid search across dense and keyword hits.
            **kwargs (Any): Additional retrieval parameters passed down the chain.

        Returns:
            RetrievalResult: Typed result payload containing original/rewritten questions, queries, chunks, scores, and metadata.
        """
        if not question or not isinstance(question, str) or not question.strip():
            raise ValueError("Input question cannot be empty or whitespace.")
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        if fetch_k_per_query <= 0:
            raise ValueError(f"fetch_k_per_query must be positive, got {fetch_k_per_query}")

        logger.info(f"Executing RetrievalPipeline for question: '{question}' (top_k={top_k})")

        # 1. Chat History & Query Rewriting
        history = chat_history or []
        rewrite_res = self.query_rewriter.rewrite_query(
            chat_history=history,
            latest_question=question.strip(),
        )
        if isinstance(rewrite_res, QueryRewriteResult):
            rewrite_result = rewrite_res
        else:
            rewritten_str = getattr(rewrite_res, "rewritten_query", None) or str(rewrite_res)
            rewrite_result = QueryRewriteResult(
                original_query=question.strip(),
                rewritten_query=rewritten_str,
                was_rewritten=rewritten_str != question.strip(),
            )
        rewritten_question = rewrite_result.rewritten_query
        logger.debug(f"Query rewrite result: '{rewritten_question}' (was_rewritten={rewrite_result.was_rewritten})")

        # 2. Multi-Query Generation & Deduplication
        generated_queries: List[str] = self.multi_query_retriever.generate_queries(query=rewritten_question)
        
        unique_queries: List[str] = []
        seen_q = set()
        for q in [rewritten_question] + generated_queries:
            q_norm = q.strip()
            if q_norm and q_norm.lower() not in seen_q:
                seen_q.add(q_norm.lower())
                unique_queries.append(q_norm)

        logger.debug(f"Executing parallel hybrid retrieval across {len(unique_queries)} unique query variations.")

        # 3. Parallel Dense + Keyword Hybrid Retrieval across query variations
        from concurrent.futures import ThreadPoolExecutor

        def _search_variation(q_text: str) -> Tuple[str, List[Tuple[Document, float]]]:
            hits = self.hybrid_retriever.search(
                query=q_text,
                top_k=fetch_k_per_query,
                score_threshold=None,  # Filter threshold applied after final re-ranking
                filter_conditions=filter_conditions,
                use_rrf=use_rrf,
                **kwargs,
            )
            return q_text, hits

        with ThreadPoolExecutor(max_workers=min(4, len(unique_queries))) as executor:
            query_search_results = list(executor.map(_search_variation, unique_queries))

        # 4. Fusion and Deduplication
        deduped_candidates: Dict[str, Tuple[Document, float]] = {}

        for _, hits in query_search_results:
            for doc, hit_score in hits:
                cid = str(doc.metadata.get("chunk_id") or doc.metadata.get("document_id") or hash(doc.page_content.strip()))
                if cid in deduped_candidates:
                    existing_doc, existing_score = deduped_candidates[cid]
                    # Multi-query agreement boost: add 15% of secondary hit scores
                    combined_score = min(1.0, max(existing_score, float(hit_score)) + 0.15 * min(existing_score, float(hit_score)))
                    meta = dict(existing_doc.metadata)
                    meta["retrieval_score"] = round(combined_score, 6)
                    meta["matched_queries_count"] = meta.get("matched_queries_count", 1) + 1
                    existing_doc.metadata = meta
                    deduped_candidates[cid] = (existing_doc, combined_score)
                else:
                    meta = dict(doc.metadata)
                    meta["retrieval_score"] = round(float(hit_score), 6)
                    meta["matched_queries_count"] = 1
                    doc.metadata = meta
                    deduped_candidates[cid] = (doc, float(hit_score))


        # Deterministic sorting across candidate pairs before re-ranking
        candidate_pairs = sorted(
            list(deduped_candidates.values()),
            key=lambda item: (-item[1], str(item[0].metadata.get("chunk_id") or hash(item[0].page_content)))
        )
        logger.info(f"Retrieved and deduplicated {len(candidate_pairs)} unique candidates across {len(unique_queries)} queries.")



        # 5. Candidate Re-ranking against standalone rewritten question
        reranked_pairs: List[Tuple[Document, float]] = self.reranker.rerank(
            query=rewritten_question,
            candidates=candidate_pairs,
            top_n=top_k,
            score_threshold=score_threshold,
        )

        # 6. Final Context & Typed Output
        selected_chunks = [doc for doc, _ in reranked_pairs]
        relevance_scores = [float(score) for _, score in reranked_pairs]
        source_metadata = [dict(doc.metadata) for doc in selected_chunks]

        logger.info(f"RetrievalPipeline complete. Returning top {len(selected_chunks)} final context chunks.")

        return RetrievalResult(
            original_question=question.strip(),
            rewritten_question=rewritten_question,
            generated_queries=generated_queries,
            selected_chunks=selected_chunks,
            relevance_scores=relevance_scores,
            source_metadata=source_metadata,
        )

"""
Retriever Agent (`src/agents/retriever_agent.py`).

Sub-agent strictly responsible for:
1. Dense Vector Similarity Search (Qdrant)
2. Sparse BM25 Keyword Search
3. Reciprocal Rank Fusion (RRF)
4. Cross-Encoder Re-ranking (BAAI bge-reranker-large)
5. Detecting out-of-context queries when document chunks are insufficient.
"""

import logging
from typing import Any, Dict, List
from src.agents.state import AgentState
from src.models.schemas import RetrievalResult

logger = logging.getLogger(__name__)


import time

def retriever_agent_node(state: AgentState, retrieval_pipeline: Any, active_ids: List[str]) -> Dict[str, Any]:
    """Retriever Agent Node: Executes Hybrid Search + RRF + Re-ranking against Qdrant."""
    t_start = time.perf_counter()
    query = state.get("rewritten_query") or state.get("question")
    
    filter_conditions = None
    if active_ids and len(active_ids) > 0:
        filter_conditions = {"document_id": active_ids[0]} if len(active_ids) == 1 else {"document_id": active_ids}
    else:
        filter_conditions = None

    logger.info(
        f"[Node: retriever_agent_node] [Input: query='{query}', active_ids={active_ids}, filter_conditions={filter_conditions}]"
    )

    t_pipeline_start = time.perf_counter()
    retrieval_result: RetrievalResult = retrieval_pipeline.run(
        question=query,
        top_k=5,
        filter_conditions=filter_conditions,
    )
    pipeline_latency_ms = (time.perf_counter() - t_pipeline_start) * 1000.0
    
    chunks = retrieval_result.selected_chunks
    scores = retrieval_result.relevance_scores or []
    
    # Fallback to search all vectorstore documents if active_ids filter returns 0 chunks
    if (not chunks or len(chunks) == 0) and filter_conditions is not None:
        logger.info("Retriever Agent: 0 chunks found with document filter. Retrying search across all vectorstore documents...")
        t_fallback_start = time.perf_counter()
        fallback_res: RetrievalResult = retrieval_pipeline.run(
            question=query,
            top_k=5,
            filter_conditions=None,
        )
        pipeline_latency_ms += (time.perf_counter() - t_fallback_start) * 1000.0
        if fallback_res.selected_chunks and len(fallback_res.selected_chunks) > 0:
            chunks = fallback_res.selected_chunks
            scores = fallback_res.relevance_scores or []

    max_score = max(scores) if (scores and len(scores) > 0) else 0.0
    out_of_context = False

    # Perform term overlap verification to ensure candidate chunks actually contain relevant query keywords
    import re
    query_words = set(re.findall(r'\b\w{2,}\b', query.lower()))
    stop_words = {
        "tell", "about", "what", "which", "where", "how", "this", "that", "there", "have", "with",
        "from", "the", "and", "for", "are", "you", "can", "please", "give", "show", "get", "info", "information", "details"
    }
    meaningful_q_words = {w for w in query_words if w not in stop_words}


    match_found = False
    if chunks and meaningful_q_words:
        for c in chunks:
            chunk_text = getattr(c, "page_content", "").lower()
            if any(qw in chunk_text for qw in meaningful_q_words):
                match_found = True
                break

    if not chunks or len(chunks) == 0:
        out_of_context = True
    elif meaningful_q_words and not match_found:
        logger.info(f"Retriever Agent: No keyword overlap found for query '{query}' in document chunks. Setting out_of_context=True.")
        out_of_context = True
    elif max_score < 0.45:
        out_of_context = True



    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    formatted_scores = [round(s, 4) for s in scores]
    logger.info(
        f"[Node: retriever_agent_node] [Execution Time: {total_latency_ms:.2f}ms] [Retrieval Latency: {pipeline_latency_ms:.2f}ms] "
        f"[Retrieved Count: {len(chunks)}] [Similarity Scores: {formatted_scores}] [Max Score: {max_score:.4f}] "
        f"[Output: out_of_context={out_of_context}]"
    )
    
    # Prevent duplicate chunk accumulation across CRAG re-retrieval passes
    existing_chunks = state.get("retrieved_chunks", [])
    existing_ids = {str(getattr(c, "metadata", {}).get("chunk_id") or hash(getattr(c, "page_content", ""))) for c in existing_chunks}

    new_unique_chunks = []
    for c in chunks:
        cid = str(getattr(c, "metadata", {}).get("chunk_id") or hash(getattr(c, "page_content", "")))
        if cid not in existing_ids:
            existing_ids.add(cid)
            new_unique_chunks.append(c)

    return {
        "retrieved_chunks": new_unique_chunks if existing_chunks else chunks,
        "out_of_context": out_of_context,
        "execution_trace": [f"Retriever Agent: Executed Hybrid Search ({len(chunks)} chunks, OutOfContext={out_of_context})."],
    }



"""
System Micro-Profiling and Latency Benchmark Script (`profile_system.py`).

Measures high-resolution execution latencies for:
1. Cache Lookup Latency
2. Embedding Generation Latency
3. Qdrant Dense Similarity Search Latency
4. BM25 Keyword Search Latency
5. Hybrid RRF Fusion Latency
6. Re-ranking Latency
7. Individual Agent LLM Latencies (Planner, Supervisor, Writer, Critic)
8. End-to-End LangGraph Swarm Execution Latency
"""

import time
import logging
from typing import List, Dict, Any
from langchain_core.documents import Document

from src.memory.semantic_cache import SemanticCache
from src.embeddings.embedder import GeminiEmbeddingService
from src.retrieval.retriever import DenseRetriever, KeywordRetriever, HybridRetriever
from src.retrieval.reranker import HeuristicReranker, ConfigurableReranker
from src.retrieval.pipeline import RetrievalPipeline
from src.models.schemas import RetrievalResult
from src.orchestrator.chat_service import ChatService

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("profiler")

def run_performance_profiler():
    print("=" * 70)
    print("RUNNING END-TO-END RAG SYSTEM LATENCY & BOTTLENECK PROFILE")
    print("=" * 70)


    results: Dict[str, float] = {}

    # --------------------------------------------------------------------------
    # 1. CACHE LATENCY
    # --------------------------------------------------------------------------
    print("\n1. Measuring Semantic Cache Latency...")
    cache = SemanticCache(max_entries=100)
    cache.clear()
    sample_vec = [0.01 * i for i in range(768)]
    
    t0 = time.perf_counter()
    cache.get(sample_vec)
    t1 = time.perf_counter()
    cache_miss_latency = (t1 - t0) * 1000.0
    results["Cache Miss Lookup"] = cache_miss_latency
    print(f"   - Cache Miss Latency: {cache_miss_latency:.3f} ms")

    # --------------------------------------------------------------------------
    # 2. EMBEDDING GENERATION LATENCY
    # --------------------------------------------------------------------------
    print("\n2. Measuring Embedding Generation Latency...")
    embedder = GeminiEmbeddingService()
    t0 = time.perf_counter()
    vec = embedder.embed_query("What is Artificial Intelligence?")
    t1 = time.perf_counter()
    embed_latency = (t1 - t0) * 1000.0
    results["Embedding Generation"] = embed_latency
    print(f"   - Gemini Embedding API Latency (768d): {embed_latency:.2f} ms")

    # --------------------------------------------------------------------------
    # 3. RETRIEVAL & HYBRID SEARCH LATENCY
    # --------------------------------------------------------------------------
    print("\n3. Measuring Retrieval Component Latencies...")
    docs = [
        Document(page_content=f"Sample chunk {i} describing artificial intelligence concepts and neural networks.", metadata={"chunk_id": f"c_{i}", "document_id": "doc_1"})
        for i in range(200)
    ]
    
    # BM25 Search
    keyword_retriever = KeywordRetriever(documents=docs)
    t0 = time.perf_counter()
    bm25_hits = keyword_retriever.search(query="neural networks", top_k=10)
    t1 = time.perf_counter()
    bm25_latency = (t1 - t0) * 1000.0
    results["BM25 Keyword Search"] = bm25_latency
    print(f"   - Sparse BM25 Search Latency (200 docs): {bm25_latency:.3f} ms")

    # Hybrid Search RRF Fusion
    hybrid_retriever = HybridRetriever(keyword_retriever=keyword_retriever)
    t0 = time.perf_counter()
    hybrid_hits = hybrid_retriever.search(query="artificial intelligence", top_k=5)
    t1 = time.perf_counter()
    hybrid_latency = (t1 - t0) * 1000.0
    results["Hybrid RRF Search"] = hybrid_latency
    print(f"   - Hybrid RRF Fusion Latency: {hybrid_latency:.2f} ms")

    # --------------------------------------------------------------------------
    # 4. RE-RANKING LATENCY
    # --------------------------------------------------------------------------
    print("\n4. Measuring Re-ranking Latency...")
    reranker = ConfigurableReranker(strategy="heuristic")
    candidate_pairs = [(doc, 0.8) for doc in docs[:20]]
    
    t0 = time.perf_counter()
    reranked = reranker.rerank(query="neural networks", candidates=candidate_pairs, top_n=5)
    t1 = time.perf_counter()
    rerank_latency = (t1 - t0) * 1000.0
    results["Heuristic Reranking"] = rerank_latency
    print(f"   - Heuristic Re-ranking Latency (20 candidates): {rerank_latency:.3f} ms")

    # --------------------------------------------------------------------------
    # 5. END-TO-END SWARM AGENT PROFILE
    # --------------------------------------------------------------------------
    print("\n5. Measuring End-to-End 5-Agent Swarm Latency...")
    chat_service = ChatService()
    
    t0 = time.perf_counter()
    response = chat_service.chat(question="What is the core topic of the document?")
    t1 = time.perf_counter()
    total_swarm_latency = (t1 - t0) * 1000.0
    results["End-to-End Swarm Execution"] = total_swarm_latency
    print(f"   - Full 5-Agent Swarm Execution Latency: {total_swarm_latency:.2f} ms ({total_swarm_latency/1000.0:.2f} s)")

    # --------------------------------------------------------------------------
    # PROFILING SUMMARY REPORT
    # --------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SYSTEM LATENCY PROFILING SUMMARY TABLE")

    print("=" * 70)
    print(f"{'Component / Operation':<35} | {'Latency (ms)':<15} | {'Share of E2E (%)':<15}")
    print("-" * 70)
    for comp, lat in results.items():
        share = (lat / total_swarm_latency * 100.0) if total_swarm_latency > 0 else 0.0
        print(f"{comp:<35} | {lat:<15.2f} | {share:<15.2f}%")
    print("=" * 70)

if __name__ == "__main__":
    run_performance_profiler()

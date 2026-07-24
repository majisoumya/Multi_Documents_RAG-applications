"""
Multi-Query Retriever implementation (`MultiQueryRetriever`).

Expands a standalone user query into 3 to 5 alternative semantic search variations
using Mistral AI (`mistral-large-latest`), custom generator hooks, or deterministic heuristic
fallbacks. Executes multi-query vector search across all variations (including the original
question) and deduplicates retrieved chunks while preserving the highest similarity score.
"""

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from langchain_core.documents import Document

from src.models.schemas import MultiQueryResult
from src.vectorstore.base import BaseVectorStore
from src.vectorstore.store import QdrantVectorStore

logger = logging.getLogger(__name__)


class MultiQueryRetriever:
    """Multi-query retriever generating semantic query variations and deduplicating chunks."""

    def __init__(
        self,
        vector_store: Optional[BaseVectorStore] = None,
        llm_client: Optional[Any] = None,
        generator_func: Optional[Callable[[str], List[str]]] = None,
        num_queries: int = 4,
    ):
        """Initialize the MultiQueryRetriever.

        Args:
            vector_store (Optional[BaseVectorStore]): Underlying Qdrant vector database store.
            llm_client (Optional[Any]): LangChain ChatMistralAI or compatible LLM client.
            generator_func (Optional[Callable[[str], List[str]]]): Hook returning alternative search queries.
            num_queries (int): Target number of generated variations (must be between 3 and 5).
        """
        self.vector_store = vector_store or QdrantVectorStore()
        self.llm_client = llm_client
        self.generator_func = generator_func
        # Enforce strict bounds between 3 and 5 generated variations
        self.num_queries = max(3, min(5, num_queries))

    def generate_queries(self, query: str) -> List[str]:
        """Generate 3 to 5 semantic variations of the standalone user query.

        Args:
            query (str): Original standalone user query.

        Returns:
            List[str]: Guaranteed list of 3 to 5 alternative search queries.

        Raises:
            ValueError: If `query` is empty or whitespace.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("User query cannot be empty.")

        clean_query = query.strip()
        raw_candidates: List[str] = []

        # 1. Custom generator hook if supplied
        if self.generator_func:
            logger.info("Generating alternative queries via custom generator_func.")
            try:
                hook_queries = self.generator_func(clean_query)
                if isinstance(hook_queries, list):
                    raw_candidates.extend(hook_queries)
            except Exception as exc:
                logger.warning(f"Custom generator_func failed ({exc}). Falling back to alternative methods.")

        # 2. Mistral / LLM Client if supplied and we still need candidates
        if self.llm_client and len(raw_candidates) < self.num_queries:
            logger.info(f"Generating {self.num_queries} alternative queries using LLM client.")
            try:
                system_prompt = (
                    f"You are an expert search query generator for a Retrieval-Augmented Generation (RAG) database. "
                    f"Generate exactly {self.num_queries} distinct, high-quality semantic variations of the user's standalone search query.\n"
                    f"RULES:\n"
                    f"1. Output exactly {self.num_queries} alternative query strings, exactly one per line.\n"
                    f"2. Do NOT include numbers, bullet points, quotes, or preambles.\n"
                    f"3. Preserve original question intent and keywords without drifting into irrelevant topics.\n"
                    f"4. Do NOT answer the question."
                )
                user_prompt = f"Original Query:\n{clean_query}\n\nAlternative Queries:"

                if hasattr(self.llm_client, "invoke"):
                    response = self.llm_client.invoke([{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}])
                    text_out = response.content.strip() if hasattr(response, "content") else str(response).strip()
                else:
                    text_out = str(self.llm_client(system_prompt + "\n" + user_prompt)).strip()

                if text_out:
                    lines = [line.strip() for line in text_out.splitlines() if line.strip()]
                    raw_candidates.extend(lines)
            except Exception as exc:
                logger.warning(f"LLM query generation failed ({exc}). Falling back to heuristic expansion.")

        # Clean, deduplicate against original query, and filter
        cleaned_queries = self._filter_and_bound_queries(raw_candidates, clean_query)

        # 3. Deterministic Heuristic Fallback if we still don't have at least 3 queries
        if len(cleaned_queries) < 3:
            logger.info("Applying heuristic semantic query expansion fallback.")
            heuristic_queries = self._heuristic_expand_query(clean_query)
            cleaned_queries = self._filter_and_bound_queries(cleaned_queries + heuristic_queries, clean_query)

        logger.debug(f"Generated {len(cleaned_queries)} alternative queries for '{clean_query}': {cleaned_queries}")
        return cleaned_queries

    def retrieve(
        self,
        query: str,
        top_k_per_query: int = 4,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
    ) -> MultiQueryResult:
        """Execute multi-query vector retrieval and deduplicate overlapping chunks.

        Args:
            query (str): Standalone user query.
            top_k_per_query (int): Maximum number of top candidates to retrieve for each query.
            score_threshold (Optional[float]): Minimum similarity threshold for candidate retention.
            filter_conditions (Optional[Dict[str, Any]]): Exact metadata key-value match filters.

        Returns:
            MultiQueryResult: Pydantic result containing original query, generated variations, and deduplicated Documents.

        Raises:
            ValueError: If `query` is empty or `top_k_per_query` <= 0.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query string cannot be empty.")
        if top_k_per_query <= 0:
            raise ValueError(f"top_k_per_query must be positive, got {top_k_per_query}")

        clean_query = query.strip()
        generated_queries = self.generate_queries(clean_query)

        # Requirement 1: Preserve original question by including it first in the search batch
        all_queries = [clean_query] + generated_queries
        logger.info(f"Executing multi-query retrieval across {len(all_queries)} total queries (top_k={top_k_per_query}).")

        dedup_map: Dict[str, Tuple[Document, float]] = {}

        for q_idx, q_text in enumerate(all_queries):
            try:
                results = self.vector_store.search_similarity(
                    query=q_text,
                    top_k=top_k_per_query,
                    score_threshold=score_threshold,
                    filter_conditions=filter_conditions,
                )
                for doc, score in results:
                    # Requirement 5: Deduplicate chunks based on chunk_id or document_id
                    chunk_id = str(doc.metadata.get("chunk_id") or doc.metadata.get("id") or hash(doc.page_content))

                    if chunk_id not in dedup_map or score > dedup_map[chunk_id][1]:
                        # Retain the highest similarity score when the same chunk matches multiple queries
                        updated_meta = dict(doc.metadata)
                        updated_meta["retrieval_score"] = float(score)
                        doc.metadata = updated_meta
                        dedup_map[chunk_id] = (doc, float(score))
            except Exception as exc:
                logger.error(f"Vector search failed for query #{q_idx+1} ('{q_text}'): {exc}")

        # Sort deduplicated chunks descending by maximum similarity score across all variations
        sorted_candidates = sorted(dedup_map.values(), key=lambda item: item[1], reverse=True)
        final_docs = [doc for doc, _ in sorted_candidates]

        logger.info(
            f"Multi-query retrieval completed for '{clean_query}'. "
            f"Deduplicated {len(final_docs)} distinct chunks across {len(all_queries)} queries."
        )

        return MultiQueryResult(
            original_query=clean_query,
            generated_queries=generated_queries,
            retrieved_documents=final_docs,
        )

    def _filter_and_bound_queries(self, raw_queries: List[str], original_query: str) -> List[str]:
        """Clean, deduplicate against original query, and enforce [3, num_queries] bounds."""
        clean_list: List[str] = []
        seen = {original_query.lower().strip()}

        for item in raw_queries:
            # Remove numbering prefix if present (e.g., "1. What is...", "- What is...")
            cleaned = re.sub(r"^\d+[\.\)\-\:]\s*|^[\*\-\•]\s*", "", item).strip()
            # Remove wrapping quotes
            cleaned = cleaned.strip('"\'')
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                clean_list.append(cleaned)

            if len(clean_list) == self.num_queries:
                break

        return clean_list

    def _heuristic_expand_query(self, query: str) -> List[str]:
        """Generate deterministic semantic search variations using rule-based heuristics."""
        clean_q = query.rstrip("?. ").strip()
        # Extract core subject by stripping question word preambles
        subject = re.sub(
            r"^(What|Where|When|Why|How|Who|Which)\s+(is|are|does|do|can|should|the|an|a|about)\s+",
            "",
            clean_q,
            flags=re.IGNORECASE,
        ).strip()

        if not subject or len(subject) < 3:
            subject = clean_q

        variations = [
            f"What is the definition, core meaning, and architecture of {subject}?",
            f"{subject} key features, benefits, and practical use cases",
            f"Detailed technical overview and explanation of {subject}",
            f"How does {subject} work? principles and fundamental components",
            f"{subject} implementation guide and design considerations",
        ]

        return variations[: self.num_queries]

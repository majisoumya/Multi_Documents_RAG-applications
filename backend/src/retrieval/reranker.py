"""
Configurable candidate document re-ranking stage (`HeuristicReranker`, `CrossEncoderReranker`,
`MistralLLMReranker`, `ConfigurableReranker`).

Evaluates retrieved candidate chunks against the user query using heuristic term overlap,
cross-encoder scoring, or Mistral AI (`mistral-large-latest`) semantic scoring.
Strictly independent from vector databases and does not modify the ingestion pipeline.
"""

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from langchain_core.documents import Document

from src.retrieval.base import BaseReranker

logger = logging.getLogger(__name__)


class HeuristicReranker(BaseReranker):
    """Deterministic heuristic re-ranker evaluating term overlap, proximity, and title matches."""

    def __init__(
        self,
        title_boost: float = 0.2,
        exact_phrase_boost: float = 0.3,
        prior_score_weight: float = 0.6,
    ):
        """Initialize HeuristicReranker.

        Args:
            title_boost (float): Score boost for query term overlap in document title/parent_section.
            exact_phrase_boost (float): Score boost when query phrase appears verbatim in chunk text.
            prior_score_weight (float): Weight assigned to prior dense retrieval score when blending.
        """
        self.title_boost = title_boost
        self.exact_phrase_boost = exact_phrase_boost
        self.prior_score_weight = prior_score_weight


    def rerank(
        self,
        query: str,
        candidates: Union[List[Document], List[Tuple[Document, float]]],
        top_n: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """Re-rank candidate documents using fast heuristic overlap evaluation.

        Args:
            query (str): Input query text.
            candidates (Union[List[Document], List[Tuple[Document, float]]]): Candidate chunks or tuples.
            top_n (Optional[int]): Maximum number of top re-ranked candidates to return.
            score_threshold (Optional[float]): Minimum re-ranked score threshold.

        Returns:
            List[Tuple[Document, float]]: Re-ranked (Document, rerank_score) tuples ordered descending.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query string cannot be empty.")
        if not candidates:
            return []

        docs, prior_scores = _extract_docs_and_priors(candidates)
        query_clean = query.strip().lower()
        query_terms = set(re.findall(r"\b\w+\b", query_clean))

        scored_results: List[Tuple[Document, float]] = []

        for idx, doc in enumerate(docs):
            prior = prior_scores[idx]
            content_clean = doc.page_content.lower()
            content_terms = set(re.findall(r"\b\w+\b", content_clean))

            # 1. Term overlap ratio [0.0, 1.0]
            if query_terms:
                overlap_ratio = len(query_terms & content_terms) / len(query_terms)
            else:
                overlap_ratio = 0.0

            # 2. Exact phrase match boost
            phrase_score = self.exact_phrase_boost if query_clean in content_clean else 0.0

            # 3. Title / section metadata match boost
            title_text = str(doc.metadata.get("title") or doc.metadata.get("parent_section") or "").lower()
            title_terms = set(re.findall(r"\b\w+\b", title_text))
            title_score = self.title_boost if (query_terms and (query_terms & title_terms)) else 0.0

            # Blend overlap, boosts, and prior retrieval score
            raw_score = (
                (1.0 - self.prior_score_weight) * min(1.0, overlap_ratio + phrase_score + title_score)
                + self.prior_score_weight * min(1.0, prior)
            )

            if score_threshold is None or raw_score >= score_threshold:
                _inject_metadata_scores(doc, raw_score, prior)
                scored_results.append((doc, float(raw_score)))

        scored_results.sort(key=lambda item: item[1], reverse=True)
        return scored_results[:top_n] if (top_n is not None and top_n > 0) else scored_results


class CrossEncoderReranker(BaseReranker):
    """Re-ranker utilizing sentence-transformers `CrossEncoder` or pre-loaded scoring models."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model: Optional[Any] = None,
        scorer_func: Optional[Callable[[List[Tuple[str, str]]], List[float]]] = None,
    ):
        """Initialize CrossEncoderReranker.

        Args:
            model_name (str): HuggingFace model identifier for CrossEncoder.
            model (Optional[Any]): Pre-loaded CrossEncoder instance.
            scorer_func (Optional[Callable[[List[Tuple[str, str]]], List[float]]]): Custom scoring callback taking `[(query, doc_text)]`.
        """
        self.model_name = model_name
        self.model = model
        self.scorer_func = scorer_func

    def rerank(
        self,
        query: str,
        candidates: Union[List[Document], List[Tuple[Document, float]]],
        top_n: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """Re-rank candidates using cross-encoder sentence pair scoring.

        Args:
            query (str): Input query text.
            candidates (Union[List[Document], List[Tuple[Document, float]]]): Candidate chunks or tuples.
            top_n (Optional[int]): Maximum number of top candidates to return.
            score_threshold (Optional[float]): Minimum score threshold.

        Returns:
            List[Tuple[Document, float]]: Re-ranked (Document, rerank_score) tuples.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query string cannot be empty.")
        if not candidates:
            return []

        docs, prior_scores = _extract_docs_and_priors(candidates)
        pairs = [(query.strip(), doc.page_content) for doc in docs]
        scores: List[float] = []

        if self.scorer_func:
            logger.info("Scoring cross-encoder pairs using custom scorer_func.")
            scores = list(self.scorer_func(pairs))
        elif self.model and hasattr(self.model, "predict"):
            logger.info("Scoring cross-encoder pairs using pre-loaded model instance.")
            raw_scores = self.model.predict(pairs)
            scores = [float(s) for s in raw_scores]
        else:
            try:
                from sentence_transformers import CrossEncoder
                logger.info(f"Loading CrossEncoder model '{self.model_name}' for candidate re-ranking.")
                self.model = CrossEncoder(self.model_name)
                raw_scores = self.model.predict(pairs)
                scores = [float(s) for s in raw_scores]
            except Exception as exc:
                logger.warning(f"CrossEncoder prediction failed ({exc}). Falling back to heuristic reranking.")
                fallback = HeuristicReranker()
                return fallback.rerank(query, candidates, top_n=top_n, score_threshold=score_threshold)

        scored_results: List[Tuple[Document, float]] = []
        for idx, doc in enumerate(docs):
            score = scores[idx] if idx < len(scores) else 0.0
            if score_threshold is None or score >= score_threshold:
                _inject_metadata_scores(doc, score, prior_scores[idx])
                scored_results.append((doc, float(score)))

        scored_results.sort(key=lambda item: item[1], reverse=True)
        return scored_results[:top_n] if (top_n is not None and top_n > 0) else scored_results


class MistralLLMReranker(BaseReranker):
    """LLM-driven candidate re-ranker evaluating passage relevance via Mistral AI or custom callbacks."""

    def __init__(
        self,
        llm_client: Optional[Any] = None,
        scorer_func: Optional[Callable[[str, List[Document]], List[float]]] = None,
    ):
        """Initialize MistralLLMReranker.

        Args:
            llm_client (Optional[Any]): LangChain ChatMistralAI or compatible LLM client.
            scorer_func (Optional[Callable[[str, List[Document]], List[float]]]): Callback returning relevance score (`0.0` to `1.0`) for each candidate.
        """
        self.llm_client = llm_client
        self.scorer_func = scorer_func

    def rerank(
        self,
        query: str,
        candidates: Union[List[Document], List[Tuple[Document, float]]],
        top_n: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """Re-rank candidate documents using LLM relevance scoring.

        Args:
            query (str): Input query text.
            candidates (Union[List[Document], List[Tuple[Document, float]]]): Candidate chunks or tuples.
            top_n (Optional[int]): Maximum number of top candidates to return.
            score_threshold (Optional[float]): Minimum score threshold.

        Returns:
            List[Tuple[Document, float]]: Re-ranked (Document, rerank_score) tuples.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query string cannot be empty.")
        if not candidates:
            return []

        docs, prior_scores = _extract_docs_and_priors(candidates)
        scores: List[float] = []

        if self.scorer_func:
            logger.info("Scoring candidates via custom LLM scorer_func.")
            scores = list(self.scorer_func(query.strip(), docs))
        elif self.llm_client:
            logger.info(f"Evaluating relevance of {len(docs)} candidates via Mistral LLM client.")
            for doc in docs:
                prompt = (
                    f"Rate how relevant the following passage is to answering the query on a scale from 0.0 to 10.0.\n"
                    f"Output ONLY a single number.\n\n"
                    f"Query: {query.strip()}\n"
                    f"Passage: {doc.page_content.strip()[:600]}\n\n"
                    f"Relevance Score (0.0 to 10.0):"
                )
                try:
                    if hasattr(self.llm_client, "invoke"):
                        resp = self.llm_client.invoke(prompt)
                        txt = resp.content.strip() if hasattr(resp, "content") else str(resp).strip()
                    else:
                        txt = str(self.llm_client(prompt)).strip()

                    matches = re.findall(r"(\d+(?:\.\d+)?)", txt)
                    val = float(matches[-1]) / 10.0 if matches else 0.5
                    scores.append(min(1.0, max(0.0, val)))
                except Exception as exc:
                    logger.warning(f"LLM item scoring failed ({exc}); assigning default 0.5.")
                    scores.append(0.5)
        else:
            logger.info("No LLM client or hook provided; falling back to HeuristicReranker.")
            return HeuristicReranker().rerank(query, candidates, top_n=top_n, score_threshold=score_threshold)

        scored_results: List[Tuple[Document, float]] = []
        for idx, doc in enumerate(docs):
            score = scores[idx] if idx < len(scores) else 0.0
            if score_threshold is None or score >= score_threshold:
                _inject_metadata_scores(doc, score, prior_scores[idx])
                scored_results.append((doc, float(score)))

        scored_results.sort(key=lambda item: item[1], reverse=True)
        return scored_results[:top_n] if (top_n is not None and top_n > 0) else scored_results


class ConfigurableReranker(BaseReranker):
    """Facade and router allowing configurable re-ranking strategies independent of vector storage."""

    def __init__(
        self,
        strategy: str = "heuristic",
        heuristic_reranker: Optional[HeuristicReranker] = None,
        cross_encoder_reranker: Optional[CrossEncoderReranker] = None,
        llm_reranker: Optional[MistralLLMReranker] = None,
    ):
        """Initialize ConfigurableReranker.

        Args:
            strategy (str): Re-ranking strategy (`heuristic`, `cross_encoder`, or `llm`).
            heuristic_reranker (Optional[HeuristicReranker]): Pre-configured heuristic re-ranker.
            cross_encoder_reranker (Optional[CrossEncoderReranker]): Pre-configured cross-encoder re-ranker.
            llm_reranker (Optional[MistralLLMReranker]): Pre-configured LLM re-ranker.
        """
        self.strategy = strategy.lower().strip()
        self.heuristic = heuristic_reranker or HeuristicReranker()
        self.cross_encoder = cross_encoder_reranker or CrossEncoderReranker()
        self.llm = llm_reranker or MistralLLMReranker()

    def rerank(
        self,
        query: str,
        candidates: Union[List[Document], List[Tuple[Document, float]]],
        top_n: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Tuple[Document, float]]:
        """Delegate candidate re-ranking to the currently configured strategy.

        Args:
            query (str): Input query text.
            candidates (Union[List[Document], List[Tuple[Document, float]]]): Candidate chunks or tuples.
            top_n (Optional[int]): Maximum number of top candidates to return.
            score_threshold (Optional[float]): Minimum score threshold.

        Returns:
            List[Tuple[Document, float]]: Re-ranked (Document, rerank_score) tuples.
        """
        if not query or not isinstance(query, str) or not query.strip():
            raise ValueError("Query string cannot be empty.")

        if self.strategy in ("cross_encoder", "crossencoder"):
            logger.debug("Routing candidate re-ranking to CrossEncoderReranker.")
            return self.cross_encoder.rerank(query, candidates, top_n=top_n, score_threshold=score_threshold)
        elif self.strategy in ("llm", "mistral", "mistral_llm"):
            logger.debug("Routing candidate re-ranking to MistralLLMReranker.")
            return self.llm.rerank(query, candidates, top_n=top_n, score_threshold=score_threshold)
        else:
            logger.debug("Routing candidate re-ranking to HeuristicReranker.")
            return self.heuristic.rerank(query, candidates, top_n=top_n, score_threshold=score_threshold)

    def rerank_documents(
        self,
        query: str,
        candidates: Union[List[Document], List[Tuple[Document, float]]],
        top_n: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Document]:
        """Convenience method returning re-ranked `Document` objects directly with metadata injected."""
        scored_pairs = self.rerank(query, candidates, top_n=top_n, score_threshold=score_threshold)
        return [doc for doc, _ in scored_pairs]


def _extract_docs_and_priors(
    candidates: Union[List[Document], List[Tuple[Document, float]]]
) -> Tuple[List[Document], List[float]]:
    """Split candidate inputs into parallel lists of Document objects and prior retrieval scores."""
    docs: List[Document] = []
    priors: List[float] = []
    for item in candidates:
        if isinstance(item, tuple):
            docs.append(item[0])
            priors.append(float(item[1]))
        elif isinstance(item, Document):
            docs.append(item)
            priors.append(float(item.metadata.get("hybrid_score") or item.metadata.get("retrieval_score") or 0.0))
    return docs, priors


def _inject_metadata_scores(doc: Document, rerank_score: float, prior_score: float) -> None:
    """Safely attach `rerank_score` and `prior_retrieval_score` into document metadata."""
    meta = dict(doc.metadata)
    meta["rerank_score"] = round(float(rerank_score), 6)
    if prior_score > 0:
        meta["prior_retrieval_score"] = round(float(prior_score), 6)
    doc.metadata = meta

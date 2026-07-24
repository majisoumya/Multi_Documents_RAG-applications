"""
End-to-End Conversational RAG Service (`src/orchestrator/chat_service.py`).

Orchestrates the complete, structured multi-turn RAG lifecycle without coupling business logic:
1. User Question
2. Load Chat History (`BaseConversationManager`)
3. Rewrite Query (`RetrievalPipeline` / `ConversationQueryRewriter`)
4. Generate Multiple Queries (`MultiQueryRetriever`)
5. Retrieve (`HybridRetriever` dense + keyword + RRF across variations)
6. Rerank (`ConfigurableReranker`)
7. Build Context (`RetrievalResult`)
8. Call LLM & Validate Structured Output (`StructuredGenerator` / `RAGResponse`)
9. Save Chat History
10. Return typed `ChatResponse`.
"""

import logging
import uuid
from typing import Any, Dict, List, Optional
from src.generation.generator import StructuredGenerator
from src.memory.base import BaseConversationManager
from src.memory.chat_history import SQLAlchemyConversationManager
from src.models.schemas import ChatResponse, RAGResponse, RetrievalResult
from src.retrieval.pipeline import RetrievalPipeline

logger = logging.getLogger(__name__)


class ChatService:
    """Orchestrates multi-turn RAG conversations combining memory, retrieval, and structured generation."""

    def __init__(
        self,
        retrieval_pipeline: Optional[RetrievalPipeline] = None,
        generator: Optional[StructuredGenerator] = None,
        memory_manager: Optional[BaseConversationManager] = None,
    ):
        """Initialize ChatService with modular retrieval, generation, and memory dependencies.

        Args:
            retrieval_pipeline (Optional[RetrievalPipeline]): End-to-end retrieval and re-ranking pipeline.
            generator (Optional[StructuredGenerator]): Structured LLM generation engine.
            memory_manager (Optional[BaseConversationManager]): Conversation storage and history manager.
        """
        self.retrieval_pipeline = retrieval_pipeline or RetrievalPipeline()
        self.generator = generator or StructuredGenerator()
        self.memory_manager = memory_manager or SQLAlchemyConversationManager()

    def chat(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        top_k: int = 5,
        fetch_k_per_query: int = 10,
        score_threshold: Optional[float] = None,
        filter_conditions: Optional[Dict[str, Any]] = None,
        window_size: int = 4,
        **kwargs: Any,
    ) -> ChatResponse:
        """Execute a complete conversational turn and return a validated ChatResponse.

        Args:
            question (str): User's submitted question.
            conversation_id (Optional[str]): Unique session ID. If not provided or not found, a new conversation is initialized.
            top_k (int): Number of final context chunks to pass to the LLM after re-ranking.
            fetch_k_per_query (int): Candidate chunks retrieved per multi-query variation during hybrid search.
            score_threshold (Optional[float]): Minimum normalized relevance score for context retention.
            filter_conditions (Optional[Dict[str, Any]]): Metadata key-value filters.
            window_size (int): Number of recent conversation turns to include for context and query rewriting.
            **kwargs (Any): Additional options passed down to retrieval or generation.

        Returns:
            ChatResponse: Strongly-typed response containing answer, summary, sources, confidence, follow-ups, and audit trace.
        """
        if not question or not isinstance(question, str) or not question.strip():
            raise ValueError("User question cannot be empty or whitespace.")

        # Dynamic retrieval context scaling for summary intents
        summary_keywords = ["summarize", "summary", "overview", "full video", "everything about", "whole video", "whole document"]
        if any(keyword in question.lower() for keyword in summary_keywords):
            top_k = 30
            logger.info(f"Summary intent detected. Dynamically boosting top_k to {top_k}")

        # 1. Ensure active conversation session
        if not conversation_id or not conversation_id.strip():
            conv = self.memory_manager.create_conversation()
            conversation_id = conv.conversation_id
            logger.info(f"Created new chat session: {conversation_id}")
        else:
            conversation_id = conversation_id.strip()
            conv = self.memory_manager.get_conversation(conversation_id)
            if not conv:
                conv = self.memory_manager.create_conversation(conversation_id=conversation_id)
                logger.info(f"Registered explicit chat session ID: {conversation_id}")

        # 2. Load Chat History
        history_msgs = self.memory_manager.get_conversation_history(conversation_id=conversation_id, max_turns=window_size)
        chat_history_dicts = [{"role": msg.role, "content": msg.content} for msg in history_msgs]
        logger.debug(f"Loaded {len(chat_history_dicts)} historical messages for session {conversation_id}")

        # Check session metadata for active document filters
        if not filter_conditions and conv and conv.metadata is not None:
            active_ids = conv.metadata.get("active_document_ids", [])
            if active_ids and isinstance(active_ids, list) and len(active_ids) > 0:
                if len(active_ids) == 1:
                    filter_conditions = {"document_id": active_ids[0]}
                else:
                    filter_conditions = {"document_id": active_ids}
                logger.info(f"Automatically scoping retrieval for session '{conversation_id}' to active documents: {active_ids}")
            else:
                # STRICT ISOLATION: If the chat has no active documents, do not query the global document pool.
                filter_conditions = {"document_id": "NONE_UPLOADED_YET"}
                logger.info(f"Strict isolation: Session '{conversation_id}' has no documents. Blocking global retrieval.")

        # 3. Rewrite Query → 4. Generate Multiple Queries → 5. Retrieve → 6. Rerank → 7. Build Context
        retrieval_result: RetrievalResult = self.retrieval_pipeline.run(
            question=question.strip(),
            chat_history=chat_history_dicts,
            top_k=top_k,
            fetch_k_per_query=fetch_k_per_query,
            score_threshold=score_threshold,
            filter_conditions=filter_conditions,
            **kwargs,
        )
        logger.info(f"Retrieved {len(retrieval_result.selected_chunks)} context chunks for question: '{question}'")

        # 8. Call LLM & Validate Structured Output
        rag_response: RAGResponse = self.generator.generate(
            question=question.strip(),
            retrieval_result=retrieval_result,
            chat_history=chat_history_dicts,
        )
        logger.info(f"Generated structured response with confidence: {rag_response.confidence}")

        # 9. Save Chat History
        self.memory_manager.add_message(conversation_id=conversation_id, role="user", content=question.strip())
        self.memory_manager.add_message(conversation_id=conversation_id, role="assistant", content=rag_response.answer)
        logger.debug(f"Saved turn to conversation memory: {conversation_id}")

        # 10. Return ChatResponse
        return ChatResponse(
            conversation_id=conversation_id,
            question=question.strip(),
            answer=rag_response.answer,
            summary=rag_response.summary,
            key_points=rag_response.key_points,
            sources=rag_response.sources,
            confidence=rag_response.confidence,
            follow_up_questions=rag_response.follow_up_questions,
            retrieval_result=retrieval_result,
            rag_response=rag_response,
        )

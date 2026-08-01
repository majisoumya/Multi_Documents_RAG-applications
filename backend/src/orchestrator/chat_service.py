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
        from src.agents.supervisor import SupervisorAgent
        self.supervisor = SupervisorAgent()
        if not hasattr(self, "_pending_web_sessions"):
            self._pending_web_sessions: Dict[str, str] = {}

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

        # 1.5 Handle HITL Decline Message
        from src.utils.json_utils import is_approval_message, is_decline_message
        if is_decline_message(question) and conversation_id in self._pending_web_sessions:
            self._pending_web_sessions.pop(conversation_id, None)
            decline_ans = "Okay. I will answer only from the uploaded documents."
            rag_res = RAGResponse(
                answer=decline_ans,
                summary="User declined web search. Remaining strictly within uploaded documents.",
                key_points=["Web search declined.", "Answering strictly from uploaded documents."],
                sources=["Uploaded Document Context"],
                confidence=1.0,
                follow_up_questions=[],
            )
            self.memory_manager.add_message(conversation_id=conversation_id, role="user", content=question.strip())
            self.memory_manager.add_message(conversation_id=conversation_id, role="assistant", content=decline_ans)
            return ChatResponse(
                conversation_id=conversation_id,
                rag_response=rag_res,
                execution_trace=["User declined web search. Returned grounded fallback."],
            )

        # 2. Load Chat History
        history_msgs = self.memory_manager.get_conversation_history(conversation_id=conversation_id, max_turns=window_size)
        chat_history_dicts = [{"role": msg.role, "content": msg.content} for msg in history_msgs]

        # 0. Check SemanticCache for instant hit (< 5ms)
        query_vec = []
        try:
            from src.memory.semantic_cache import get_semantic_cache
            sem_cache = get_semantic_cache()
            if sem_cache:
                cached_resp = sem_cache.get(question.strip(), query_vector=query_vec if query_vec else None)
                if cached_resp:
                    logger.info(f"⚡ [Semantic Cache HIT] Returning cached response for '{question.strip()[:40]}...'")
                    return ChatResponse(
                        conversation_id=conversation_id,
                        rag_response=cached_resp,
                        execution_trace=["Semantic Cache HIT: Returned pre-cached response in < 5ms."],
                    )
        except Exception as exc:
            logger.debug(f"Semantic Cache check skipped: {exc}")

        # 3. Determine active documents
        active_ids = self.retrieval_pipeline.dense_retriever.list_active_document_ids()
        has_docs = bool(active_ids and len(active_ids) > 0)

        # Build LangChain message history
        from src.agents import MultiAgentGraph
        from langchain_core.messages import HumanMessage, AIMessage

        graph_builder = MultiAgentGraph(
            retrieval_pipeline=self.retrieval_pipeline,
            generator=self.generator,
        )
        compiled_graph = graph_builder.build_graph(active_ids=active_ids if has_docs else [])

        langchain_messages = []
        for m in chat_history_dicts:
            if m.get("role") == "user":
                langchain_messages.append(HumanMessage(content=m.get("content", "")))
            else:
                langchain_messages.append(AIMessage(content=m.get("content", "")))
        langchain_messages.append(HumanMessage(content=question.strip()))

        # Check if current question is an explicit Human-in-the-Loop web search approval
        is_approval = is_approval_message(question)
        pending_query = self._pending_web_sessions.get(conversation_id)

        target_question = question.strip()
        if is_approval and pending_query:
            target_question = pending_query
            self._pending_web_sessions.pop(conversation_id, None)
            logger.info(f"ChatService: Executing pending web search for original question: '{target_question}'")
        elif is_approval and chat_history_dicts:
            for item in reversed(chat_history_dicts):
                if item.get("role") == "user":
                    item_q = item.get("content", "").strip()
                    if not is_approval_message(item_q) and not is_decline_message(item_q):
                        target_question = item_q
                        logger.info(f"ChatService: Detected web search approval. Extracted original question from history: '{target_question}'")
                        break
        elif chat_history_dicts and not is_approval:
            prev_user_qs = [item.get("content", "").strip() for item in chat_history_dicts if item.get("role") == "user"]
            if prev_user_qs:
                last_q = prev_user_qs[-1]
                if len(target_question.split()) <= 7 or any(w in target_question.lower() for w in ["more", "his", "her", "their", "details", "source", "specific", "these", "elaboration"]):
                    target_question = f"{target_question} ({last_q})"
                    logger.info(f"ChatService: Contextualized follow-up query with conversation memory: '{target_question}'")

        initial_state = {
            "messages": langchain_messages,
            "question": target_question,
            "conversation_id": conversation_id,
            "has_uploaded_docs": has_docs,
            "route": "WEB_SEARCH_AGENT" if is_approval else "RETRIEVER_AGENT",
            "rationale": "User approved web search." if is_approval else "",
            "rewritten_query": target_question,
            "out_of_context": False,
            "web_search_approved": is_approval,
            "plan_steps": [],
            "supervisor_critique": "",
            "is_plan_valid": True,
            "planning_attempts": 0,
            "retrieved_chunks": [],
            "web_evidence": [],
            "retrieval_needed": False,
            "retrieval_attempts": 0,
            "suggested_search_query": target_question,
            "draft_answer": "",
            "critic_notes": "",
            "is_answer_valid": True,
            "writer_attempts": 0,
            "execution_trace": ["System: Initialized 5-Agent Swarm Central Memory State with HITL Web Confirmation."],
            "final_response": None,
        }

        logger.info(f"Invoking 5-Agent Swarm LangGraph workflow for session '{conversation_id}'...")
        final_state = compiled_graph.invoke(initial_state)

        rag_response: RAGResponse = final_state["final_response"]
        retrieved_chunks = final_state.get("retrieved_chunks", [])
        web_evidence = final_state.get("web_evidence", [])
        trace = final_state.get("execution_trace", [])
        plan_steps = final_state.get("plan_steps", [])

        # Track pending web search session state if retrieval failed
        if final_state.get("out_of_context") and not is_approval:
            self._pending_web_sessions[conversation_id] = question.strip()
            logger.info(f"ChatService: Registered pending web search session for '{conversation_id}' with query '{question.strip()}'")


        retrieval_result = RetrievalResult(
            original_question=question.strip(),
            rewritten_question=final_state.get("rewritten_query", question.strip()),
            generated_queries=[final_state.get("rewritten_query", question.strip())],
            selected_chunks=retrieved_chunks,
            retrieval_metadata={
                "supervisor_route": final_state.get("route"),
                "rationale": final_state.get("rationale"),
                "plan_steps": plan_steps,
                "web_evidence": web_evidence,
                "trace": trace,
            },
        )
        logger.info(f"5-Agent Swarm workflow execution complete. Trace: {trace}")

        # 5. Save Chat History
        self.memory_manager.add_message(conversation_id=conversation_id, role="user", content=question.strip())
        self.memory_manager.add_message(conversation_id=conversation_id, role="assistant", content=rag_response.answer)
        logger.debug(f"Saved turn to conversation memory: {conversation_id}")

        # 6. Return ChatResponse
        chat_res = ChatResponse(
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

        try:
            from src.memory.semantic_cache import get_semantic_cache
            cache = get_semantic_cache()
            if query_vec:
                cache.put(question.strip(), query_vec, chat_res)
        except Exception:
            pass

        return chat_res

    def chat_stream(
        self,
        question: str,
        conversation_id: str = "default-session",
        top_k: int = 5,
        window_size: int = 4,
    ):
        """Execute chat turn yielding live agent events and final ChatResponse."""
        if not conversation_id or conversation_id == "default-session":
            conversation_id = f"session-{int(time.time() * 1000)}"

        conv = self.memory_manager.get_conversation(conversation_id)
        if not conv:
            conv = self.memory_manager.create_conversation(conversation_id=conversation_id)

        history_msgs = self.memory_manager.get_conversation_history(conversation_id=conversation_id, max_turns=window_size)
        chat_history_dicts = [{"role": msg.role, "content": msg.content} for msg in history_msgs]

        active_ids = []
        if conv and conv.metadata is not None:
            active_ids = conv.metadata.get("active_document_ids", [])
        has_docs = bool(active_ids and isinstance(active_ids, list) and len(active_ids) > 0)

        from src.agents import MultiAgentGraph
        from langchain_core.messages import HumanMessage, AIMessage

        graph_builder = MultiAgentGraph(
            retrieval_pipeline=self.retrieval_pipeline,
            generator=self.generator,
        )
        compiled_graph = graph_builder.build_graph(active_ids=active_ids if has_docs else [])

        langchain_messages = []
        for m in chat_history_dicts:
            if m.get("role") == "user":
                langchain_messages.append(HumanMessage(content=m.get("content", "")))
            else:
                langchain_messages.append(AIMessage(content=m.get("content", "")))
        langchain_messages.append(HumanMessage(content=question.strip()))

        from src.agents.supervisor import is_explicit_approval_message
        is_approval = is_explicit_approval_message(question)

        target_question = question.strip()
        if is_approval and chat_history_dicts:
            for item in reversed(chat_history_dicts):
                if item.get("role") == "user":
                    item_q = item.get("content", "").strip()
                    if not is_explicit_approval_message(item_q):
                        target_question = item_q
                        break
        elif chat_history_dicts and not is_approval:
            prev_user_qs = [item.get("content", "").strip() for item in chat_history_dicts if item.get("role") == "user"]
            if prev_user_qs:
                last_q = prev_user_qs[-1]
                if len(target_question.split()) <= 7 or any(w in target_question.lower() for w in ["more", "his", "her", "their", "details", "source", "specific", "these", "elaboration"]):
                    target_question = f"{target_question} ({last_q})"

        initial_state = {
            "messages": langchain_messages,
            "question": target_question,
            "conversation_id": conversation_id,
            "has_uploaded_docs": has_docs,
            "route": "WEB_SEARCH_AGENT" if is_approval else "RETRIEVER_AGENT",
            "rationale": "User approved web search." if is_approval else "",
            "rewritten_query": target_question,
            "out_of_context": False,
            "web_search_approved": is_approval,
            "plan_steps": [],
            "supervisor_critique": "",
            "is_plan_valid": True,
            "planning_attempts": 0,
            "retrieved_chunks": [],
            "web_evidence": [],
            "retrieval_needed": False,
            "retrieval_attempts": 0,
            "suggested_search_query": target_question,
            "draft_answer": "",
            "critic_notes": "",
            "is_answer_valid": True,
            "writer_attempts": 0,
            "execution_trace": ["System: Initialized 5-Agent Swarm Central Memory State."],
            "final_response": None,
        }

        accumulated_state = dict(initial_state)
        for event in compiled_graph.stream(initial_state):
            for node_name, node_output in event.items():
                if isinstance(node_output, dict):
                    accumulated_state.update(node_output)

                model_name = "Groq Cloud llama-3.1-8b-instant"
                if node_name == "planner":
                    model_name = "Groq Cloud llama-3.3-70b-versatile"
                elif node_name == "supervisor":
                    model_name = "Groq Cloud llama-3.1-8b-instant"
                elif node_name == "retriever_agent":
                    model_name = "Qdrant Hybrid Search (Dense + BM25)"
                elif node_name == "web_search_agent":
                    model_name = "Tavily Live Web Search API"
                elif node_name == "writer_agent":
                    model_name = "Groq Cloud llama-3.1-8b-instant"
                elif node_name == "critic_agent":
                    model_name = "Groq Cloud llama-3.3-70b-versatile"

                agent_info = {
                    "agent": node_name,
                    "model": model_name,
                    "status": "completed",
                    "output": {
                        "plan_steps": node_output.get("plan_steps", []) if isinstance(node_output, dict) else [],
                        "route": node_output.get("route") if isinstance(node_output, dict) else None,
                        "chunks_count": len(node_output.get("retrieved_chunks", [])) if isinstance(node_output, dict) and "retrieved_chunks" in node_output else None,
                        "web_count": len(node_output.get("web_evidence", [])) if isinstance(node_output, dict) and "web_evidence" in node_output else None,
                        "critic_notes": node_output.get("critic_notes") if isinstance(node_output, dict) else None,
                    }
                }
                yield {"agent_event": agent_info}

        rag_response = accumulated_state.get("final_response")
        retrieved_chunks = accumulated_state.get("retrieved_chunks", [])
        web_evidence = accumulated_state.get("web_evidence", [])
        trace = accumulated_state.get("execution_trace", [])
        plan_steps = accumulated_state.get("plan_steps", [])

        if not rag_response:
            from src.models.schemas import RAGResponse
            rag_response = RAGResponse(
                answer=accumulated_state.get("draft_answer", "Response generated."),
                summary="Execution completed.",
                key_points=[],
                sources=[],
                confidence=0.9,
                follow_up_questions=[],
            )

        retrieval_result = RetrievalResult(
            original_question=question.strip(),
            rewritten_question=accumulated_state.get("rewritten_query", question.strip()),
            generated_queries=[accumulated_state.get("rewritten_query", question.strip())],
            selected_chunks=retrieved_chunks,
            retrieval_metadata={
                "supervisor_route": accumulated_state.get("route"),
                "rationale": accumulated_state.get("rationale"),
                "plan_steps": plan_steps,
                "web_evidence": web_evidence,
                "trace": trace,
            },
        )

        try:
            self.memory_manager.add_message(conversation_id=conversation_id, role="user", content=question.strip())
            self.memory_manager.add_message(conversation_id=conversation_id, role="assistant", content=rag_response.answer)
        except Exception as exc:
            logger.warning(f"Failed to record message in history: {exc}")

        chat_res = ChatResponse(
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
        yield {"final_response": chat_res}

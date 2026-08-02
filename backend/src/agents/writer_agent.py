"""
Writer Agent (`src/agents/writer_agent.py`).

Sub-agent strictly responsible for producing rich Markdown responses with:
- Structured Tables
- Clear Bullet Points
- Mermaid Flowchart Diagrams (when applicable)
- Explicit Sources & Citations
- Human-in-the-Loop Web Search Confirmation Prompts for out-of-context queries.
"""

import logging
from typing import Any, Dict, List
from src.agents.state import AgentState
from src.models.schemas import RAGResponse, RetrievalResult
from src.generation.generator import StructuredGenerator

logger = logging.getLogger(__name__)


import time

def writer_agent_node(state: AgentState, generator: StructuredGenerator) -> Dict[str, Any]:
    """Writer Agent Node: Produces rich Markdown output or Human-in-the-Loop confirmation prompts."""
    t_start = time.perf_counter()
    question = state.get("question", "")
    doc_chunks = state.get("retrieved_chunks", [])
    web_evidence = state.get("web_evidence", [])
    messages_history = state.get("messages", [])
    critic_notes = state.get("critic_notes", "")
    attempts = state.get("writer_attempts", 0) + 1
    out_of_context = state.get("out_of_context", False)
    web_search_approved = state.get("web_search_approved", False)

    has_chunks = bool(doc_chunks and len(doc_chunks) > 0)
    has_web = bool(web_evidence and len(web_evidence) > 0)

    logger.info(
        f"[Node: writer_agent_node] [Input: question='{question}', doc_chunks_count={len(doc_chunks)}, "
        f"web_evidence_count={len(web_evidence)}, attempt={attempts}]"
    )

    # 1. HUMAN-IN-THE-LOOP (HITL) CONFIRMATION CHECK
    # Render HITL web search confirmation prompt if retrieval failed (out_of_context) or 0 chunks exist, and web search is not yet approved!
    if (out_of_context or not has_chunks) and not has_web and not web_search_approved:

        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        logger.info(f"[Node: writer_agent_node] [Execution Time: {total_latency_ms:.2f}ms] [Output: HITL Confirmation Prompt]")
        confirmation_answer = (
            "I couldn't find this information in your uploaded documents.\n\n"
            "Would you like me to search the web for this information?\n\n"
            "Reply with:\n"
            "Yes - Search on Web\n"
            "or\n"
            "No - Stay within uploaded documents."
        )
        rag_response = RAGResponse(
            answer=confirmation_answer,
            summary="The requested topic was not found in the uploaded document context. Awaiting user approval to search the web.",
            key_points=["Topic not present in uploaded documents.", "Awaiting user web search confirmation."],
            sources=["Uploaded Document Context (No matches)"],
            confidence=0.5,
            follow_up_questions=["Yes - Search on Web", "No - Stay within uploaded documents"],
        )

        return {
            "draft_answer": confirmation_answer,
            "final_response": rag_response,
            "writer_attempts": attempts,
            "execution_trace": ["Writer Agent: Prompted user for Human-in-the-Loop web search approval."],
        }


    history_dicts = [{"role": m.type, "content": m.content} for m in messages_history]

    # 2. SELECTION OF CONTEXT CHUNKS
    from langchain_core.documents import Document
    combined_chunks = []
    if web_evidence:
        for item in web_evidence:
            web_doc = Document(
                page_content=f"Web Evidence [{item.get('title')}]: {item.get('snippet')}",
                metadata={"source_type": "website", "title": item.get("title"), "source_uri": item.get("url")},
            )
            combined_chunks.append(web_doc)
    else:
        combined_chunks = list(doc_chunks)

    scores = [getattr(c, "score", 0.9) for c in combined_chunks]
    sources = [dict(getattr(c, "metadata", {})) for c in combined_chunks]

    retrieval_result = RetrievalResult(
        original_question=question,
        rewritten_question=state.get("rewritten_query", question),
        generated_queries=[state.get("rewritten_query", question)],
        selected_chunks=combined_chunks,
        relevance_scores=scores,
        source_metadata=sources,
        retrieval_metadata={
            "supervisor_route": state.get("route"),
            "rationale": state.get("rationale"),
            "plan_steps": state.get("plan_steps", []),
            "critic_notes": critic_notes,
            "trace": state.get("execution_trace", []),
        },
    )

    active_generator = generator or StructuredGenerator()

    t_gen_start = time.perf_counter()
    rag_response: RAGResponse = active_generator.generate(
        question=question,
        retrieval_result=retrieval_result,
        chat_history=history_dicts,
    )

    gen_latency_ms = (time.perf_counter() - t_gen_start) * 1000.0

    if rag_response and rag_response.answer:
        rag_response.answer = rag_response.answer.strip()

    # 3. FALLBACK & REFUSAL OVERRIDE CHECK ON GENERATED ANSWER
    answer_text = (rag_response.answer or "").lower() if rag_response else ""
    is_refusal = any(
        phrase in answer_text
        for phrase in [
            "cannot fulfill",
            "no relevant information",
            "does not contain",
            "cannot answer",
            "not present in the uploaded",
            "context is limited to",
            "cannot provide",
            "not include any",
        ]
    )

    if (out_of_context or not combined_chunks or is_refusal) and not web_search_approved and not web_evidence:
        logger.info("[Node: writer_agent_node] Overriding response with HITL Web Search Confirmation Prompt.")
        confirmation_answer = (
            "I couldn't find this information in your uploaded documents.\n\n"
            "Would you like me to search the web for this information?\n\n"
            "Reply with:\n"
            "Yes - Search on Web\n"
            "or\n"
            "No - Stay within uploaded documents."
        )
        rag_response = RAGResponse(
            answer=confirmation_answer,
            summary="The requested topic was not found in the uploaded document context. Awaiting user approval to search the web.",
            key_points=["Topic not present in uploaded documents.", "Awaiting user web search confirmation."],
            sources=["Uploaded Document Context (No matches)"],
            confidence=0.5,
            follow_up_questions=["Yes - Search on Web", "No - Stay within uploaded documents"],
        )


    total_latency_ms = (time.perf_counter() - t_start) * 1000.0
    ans_snippet = rag_response.answer[:80].replace("\n", " ") if rag_response and rag_response.answer else ""
    logger.info(
        f"[Node: writer_agent_node] [Execution Time: {total_latency_ms:.2f}ms] [LLM Generation Latency: {gen_latency_ms:.2f}ms] "
        f"[Output: draft_answer_length={len(rag_response.answer if rag_response else '')}, preview='{ans_snippet}...']"
    )

    return {
        "draft_answer": rag_response.answer,
        "final_response": rag_response,
        "writer_attempts": attempts,
        "execution_trace": [f"Writer Agent (Attempt #{attempts}): Drafted rich Markdown response."],
    }


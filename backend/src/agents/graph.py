"""
LangGraph Multi-Agent Swarm Graph Compiler (`src/agents/graph.py`).

Features Human-in-the-Loop Web Search Confirmation & Self-Correcting RAG (CRAG) loops.
"""

import logging
from typing import Any, List

from langgraph.graph import StateGraph, END, START

from src.agents.state import AgentState
from src.agents.planner import planner_node
from src.agents.supervisor import supervisor_verification_node
from src.agents.retriever_agent import retriever_agent_node
from src.agents.web_search_agent import web_search_agent_node
from src.agents.writer_agent import writer_agent_node
from src.agents.critic_agent import critic_agent_node
from src.generation.generator import StructuredGenerator

logger = logging.getLogger(__name__)


def classify_query_complexity(state: AgentState) -> str:
    """Determine adaptive complexity pathway for execution: SIMPLE, MEDIUM, or COMPLEX."""
    question = state.get("question", "") or ""
    web_approved = state.get("web_search_approved", False)
    
    q_words = question.strip().split()
    is_simple = len(q_words) <= 7 and not any(kw in question.lower() for kw in ["compare", "difference", "versus", "tradeoffs", "analyze", "why", "how does"])
    if is_simple and not web_approved:
        logger.info(f"⚡ Adaptive Router: Simple question detected ('{question[:30]}...'). Pathway: Cache -> Retriever -> Writer.")
        return "SIMPLE"

    is_complex = web_approved or any(kw in question.lower() for kw in ["compare", "vs", "versus", "difference between", "tradeoffs", "multi-part", "all risks"])
    if is_complex:
        logger.info(f"⚡ Adaptive Router: Complex question detected ('{question[:30]}...'). Pathway: Full CRAG Audit.")
        return "COMPLEX"

    logger.info(f"⚡ Adaptive Router: Medium question detected ('{question[:30]}...'). Pathway: Planner -> Retriever -> Writer.")
    return "MEDIUM"


class MultiAgentGraph:
    """Manages compilation and execution of the HITL & Self-Correcting Adaptive 5-Agent Swarm Graph."""

    def __init__(self, retrieval_pipeline: Any = None, generator: Any = None):
        from src.retrieval.pipeline import RetrievalPipeline
        self.retrieval_pipeline = retrieval_pipeline or RetrievalPipeline()
        self.generator = generator or StructuredGenerator()

    def build_graph(self, active_ids: List[str]):
        """Construct and compile the Adaptive 5-Agent Swarm LangGraph workflow.

        Pathways:
        - SIMPLE:  Retriever -> Writer -> END
        - MEDIUM:  Planner -> Supervisor -> Retriever -> Writer -> END
        - COMPLEX: Planner -> Supervisor -> Retriever -> Writer -> Critic -> Web Search -> END

        Args:
            active_ids (List[str]): Active document IDs for retrieval filtering.

        Returns:
            Compiled StateGraph workflow.
        """
        workflow = StateGraph(AgentState)

        # 1. Register Nodes
        workflow.add_node("planner", planner_node)
        workflow.add_node("supervisor", supervisor_verification_node)
        workflow.add_node(
            "retriever_agent",
            lambda state: retriever_agent_node(state, self.retrieval_pipeline, active_ids),
        )
        workflow.add_node("web_search_agent", web_search_agent_node)
        workflow.add_node(
            "writer_agent",
            lambda state: writer_agent_node(state, self.generator),
        )
        workflow.add_node("critic_agent", critic_agent_node)

        # 2. Adaptive Router from START
        def adaptive_start_router(state: AgentState) -> str:
            pathway = classify_query_complexity(state)
            state["complexity_pathway"] = pathway
            if pathway == "SIMPLE" and not state.get("web_search_approved", False):
                return "retriever_agent"
            return "planner"


        workflow.add_conditional_edges(
            START,
            adaptive_start_router,
            {
                "retriever_agent": "retriever_agent",
                "planner": "planner",
                "web_search_agent": "web_search_agent",
            },
        )

        # Supervisor Dynamic Routing Edge
        def supervisor_router(state: AgentState) -> str:
            route = state.get("route", "RETRIEVER_AGENT")
            web_approved = state.get("web_search_approved", False)
            if route == "WEB_SEARCH_AGENT" or web_approved:
                logger.info("Supervisor Router: Web search approved! Routing directly to Web Search Agent.")
                return "web_search_agent"
            return "retriever_agent"

        workflow.add_edge("planner", "supervisor")
        workflow.add_conditional_edges(
            "supervisor",
            supervisor_router,
            {
                "web_search_agent": "web_search_agent",
                "retriever_agent": "retriever_agent",
            },
        )


        # Fan-In Routing from Retriever Agent
        def retriever_fan_in(state: AgentState) -> str:
            out_of_context = state.get("out_of_context", False)
            web_approved = state.get("web_search_approved", False)

            if out_of_context and web_approved:
                logger.info("Retriever: Out-of-context query & web search approved! Routing to Web Search Agent.")
                return "web_search_agent"
            return "writer_agent"

        workflow.add_conditional_edges(
            "retriever_agent",
            retriever_fan_in,
            {
                "web_search_agent": "web_search_agent",
                "writer_agent": "writer_agent",
            },
        )

        workflow.add_edge("web_search_agent", "writer_agent")

        # Writer Agent Adaptive Router
        def writer_adaptive_router(state: AgentState) -> str:
            pathway = state.get("complexity_pathway") or classify_query_complexity(state)
            if pathway == "COMPLEX":
                logger.info("Writer: Complex pathway active. Routing to Critic Agent for factual audit.")
                return "critic_agent"
            logger.info("Writer: Simple/Medium pathway active. Completing workflow turn.")
            return END

        workflow.add_conditional_edges(
            "writer_agent",
            writer_adaptive_router,
            {
                "critic_agent": "critic_agent",
                END: END,
            },
        )

        # Critic Agent Self-Correcting RAG (CRAG) Reflection Loop
        def critic_router(state: AgentState) -> str:
            is_valid = state.get("is_answer_valid", True)
            needs_re_retrieval = state.get("retrieval_needed", False)
            writer_attempts = state.get("writer_attempts", 1)
            retrieval_attempts = state.get("retrieval_attempts", 0)

            if not is_valid and needs_re_retrieval and retrieval_attempts < 3:
                logger.info(f"SELF-CORRECTING RAG: Critic requested re-retrieval (Attempt #{retrieval_attempts + 1}).")
                state["retrieval_attempts"] = retrieval_attempts + 1
                state["rewritten_query"] = state.get("suggested_search_query", state.get("question"))
                route = state.get("route", "RETRIEVER_AGENT")
                return "web_search_agent" if route == "WEB_SEARCH_AGENT" else "retriever_agent"

            if not is_valid and writer_attempts < 1:
                logger.info(f"Critic Agent requested draft refinement (Attempt #{writer_attempts}). Routing to Writer Agent.")
                return "writer_agent"

            return END

        workflow.add_conditional_edges(
            "critic_agent",
            critic_router,
            {
                "retriever_agent": "retriever_agent",
                "web_search_agent": "web_search_agent",
                "writer_agent": "writer_agent",
                END: END,
            },
        )

        return workflow.compile()



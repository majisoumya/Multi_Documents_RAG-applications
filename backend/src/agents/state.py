"""
Central State Memory Definition with Reducers (`src/agents/state.py`).

Provides shared memory accessible and mutable across all Swarm sub-agents.
Includes fields for Human-in-the-Loop (HITL) Web Search Confirmation.
"""

import operator
from typing import Annotated, Any, Dict, List, Optional, Sequence, TypedDict
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.models.schemas import RAGResponse


class AgentState(TypedDict):
    """Central Memory State for the 5-Agent LangGraph Swarm with HITL Web Confirmation."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    conversation_id: str
    has_uploaded_docs: bool
    route: str  # "RETRIEVER_AGENT", "WEB_SEARCH_AGENT", "HYBRID_AGENT", or "GENERAL_KNOWLEDGE"
    rationale: str
    rewritten_query: str
    
    # Human-in-the-Loop Web Search Confirmation State
    out_of_context: bool
    web_search_approved: bool

    # Planner & Supervisor State
    plan_steps: Annotated[List[str], operator.add]
    supervisor_critique: str
    is_plan_valid: bool
    planning_attempts: int

    # Evidence Memory (Documents & Web)
    retrieved_chunks: Annotated[List[Any], operator.add]
    web_evidence: Annotated[List[Dict[str, Any]], operator.add]

    # Self-Correcting RAG (CRAG) State
    retrieval_needed: bool
    retrieval_attempts: int
    suggested_search_query: str

    # Writer & Critic Reflection Loop State
    draft_answer: str
    critic_notes: str
    is_answer_valid: bool
    writer_attempts: int

    # Audit & Execution Traces
    execution_trace: Annotated[List[str], operator.add]
    final_response: Optional[RAGResponse]


class RouteDecision(BaseModel):
    """Pydantic model for Supervisor Routing decision."""
    route: str = Field(
        description="Selected sub-agent target: 'RETRIEVER_AGENT', 'WEB_SEARCH_AGENT', 'HYBRID_AGENT', or 'GENERAL_KNOWLEDGE'"
    )
    rationale: str = Field(
        description="Short step-by-step reasoning explaining why this route was selected."
    )
    rewritten_query: str = Field(
        description="Cleaned, standalone query optimized for execution."
    )

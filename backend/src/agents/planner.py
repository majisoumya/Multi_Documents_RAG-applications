"""
Planner Agent (`src/agents/planner.py`).

Decomposes complex user queries into structured sequences of micro-tasks.
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional
from langchain_core.messages import HumanMessage, SystemMessage

from src.config.settings import get_llm_client
from src.agents.state import AgentState

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are an Expert AI Task Planner Agent.
Your job is to receive a user's question and break it down into a clear, chronological sequence of small, highly specific micro-tasks.

Guidelines:
1. Each sub-task must be a small, actionable step (e.g. "Identify user key terms", "Retrieve context from documents", "Synthesize final answer").
2. Keep the plan concise (between 2 to 5 steps).
3. If critique notes from a supervisor are provided, you MUST modify your plan to address the supervisor's feedback!

Respond strictly in valid JSON matching this schema:
{
  "plan_steps": ["Step 1 description", "Step 2 description", "Step 3 description"],
  "rewritten_query": "Standalone, cleaned version of the user query."
}
Do not include markdown wrappers or commentary outside the raw JSON object.
"""


import time
from src.utils.json_utils import parse_json_llm_response, extract_token_usage

def planner_node(state: AgentState, llm: Optional[Any] = None) -> Dict[str, Any]:
    """Planner Agent Node: Decomposes the query into micro-tasks."""
    t_start = time.perf_counter()
    if llm is None:
        from src.config.settings import get_groq_smart_llm
        llm = get_groq_smart_llm()

    question = state.get("question", "")
    critique = state.get("supervisor_critique", "")
    attempts = state.get("planning_attempts", 0) + 1

    critique_context = f"\nSupervisor Critique from previous attempt: {critique}" if critique else ""
    user_content = f"User Question: {question}{critique_context}"

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ]

    logger.info(
        f"[Node: planner_node] [Input: question='{question}', critique='{critique}', attempt={attempts}]"
    )

    try:
        t_llm_start = time.perf_counter()
        response = llm.invoke(messages)
        llm_latency_ms = (time.perf_counter() - t_llm_start) * 1000.0

        token_usage = extract_token_usage(response)
        parsed = parse_json_llm_response(response)

        steps = parsed.get("plan_steps", [f"Execute user request: {question}"])
        rewritten_query = parsed.get("rewritten_query", question)

        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        logger.info(
            f"[Node: planner_node] [Execution Time: {total_latency_ms:.2f}ms] [LLM Latency: {llm_latency_ms:.2f}ms] "
            f"[Token Usage: {token_usage}] [Output: plan_steps_count={len(steps)}, rewritten_query='{rewritten_query}']"
        )
        return {
            "plan_steps": steps,
            "rewritten_query": rewritten_query,
            "planning_attempts": attempts,
            "execution_trace": [f"Planner Agent (Attempt #{attempts}): Generated {len(steps)}-step execution plan."],
        }
    except Exception as exc:
        total_latency_ms = (time.perf_counter() - t_start) * 1000.0
        logger.warning(
            f"[Node: planner_node] [Execution Time: {total_latency_ms:.2f}ms] [Error: {exc}] Fallback 1-step plan created."
        )
        return {
            "plan_steps": [f"Direct execution of: {question}"],
            "rewritten_query": question,
            "planning_attempts": attempts,
            "execution_trace": [f"Planner Agent: Fallback 1-step plan created due to parse error."],
        }



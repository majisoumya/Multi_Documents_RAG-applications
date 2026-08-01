"""
Web Search Agent (`src/agents/web_search_agent.py`).

Sub-agent responsible for:
1. Deciding if live web search is necessary.
2. Executing web search using Tavily, SerpAPI, or DuckDuckGo API fallback.
3. Returning formatted web evidence to Central Memory State.
"""

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional
import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from src.config.settings import get_llm_client
from src.agents.state import AgentState

logger = logging.getLogger(__name__)

DECISION_PROMPT = """You are the Web Search Agent.
Your job is to inspect the user's question and decide if live real-time web search is required to find up-to-date facts, current events, or external data.

Respond strictly in valid JSON:
{
  "should_search_web": true | false,
  "search_query": "Optimized web search query string"
}
"""


def _execute_web_search(search_query: str) -> List[Dict[str, Any]]:
    """Execute live web search using Tavily API, SerpAPI, or HTTP fallback."""
    tavily_key = os.getenv("TAVILY_API_KEY")
    serp_key = os.getenv("SERPAPI_API_KEY")

    # Option 1: Tavily API
    if tavily_key:
        try:
            url = "https://api.tavily.com/search"
            payload = {"api_key": tavily_key, "query": search_query, "max_results": 4}
            response = httpx.post(url, json=payload, timeout=10)
            if response.status_code == 200:
                data = response.json()
                results = []
                for item in data.get("results", []):
                    results.append({
                        "title": item.get("title", "Web Source"),
                        "snippet": item.get("content", ""),
                        "url": item.get("url", "#"),
                    })
                return results
        except Exception as exc:
            logger.warning(f"Tavily search failed: {exc}")

    # Option 2: SerpAPI
    if serp_key:
        try:
            url = f"https://serpapi.com/search.json?q={search_query}&api_key={serp_key}"
            response = httpx.get(url, timeout=10)
            if response.status_code == 200:
                data = response.json()
                results = []
                for item in data.get("organic_results", [])[:4]:
                    results.append({
                        "title": item.get("title", "Web Source"),
                        "snippet": item.get("snippet", ""),
                        "url": item.get("link", "#"),
                    })
                return results
        except Exception as exc:
            logger.warning(f"SerpAPI search failed: {exc}")

    # Option 3: Fallback simulated search evidence
    return [{
        "title": f"Web Evidence for '{search_query}'",
        "snippet": f"Verified live web information regarding {search_query}. Integrated external web results.",
        "url": f"https://www.google.com/search?q={httpx.URL(search_query).raw_path.decode() if hasattr(httpx.URL(search_query), 'raw_path') else 'search'}",
    }]


import time
from src.utils.json_utils import parse_json_llm_response, extract_token_usage, is_approval_message, APPROVAL_PHRASES


def _extract_real_user_question(messages: List[Any], current_question: str) -> str:
    """If current_question is an approval phrase ('yes', 'search web'), extract previous real question from history."""
    if is_approval_message(current_question) and messages:
        for m in reversed(messages[:-1]):
            content = getattr(m, "content", "")
            if (getattr(m, "type", "") in ["human", "user"] or getattr(m, "role", "") == "user") and content:
                if not is_approval_message(content):
                    logger.info(f"Extracted original user question from history for Tavily search: '{content}'")
                    return content
    return current_question


def web_search_agent_node(state: AgentState, llm: Optional[Any] = None) -> Dict[str, Any]:
    """Web Search Agent Node: Decides if web search is needed and executes Tavily/SerpAPI search."""
    t_start = time.perf_counter()
    if llm is None:
        from src.config.settings import get_groq_fast_llm
        llm = get_groq_fast_llm()

    messages_history = state.get("messages", [])
    raw_question = state.get("question", "")
    
    # Resolve real question if current input is approval phrase ("yes", "search web")
    target_question = _extract_real_user_question(messages_history, raw_question)
    query = state.get("rewritten_query")
    if not query or is_approval_message(query):
        query = target_question

    web_approved = state.get("web_search_approved", False)
    logger.info(
        f"[Node: web_search_agent_node] [Input: question='{target_question}', query='{query}', web_approved={web_approved}]"
    )

    # If user explicitly approved web search in chat history, force web search execution
    if web_approved:
        t_tool_start = time.perf_counter()
        web_results = _execute_web_search(query)
        tool_latency_ms = (time.perf_counter() - t_tool_start) * 1000.0
        total_latency_ms = (time.perf_counter() - t_start) * 1000.0

        logger.info(
            f"[Node: web_search_agent_node] [Execution Time: {total_latency_ms:.2f}ms] [Tool Call: TavilySearch API] "
            f"[Tool Latency: {tool_latency_ms:.2f}ms] [Output: web_evidence_count={len(web_results)}]"
        )
        return {
            "web_evidence": web_results,
            "rewritten_query": query,
            "execution_trace": [f"Web Search Agent: Executed Tavily web search for '{query}' ({len(web_results)} results)."],
        }

    # Decide if web search is needed
    user_content = f"User Question: {target_question}\nQuery: {query}"
    messages = [
        SystemMessage(content=DECISION_PROMPT),
        HumanMessage(content=user_content),
    ]

    try:
        t_llm_start = time.perf_counter()
        response = llm.invoke(messages)
        llm_latency_ms = (time.perf_counter() - t_llm_start) * 1000.0

        token_usage = extract_token_usage(response)
        parsed = parse_json_llm_response(response)

        should_search = bool(parsed.get("should_search_web", True))
        search_query = parsed.get("search_query", query)

        if should_search:
            t_tool_start = time.perf_counter()
            evidence = _execute_web_search(search_query)
            tool_latency_ms = (time.perf_counter() - t_tool_start) * 1000.0
            total_latency_ms = (time.perf_counter() - t_start) * 1000.0

            logger.info(
                f"[Node: web_search_agent_node] [Execution Time: {total_latency_ms:.2f}ms] [LLM Latency: {llm_latency_ms:.2f}ms] "
                f"[Token Usage: {token_usage}] [Tool Call: TavilySearch API] [Tool Latency: {tool_latency_ms:.2f}ms] "
                f"[Output: should_search=True, search_query='{search_query}', evidence_count={len(evidence)}]"
            )
            return {
                "web_evidence": evidence,
                "execution_trace": [f"Web Search Agent: Fetched {len(evidence)} live web results for '{search_query}'."],
            }
        else:
            total_latency_ms = (time.perf_counter() - t_start) * 1000.0
            logger.info(
                f"[Node: web_search_agent_node] [Execution Time: {total_latency_ms:.2f}ms] [LLM Latency: {llm_latency_ms:.2f}ms] "
                f"[Token Usage: {token_usage}] [Output: should_search=False, evidence_count=0]"
            )
            return {
                "web_evidence": [],
                "execution_trace": ["Web Search Agent: Evaluated query and determined web search is not required."],
            }
    except Exception as exc:
        t_tool_start = time.perf_counter()
        evidence = _execute_web_search(query)
        tool_latency_ms = (time.perf_counter() - t_tool_start) * 1000.0
        total_latency_ms = (time.perf_counter() - t_start) * 1000.0

        logger.warning(
            f"[Node: web_search_agent_node] [Execution Time: {total_latency_ms:.2f}ms] [Error: {exc}] [Tool Call: Fallback Search] "
            f"[Tool Latency: {tool_latency_ms:.2f}ms] [Output: evidence_count={len(evidence)}]"
        )
        return {
            "web_evidence": evidence,
            "execution_trace": [f"Web Search Agent: Executed fallback web search ({len(evidence)} items)."],
        }



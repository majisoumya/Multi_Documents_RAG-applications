# 🐝 Masterclass: Modular 5-Agent Swarm System in LangGraph

Welcome to the ultimate educational guide for the **5-Agent Swarm System** in OmniDoc AI! 

This guide explains how your modular multi-agent graph organizes individual agents into separate files, wires them into a single main state graph, and uses reflection loops to guarantee high accuracy, zero hallucinations, and beautiful markdown outputs.

---

## 🏗️ 1. Modular Directory Structure

Instead of bundling all agent logic into a single monolithic script, every agent lives in its own dedicated Python file inside `backend/src/agents/`:

```text
backend/src/agents/
├── __init__.py           # Clean module exports
├── state.py              # Central Memory AgentState & Reducers
├── planner.py            # 1. Planner Agent Node
├── supervisor.py         # 2. Supervisor Agent Verification Node
├── retriever_agent.py    # 3. Retriever Agent Node (Hybrid + RRF + Re-ranking)
├── web_search_agent.py   # 4. Web Search Agent Node (Tavily/DuckDuckGo)
├── writer_agent.py       # 5. Writer Agent Node (Rich Markdown, Tables, Diagrams)
├── critic_agent.py       # 6. Critic Agent Node (Hallucination Audit & Reflection)
└── graph.py              # Main MultiAgentGraph State Machine Compiler
```

---

## 🤖 2. The 5 Specialized Sub-Agents

### Agent 1: `PlannerAgent` (`planner.py`)
- **Responsibility:** Decomposes complex user queries into a chronological sequence of actionable micro-tasks (`plan_steps`).
- **Input:** User Question + Chat History.
- **Output:** `plan_steps` array.

### Agent 2: `SupervisorAgent` (`supervisor.py`)
- **Responsibility:** Inspects and verifies the proposed plan. Routes the task to the right search sub-agents (`RETRIEVER_AGENT`, `WEB_SEARCH_AGENT`, `HYBRID_AGENT`, or `GENERAL_KNOWLEDGE`).
- **Cyclic Feedback Loop:** If the plan is incomplete, it sends critique notes back to the `PlannerAgent` for revision.

### Agent 3: `RetrieverAgent` (`retriever_agent.py`)
- **Responsibility:** **Only** handles document retrieval. Executes:
  1. Dense Vector Similarity Search (Qdrant)
  2. Sparse BM25 Keyword Search
  3. Reciprocal Rank Fusion (RRF)
  4. BAAI Cross-Encoder Re-ranking
- **Output:** Appends verified document chunks to `retrieved_chunks` in Central Memory.

### Agent 4: `WebSearchAgent` (`web_search_agent.py`)
- **Responsibility:** Decides if live web search is required. Fetches live web evidence using Tavily API, SerpAPI, or DuckDuckGo.
- **Output:** Appends web results to `web_evidence` in Central Memory.

### Agent 5: `WriterAgent` (`writer_agent.py`)
- **Responsibility:** Reads accumulated document and web context from Central Memory. Synthesizes the answer into beautiful Markdown with:
  - Structured Tables
  - Bullet Points
  - Mermaid Flowcharts
  - Explicit Sources & Citations

### Agent 6: `CriticAgent` (`critic_agent.py`)
- **Responsibility:** Audits the Writer's draft for:
  - Hallucinations
  - Unsupported claims
  - Contradictions
  - Missing citations
- **Cyclic Reflection Loop:** If the draft is flawed, it rejects the answer and sends state back to `WriterAgent` to fix it!

---

## 🕸️ 3. How the Swarm Graph Wires Together (`graph.py`)

In `backend/src/agents/graph.py`, all agents are imported from their separate files and compiled into a single LangGraph `StateGraph`:

```python
workflow = StateGraph(AgentState)

# 1. Add Modular Nodes
workflow.add_node("planner", planner_node)
workflow.add_node("supervisor", supervisor_verification_node)
workflow.add_node("retriever_agent", retriever_agent_node)
workflow.add_node("web_search_agent", web_search_agent_node)
workflow.add_node("writer_agent", writer_agent_node)
workflow.add_node("critic_agent", critic_agent_node)

# 2. Wire Swarm Execution Pipeline
workflow.add_edge(START, "planner")
workflow.add_edge("planner", "supervisor")

# Supervisor Routing
workflow.add_conditional_edges("supervisor", supervisor_router, {...})

# Search -> Writer Pipeline
workflow.add_edge("retriever_agent", "web_search_agent")
workflow.add_edge("web_search_agent", "writer_agent")
workflow.add_edge("writer_agent", "critic_agent")

# Critic Audit Reflection Loop
workflow.add_conditional_edges("critic_agent", critic_router, {
    "writer_agent": "writer_agent", # RE-WRITE LOOP
    END: END
})
```

---

## 🎓 Summary of Swarm Flow

$$\text{User Query} \longrightarrow \text{Planner} \longleftrightarrow \text{Supervisor} \longrightarrow \begin{cases} \text{Retriever Agent} \\ \text{Web Search Agent} \end{cases} \longrightarrow \text{Writer Agent} \longleftrightarrow \text{Critic Agent} \longrightarrow \text{Final Output}$$

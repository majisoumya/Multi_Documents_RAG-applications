# 📝 Masterclass: Planner Agent & Supervisor Reflection Loop in LangGraph

Welcome to the educational guide for the **Planner Agent** and **Supervisor Reflection Loop** in OmniDoc AI! 

This guide explains how your system breaks down complex queries into small micro-tasks, and how a **Cyclic Feedback Loop** enables the Supervisor Agent to inspect, critique, and request plan revisions.

---

## 🎯 What is a Plan-and-Solve Architecture?

In standard single-turn LLM pipelines, when a user asks a complex multi-step question (e.g. *"Summarize section 2, extract key metrics, and compare with industry standards"*), the LLM attempts to answer everything at once in a single prompt. This leads to missed details, incomplete reasoning, and hallucinations.

With the **Planner Agent**, the system adopts a **Plan-and-Solve** approach:
1. **`PlannerAgent`**: Receives the user question and breaks it down into a chronological sequence of micro-tasks.
2. **`SupervisorAgent` (Verification)**: Inspects the plan to make sure it covers all aspects of the user request.
3. **Cyclic Reflection Loop**: If the plan is incomplete or invalid, the Supervisor sends critique feedback back to the Planner for re-planning!

---

## 🔄 The Cyclic Feedback Loop (Graph State Machine)

```
                            ┌───────────────────────────┐
                            │    User Question Input    │
                            └─────────────┬─────────────┘
                                          │
                                          ▼
                            ┌───────────────────────────┐
                            │       PlannerAgent        │
                            │   (Micro-Task Decomposition)│
                            └─────────────┬─────────────┘
                                          │
                                          ▼
                            ┌───────────────────────────┐
                            │  Supervisor Verification  │
                            │        & Critique         │
                            └─────────────┬─────────────┘
                                          │
                    ┌─────────────────────┴─────────────────────┐
                    │                                           │
         ❌ Plan Invalid & Attempts < 3                ✅ Plan Valid
                    │                                           │
                    ▼                                           ▼
       ┌─────────────────────────┐               ┌───────────────────────────┐
       │ Route back to Planner   │               │ Route to Sub-Agents       │
       │ (with Critique Notes)   │               │ (RAG / General Knowledge) │
       └─────────────────────────┘               └───────────────────────────┘
```

---

## 🛠️ Code Breakdown

### 1. The Planner Node (`planner_node`)
The Planner Node parses the user prompt into a structured JSON array of micro-tasks:

```json
{
  "plan_steps": [
    "Step 1: Identify key terms in user query",
    "Step 2: Retrieve section 2 context from document",
    "Step 3: Extract financial metrics and compute totals",
    "Step 4: Synthesize structured comparison"
  ],
  "rewritten_query": "Summarize section 2 financial metrics"
}
```

### 2. The Supervisor Verification Node (`supervisor_verification_node`)
The Supervisor checks the plan steps and returns a validation payload:

```json
{
  "is_plan_valid": true,
  "critique_notes": "Plan covers all user requirements.",
  "route": "RAG_RETRIEVAL",
  "rationale": "Document search required for section 2."
}
```

### 3. The Cyclic Conditional Edge (`supervisor_decision_edge`)
In **[backend/src/agents/supervisor.py](file:///d:/coding%20world/projects/RAG_applications/backend/src/agents/supervisor.py)**, we wire a cyclic edge:

```python
def supervisor_decision_edge(state: AgentState) -> str:
    is_valid = state.get("is_plan_valid", True)
    attempts = state.get("planning_attempts", 1)

    # Cyclic Reflection Loop: If plan is invalid and under max attempts, route back to planner!
    if not is_valid and attempts < 3:
        return "replan" # Routes back to 'planner' node!

    route = state.get("route", "GENERAL_KNOWLEDGE")
    if route == "RAG_RETRIEVAL":
        return "rag_agent"
    return "general_agent"

workflow.add_conditional_edges(
    "supervisor",
    supervisor_decision_edge,
    {
        "replan": "planner", # CYCLIC EDGE!
        "rag_agent": "rag_agent",
        "general_agent": "general_agent",
    }
)
```

---

## 🎓 Key Takeaways

| Feature | Description |
| :--- | :--- |
| **Micro-Task Planning** | Decomposes heavy prompts into small, manageable execution steps. |
| **Agent Reflection** | The Supervisor acts as a critic, ensuring high quality before execution. |
| **Cyclic State Graph** | LangGraph allows edges to loop backwards (`replan` $\rightarrow$ `planner`), enabling self-correcting AI agent loops! |

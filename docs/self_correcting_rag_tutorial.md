# 🔁 Masterclass: Self-Correcting RAG (CRAG) in LangGraph

Welcome to the educational guide for **Self-Correcting RAG (Corrective RAG / CRAG)** in OmniDoc AI!

This guide explains how your Multi-Agent state machine detects when retrieval context is poor or missing, expands the search query, and routes **all the way back to search agents** to re-retrieve evidence before re-generating.

---

## 🎯 What is Self-Correcting RAG (CRAG)?

Standard RAG systems follow a one-way path:
$$\text{Retrieve} \longrightarrow \text{Generate} \longrightarrow \text{Output}$$

If the initial retrieval step returned bad, incomplete, or missing facts, the LLM is forced to either hallucinate or give a poor answer.

With **Self-Correcting RAG (CRAG)**, the system gains **Self-Correction & Reflection Capabilities**:
1. **Retrieve:** Document/Web agents fetch context chunks.
2. **Generate:** Writer Agent drafts an answer.
3. **Audit:** Critic Agent inspects the draft against the retrieved context.
4. **Self-Correction Decision:**
   - ❌ **If evidence is poor/missing:** The Critic Agent suggests an expanded query string and routes **BACK TO RETRIEVAL**!
   - 🔄 **Re-Retrieve & Re-Generate:** Search agents execute the expanded query, and the Writer Agent drafts a new response using the fresh evidence.
   - ✅ **If evidence is valid:** Output final answer (`END`).

---

## ⚙️ State Machine Graph Architecture

```
                               ┌───────────────────────────┐
                               │       Planner Agent       │
                               └─────────────┬─────────────┘
                                             │
                                             ▼
                               ┌───────────────────────────┐
                               │      Supervisor Agent     │
                               └─────────────┬─────────────┘
                                             │
                                             ▼
                               ┌───────────────────────────┐
                    ┌─────────►│  Retriever / Web Agents   │
                    │          │  (Hybrid + RRF + Rerank)  │
                    │          └─────────────┬─────────────┘
                    │                        │
                    │                        ▼
                    │          ┌───────────────────────────┐
                    │          │       Writer Agent        │
                    │          │   (Rich Markdown Draft)   │
                    │          └─────────────┬─────────────┘
                    │                        │
                    │                        ▼
                    │          ┌───────────────────────────┐
                    │          │       Critic Agent        │
                    │          │     (Fact & Audit)        │
                    │          └─────────────┬─────────────┘
                    │                        │
  ❌ Re-Retrieve    │                        │
(Insufficient Context)                       │
  `retrieval_needed=True`                    │  ✅ Answer Approved
                    └────────────────────────┼────────────────────────┐
                                             │                        │
                                             ▼                        ▼
                                     ┌──────────────┐          ┌──────────────┐
                                     │ Writer Loop  │          │     END      │
                                     └──────────────┘          └──────────────┘
```

---

## 🛠️ Code Breakdown

In **[backend/src/agents/graph.py](file:///d:/coding%20world/projects/RAG_applications/backend/src/agents/graph.py)**, the Self-Correcting RAG conditional edge is implemented as follows:

```python
def critic_router(state: AgentState) -> str:
    is_valid = state.get("is_answer_valid", True)
    needs_re_retrieval = state.get("retrieval_needed", False)
    retrieval_attempts = state.get("retrieval_attempts", 0)
    writer_attempts = state.get("writer_attempts", 1)

    # 1. SELF-CORRECTING RAG (CRAG) LOOP
    # If Critic detects poor/missing context, route ALL THE WAY BACK to search agents!
    if not is_valid and needs_re_retrieval and retrieval_attempts < 3:
        state["retrieval_attempts"] = retrieval_attempts + 1
        state["rewritten_query"] = state.get("suggested_search_query", state.get("question"))
        route = state.get("route", "RETRIEVER_AGENT")
        return "web_search_agent" if route == "WEB_SEARCH_AGENT" else "retriever_agent"

    # 2. Standard Re-Draft Loop (Writer Agent)
    if not is_valid and writer_attempts < 3:
        return "writer_agent"

    return END
```

---

## 🎓 Why Almost Nobody Builds This (And Why It Gives You an Edge)

Most developers stop at basic RAG because multi-node cyclic loops require a robust state machine. By implementing **Self-Correcting RAG with LangGraph**, your application:
- Eliminates "I don't know" answers when query expansion could find the answer.
- Prevents hallucinations caused by irrelevant context.
- Automatically improves search queries on-the-fly without requiring the user to re-phrase their question!

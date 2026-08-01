# 🧠 Masterclass: Understanding the Supervisor Agent Architecture

Welcome to the educational guide for the **Supervisor Agent** in OmniDoc AI! This document explains how your new Supervisor Agent works under the hood, how it makes routing decisions, and why it is a critical component of Multi-Agent systems.

---

## 🎯 What is a Supervisor Agent?

In standard RAG applications, every single user input triggers a vector database search, even if the user just says *"Hello"* or asks *"Write a Python script for binary search"*. This wastes database resources, adds latency, and increases LLM API costs.

The **Supervisor Agent** acts as an intelligent traffic controller at the entrance of your backend:
1. It inspects the incoming user prompt and recent chat history.
2. It determines the user's intent.
3. It routes the prompt to the most efficient **sub-execution route** (`RAG_RETRIEVAL`, `GENERAL_KNOWLEDGE`, or `MULTI_STEP`).
4. It combines and returns the output along with audit metadata explaining *why* it chose that route.

---

## ⚙️ How the Supervisor Agent Works (Step-by-Step)

```
                            ┌───────────────────────────┐
                            │    User Question Input    │
                            └─────────────┬─────────────┘
                                          │
                                          ▼
                            ┌───────────────────────────┐
                            │      SupervisorAgent      │
                            │   (Intent Classification) │
                            └─────────────┬─────────────┘
                                          │
                  ┌───────────────────────┼───────────────────────┐
                  │                       │                       │
                  ▼                       ▼                       ▼
      ┌───────────────────────┐ ┌───────────────────┐ ┌───────────────────────┐
      │     GENERAL_KNOWLEDGE │ │   RAG_RETRIEVAL   │ │      MULTI_STEP       │
      │  (Skip Vector Search) │ │ (Qdrant + Rerank) │ │ (Hybrid RAG + Synth)  │
      └───────────┬───────────┘ └─────────┬─────────┘ └───────────┬───────────┘
                  │                       │                       │
                  └───────────────────────┼───────────────────────┘
                                          ▼
                            ┌───────────────────────────┐
                            │   Structured Response &   │
                            │   Supervisor Audit Metadata│
                            └───────────────────────────┘
```

### 1. Intent Classification Prompting
The Supervisor Agent leverages structured LLM prompting (`SUPERVISOR_SYSTEM_PROMPT` in `src/agents/supervisor.py`). It demands a strict JSON schema:

```json
{
  "route": "GENERAL_KNOWLEDGE",
  "rationale": "The user is asking for a Python sorting function, which does not require document retrieval.",
  "rewritten_query": "Write a Python function to sort a list of numbers."
}
```

### 2. Execution Routes
- **`GENERAL_KNOWLEDGE` Route:**
  If the user asks a general question, greeting, or coding prompt, the Supervisor skips Qdrant vector retrieval completely. It invokes the generator directly, cutting down response latency significantly!
  
- **`RAG_RETRIEVAL` Route:**
  If the user asks a question about their uploaded files, the Supervisor forwards the cleaned query to your existing **Hybrid Search (Dense + Sparse) + Cross-Encoder Re-ranker** pipeline.

- **`MULTI_STEP` Route:**
  If the user asks a complex multi-part question, the Supervisor orchestrates context retrieval and multi-step reasoning.

---

## 🛠️ Code Breakdown

### Key Files:
1. **[backend/src/agents/supervisor.py](file:///d:/coding%20world/projects/RAG_applications/backend/src/agents/supervisor.py)**
   Contains `SupervisorAgent` and `RouteDecision`. Handles LLM classification and fallback routing.
2. **[backend/src/orchestrator/chat_service.py](file:///d:/coding%20world/projects/RAG_applications/backend/src/orchestrator/chat_service.py)**
   Integrates `self.supervisor.route_query(...)` into the chat pipeline before retrieval.

---

## 🧪 Try It Yourself!

You can test the Supervisor Agent by asking two different types of questions:
1. **General Query:** Type *"Hi! Can you write a simple JavaScript function to reverse a string?"*
   - *Check logs:* You will see `Supervisor Agent decision: GENERAL_KNOWLEDGE`. Qdrant vector search is skipped!
2. **Document Query:** Upload a file and ask *"What is the main summary of this document?"*
   - *Check logs:* You will see `Supervisor Agent decision: RAG_RETRIEVAL`. Full hybrid retrieval and re-ranking is executed!

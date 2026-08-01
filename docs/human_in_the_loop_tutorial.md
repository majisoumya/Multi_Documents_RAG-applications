# 🙋 Masterclass: Human-in-the-Loop Web Search Confirmation

Welcome to the educational guide for **Human-in-the-Loop (HITL) Web Search Confirmation** in OmniDoc AI!

This guide explains how your system prevents hallucination and unauthorized web searching when a user asks a question that is **out-of-context** relative to their uploaded document.

---

## 🎯 What is Human-in-the-Loop Web Search Confirmation?

In standard RAG applications, if a user uploads a document about *Accounting Rules* and asks *"What is Quantum Computing?"*, standard systems either:
1. Try to answer using the accounting document and hallucinate completely.
2. Silently search the web without informing the user.

With **Human-in-the-Loop (HITL) Web Search Confirmation**:
1. The **`RetrieverAgent`** detects that 0 document chunks match the query. It flags `out_of_context = True`.
2. The **`SupervisorAgent`** checks if the user has previously replied with approval keywords (`"Yes"`, `"Search the web"`, `"Sure"`, `"Go ahead"`).
3. **If NOT approved yet:** The **`WriterAgent`** outputs a polite confirmation prompt:
   > *"The answer to your question was not found in your uploaded document context. Would you like me to search the web to find this information for you?"*
4. **If APPROVED by the user:** The state machine routes directly to the **`WebSearchAgent`**, fetches live web results, and outputs a full cited Markdown response!

---

## ⚙️ State Machine Graph Architecture

```
                               ┌───────────────────────────┐
                               │       User Question       │
                               │   (Document Uploaded)     │
                               └─────────────┬─────────────┘
                                             │
                                             ▼
                               ┌───────────────────────────┐
                               │      Retriever Agent      │
                               └─────────────┬─────────────┘
                                             │
                                   Out of Context (0 Chunks)?
                                     ├── NO  ──► Synthesize Document Answer
                                     │
                                     └── YES ──► Check User Approval
                                                  │
               ┌──────────────────────────────────┴──────────────────────────────────┐
               │                                                                    │
    ❌ User Has NOT Approved                                              ✅ User Approved
               │                                                                    │
               ▼                                                                    ▼
┌─────────────────────────────┐                                      ┌─────────────────────────────┐
│       Writer Agent          │                                      │      Web Search Agent       │
│  (Outputs HITL Prompt:      │                                      │   (Fetches Live Evidence)   │
│ "Would you like me to search│                                      └──────────────┬──────────────┘
│       the web?")            │                                                     │
└─────────────────────────────┘                                                     ▼
                                                                     ┌─────────────────────────────┐
                                                                     │        Writer Agent         │
                                                                     │ (Renders Rich Cited Answer) │
                                                                     └─────────────────────────────┘
```

---

## 🛠️ Code Breakdown

### 1. Out-of-Context Detection (`retriever_agent.py`)
```python
if not chunks or max(scores) < 0.35:
    out_of_context = True
```

### 2. User Approval Detection (`supervisor.py`)
```python
APPROVAL_KEYWORDS = ["yes", "sure", "search web", "go ahead", "do it", "please search"]
if any(k in question.lower() for k in APPROVAL_KEYWORDS):
    user_approved = True
```

### 3. Conditional Graph Routing (`graph.py`)
```python
def retriever_router(state: AgentState) -> str:
    if state["out_of_context"] and state["web_search_approved"]:
        return "web_search_agent" # EXECUTE WEB SEARCH
    elif state["out_of_context"] and not state["web_search_approved"]:
        return "writer_agent"     # RENDER HITL CONFIRMATION PROMPT
    else:
        return "writer_agent"
```

---

## 🎓 Summary

Human-in-the-Loop Web Search Confirmation makes your application feel intelligent, polite, and trustworthy. Users appreciate knowing **where** their data is coming from before internet searches are executed!

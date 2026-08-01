# 🕸️ Masterclass: LangGraph Multi-Agent Architecture with Central Memory & Reducers

Welcome to the comprehensive educational guide for the **LangGraph Multi-Agent Engine** in OmniDoc AI! 

This guide explains how **Central Memory State** and **Reducers** (`Annotated` and `operator.add`) allow multiple autonomous sub-agents to read and safely mutate shared memory without data collisions.

---

## 🧠 1. What is Central State Memory in LangGraph?

In a multi-agent network, different sub-agents (Supervisor, RAG Agent, Web Search Agent, Synthesizer Agent) need to pass data back and forth. 

Instead of passing variables manually between functions, LangGraph provides a **Central Memory State** (`AgentState`). The `AgentState` is a strongly-typed dictionary (`TypedDict`) that flows through every node in the graph:

```python
from typing import Annotated, TypedDict, Sequence, Any, List
import operator
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """Central Memory State shared and mutated across all Multi-Agent graph nodes."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    question: str
    conversation_id: str
    has_uploaded_docs: bool
    route: str
    rationale: str
    rewritten_query: str
    retrieved_chunks: Annotated[List[Any], operator.add]
    execution_trace: Annotated[List[str], operator.add]
    final_response: Optional[Any]
```

---

## ⚡ 2. Understanding Reducers (`add_messages` & `operator.add`)

By default, when a node in LangGraph returns a key (e.g. `{"route": "RAG_RETRIEVAL"}`), it **overwrites** whatever value was previously stored under `"route"`.

However, for fields like **chat messages**, **retrieved document chunks**, or **execution traces**, we do **NOT** want to overwrite previous data—we want to **append** to it!

That is where **Reducers** come in:
- **`Annotated[List[str], operator.add]`**: Tells LangGraph that whenever a node returns `{"execution_trace": ["New Log"]}`, it must **concatenate/append** `["New Log"]` to the existing list instead of replacing it!
- **`Annotated[Sequence[BaseMessage], add_messages]`**: Uses LangChain's built-in message reducer to append new conversation turns while deduplicating by message ID.

---

## 🔄 3. How Nodes Interact with Central Memory

Every node in LangGraph is a Python function that accepts the `AgentState` dictionary and returns a dictionary of updates:

### Node 1: Supervisor Agent
```python
def supervisor_node(state: AgentState) -> Dict[str, Any]:
    # READS from Central Memory
    question = state["question"]
    has_docs = state["has_uploaded_docs"]
    
    # WRITES to Central Memory (State Update)
    return {
        "route": "RAG_RETRIEVAL",
        "rationale": "Document query detected.",
        "execution_trace": ["Supervisor: Classified intent as RAG_RETRIEVAL"], # APPENDED via operator.add
    }
```

### Node 2: RAG Sub-Agent
```python
def rag_agent_node(state: AgentState) -> Dict[str, Any]:
    # READS rewritten query from Central Memory
    query = state["rewritten_query"]
    
    chunks = vector_store.search(query)
    
    # WRITES chunks and trace to Central Memory
    return {
        "retrieved_chunks": chunks, # APPENDED via operator.add
        "execution_trace": [f"RAG Agent: Retrieved {len(chunks)} chunks from Qdrant."], # APPENDED
    }
```

### Node 3: Synthesizer Agent
```python
def synthesizer_node(state: AgentState) -> Dict[str, Any]:
    # READS complete context from Central Memory
    chunks = state["retrieved_chunks"]
    question = state["question"]
    
    response = llm.generate(question, chunks)
    
    return {
        "final_response": response,
        "execution_trace": ["Synthesizer: Response generated."], # APPENDED
    }
```

---

## 🕸️ 4. Graph Construction & Conditional Routing

We wire the nodes together into a `StateGraph`:

```python
workflow = StateGraph(AgentState)

# 1. Register Nodes
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("rag_agent", rag_agent_node)
workflow.add_node("general_agent", general_agent_node)
workflow.add_node("synthesizer", synthesizer_node)

# 2. Add Edges & Conditional Routing
workflow.add_edge(START, "supervisor")

def route_condition(state: AgentState) -> str:
    if state["route"] in ["RAG_RETRIEVAL", "MULTI_STEP"]:
        return "rag_agent"
    return "general_agent"

workflow.add_conditional_edges(
    "supervisor",
    route_condition,
    {
        "rag_agent": "rag_agent",
        "general_agent": "general_agent",
    }
)

workflow.add_edge("rag_agent", "synthesizer")
workflow.add_edge("general_agent", "synthesizer")
workflow.add_edge("synthesizer", END)

# 3. Compile Workflow
compiled_graph = workflow.compile()
```

---

## 🎓 Summary of Key Concepts

| Concept | What it Does |
| :--- | :--- |
| **`AgentState`** | The central dictionary holding all memory for the conversation turn. |
| **Reducers** | `Annotated[..., operator.add]` prevents data overwrites when multiple agents append to memory. |
| **Nodes** | Autonomous agent functions that read state and return incremental updates. |
| **Conditional Edges** | Dynamic decision logic that determines which node to execute next. |
| **`workflow.compile()`** | Assembles nodes and edges into an executable state machine. |

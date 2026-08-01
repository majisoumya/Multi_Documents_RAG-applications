# 🏗️ Architecture Overview

OmniDoc AI is a Multi-Source Retrieval-Augmented Generation (RAG) system built with scalability, speed, and accuracy in mind. This document outlines the core architectural components and how data flows through the system.

## 📊 System Flow Diagram

The following Mermaid diagram visualizes the data pipelines. You can render this natively on GitHub or by pasting it into [Mermaid Live](https://mermaid.live).

```mermaid
graph TD
    %% Styling
    classDef user fill:#3b82f6,stroke:#1d4ed8,stroke-width:2px,color:#fff;
    classDef frontend fill:#10b981,stroke:#047857,stroke-width:2px,color:#fff;
    classDef backend fill:#f59e0b,stroke:#b45309,stroke-width:2px,color:#fff;
    classDef ai fill:#8b5cf6,stroke:#5b21b6,stroke-width:2px,color:#fff;
    classDef db fill:#ef4444,stroke:#b91c1c,stroke-width:2px,color:#fff;

    %% Nodes
    User(("👤 User")):::user
    UI["💻 Next.js Frontend UI"]:::frontend
    FastAPI["⚡ FastAPI Backend"]:::backend
    
    %% AI APIs
    Gemini["🧠 Google Gemini (Embeddings)"]:::ai
    Mistral["🤖 Mistral AI (LLM)"]:::ai
    ReRank["🔎 Cross-Encoder Re-ranker"]:::ai
    
    %% Databases
    Qdrant[("🗄️ Qdrant Cloud (Vector DB)")]:::db
    RDS[("🐘 AWS RDS (Postgres)")]:::db

    %% Connections
    User -- "Uploads File / Sends Query" --> UI
    UI -- "API Request (SSE)" --> FastAPI
    
    %% Ingestion Flow
    FastAPI -- "1. Chunk Text" --> FastAPI
    FastAPI -- "2. Generate Embeddings" --> Gemini
    Gemini -- "Vectors" --> FastAPI
    FastAPI -- "3. Store Vectors" --> Qdrant
    
    %% Retrieval Flow
    FastAPI -- "4. Fetch Chat History" --> RDS
    FastAPI -- "5. Hybrid Search" --> Qdrant
    Qdrant -- "Raw Chunks" --> FastAPI
    FastAPI -- "6. Score & Re-rank" --> ReRank
    ReRank -- "Top Relevant Chunks" --> FastAPI
    
    %% Generation Flow
    FastAPI -- "7. Send Context + Prompt" --> Mistral
    Mistral -- "8. Stream Response" --> FastAPI
    FastAPI -- "9. Real-time Output" --> UI
    FastAPI -- "10. Save Conversation" --> RDS
```

## 🔄 Core Pipelines

### 1. Ingestion Pipeline
When a user uploads a document, the backend delegates the file to the **LangChain Document Loader**. 
- The text is passed through a **Recursive Character Text Splitter** with hierarchical chunking. 
- The text chunks are immediately embedded via **Google Gemini**.
- The resulting dense vectors (along with sparse BM25 indices) are committed to **Qdrant Cloud**.

### 2. Conversational Retrieval Pipeline
The retrieval pipeline is highly sophisticated to prevent hallucinations.
- **Query Rewrite:** The user's query is contextually rewritten using historical chat context.
- **Hybrid Search:** Qdrant performs a Dense Vector Search and a Sparse BM25 Keyword Search simultaneously.
- **RRF (Reciprocal Rank Fusion):** The results are mathematically combined to penalize outliers and boost chunks that score highly in both methods.
- **Cross-Encoder Re-ranking:** The top candidates are passed to a BAAI Cross-Encoder model which re-evaluates the chunk strictly against the query semantics, guaranteeing maximum relevancy.
- **Generation:** Mistral AI streams the response via Server-Sent Events (SSE) directly to the Next.js frontend UI.

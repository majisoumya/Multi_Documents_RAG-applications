# 🧠 Multi-Document RAG Swarm - Production Multi-Source RAG Application

OmniDoc AI / Multi-Document RAG Swarm is a state-of-the-art, production-grade **Retrieval-Augmented Generation (RAG)** application powered by a **5-Agent LangGraph Swarm**, **Groq Cloud LLaMA 3.3/3.1**, **Qdrant Cloud Vector Database**, and **Redis In-Memory Caching**.

It enables multi-source document ingestion (PDFs, Word DOCX, text files, live web scraping, YouTube transcripts) and delivers zero-hallucination, grounded answers with real-time SSE streaming.

---

## 🎯 Key Features & Capabilities

- 🤖 **5-Agent Swarm (LangGraph)**: Autonomous multi-agent coordination with **Planner**, **Supervisor**, **Retriever**, **Web Search**, **Writer**, and **Critic** agents.
- 🔄 **Self-Correcting RAG (CRAG)**: Dynamic reflection loop auditing draft factual accuracy and re-executing retrieval if needed.
- 🙋‍♂️ **Human-in-the-Loop (HITL) Web Search**: User-approved web fallback via Tavily / DuckDuckGo when internal documents are insufficient.
- ⚡ **Redis In-Memory Semantic Cache**: Sub-5ms response times for semantically similar prompts ($> 0.92$ Cosine similarity) with local memory fallback and instant invalidation upon file upload.
- 🔍 **Hybrid Retrieval & Re-ranking**: Dense vector search (Google Gemini) + Sparse BM25 keyword search fused with Reciprocal Rank Fusion (RRF) and candidate re-ranking.
- 🎥 **Multi-Source Ingestion**: Ingest PDF documents, Microsoft Word files, plain text, live web URLs, and YouTube video captions.

---

## 💻 Technology Stack

| Category | Technology | Purpose |
| :--- | :--- | :--- |
| **Multi-Agent Orchestration** | LangGraph & LangChain | 5-Agent Swarm graph workflow & CRAG loops |
| **LLM Inference Engine** | Groq Cloud (`llama-3.3-70b`, `llama-3.1-8b`) | Ultra-fast agent reasoning & text generation |
| **LLM Fallback Providers** | Google Gemini (`gemini-1.5-flash`) & Mistral AI | Multi-tier fallback on API quota limits |
| **Embeddings** | Google Gemini (`models/gemini-embedding-001`) | 768-dimensional dense vector embeddings |
| **Vector Database** | Qdrant Cloud | Hybrid vector search (Dense + BM25 Sparse) |
| **In-Memory Cache** | Redis (with local Python memory fallback) | Sub-5ms instant semantic response caching |
| **Backend Framework** | FastAPI & Uvicorn (Python 3.11) | Async REST API & Server-Sent Events (SSE) streaming |
| **Frontend Framework** | Next.js 14 (App Router), React, TailwindCSS | Responsive UI, streaming tokens, micro-animations |
| **Session Memory** | SQLAlchemy (SQLite / AWS RDS PostgreSQL) | Multi-turn conversation persistence |
| **Multi-Source Parsing** | PyMuPDF, `python-docx`, BeautifulSoup4, `youtube-transcript-api` | PDF, DOCX, Web, and YouTube content extraction |
| **Deployment** | Docker, Docker Compose, AWS EC2 | Containerized cloud deployment |

---

## ⚙️ System Architecture

```
                                +-----------------------------+
                                |  User Prompt / Chat Request |
                                +--------------+--------------+
                                               |
                                               v
                                +--------------+--------------+
                                | Redis Semantic Cache        |
                                | (Sub-5ms Cosine Lookup)     |
                                +-------+--------------+------+
                                        |              |
                           HIT (<5ms)   |              | MISS
                                        v              v
                              +------------------+  +--------------------------------+
                              | Return Response  |  | 5-Agent LangGraph Swarm        |
                              +------------------+  +---------------+----------------+
                                                                    |
                +---------------------------------------------------+---------------------------------------------------+
                |                                                   |                                                   |
                v                                                   v                                                   v
     +--------------------+                               +--------------------+                              +-------------------+
     | 🎯 Planner Agent   |                               | 📚 Retriever Agent |                              | 🌐 Web Search     |
     | Micro-task decomposition |                         | Hybrid Qdrant Cloud |                             | Tavily/DuckDuckGo |
     +---------+----------+                               +---------+----------+                              +---------+---------+
               |                                                    |                                                   |
               +----------------------------------+-----------------+---------------------------------------------------+
                                                  |
                                                  v
                                       +----------+----------+
                                       | ✍️ Writer Agent    |
                                       | Grounded Synthesis  |
                                       +----------+----------+
                                                  |
                                                  v
                                       +----------+----------+
                                       | 🔍 Critic Agent     |
                                       | CRAG Reflection     |
                                       +---------------------+
```

---

## 🛠️ Local Setup & Installation

### Prerequisites
- Python 3.11+
- Node.js (v18+)
- Redis (optional local container or WSL instance; automatic in-memory fallback enabled)
- API Keys: Groq Cloud, Google Gemini, Qdrant Cloud

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/omni-doc-ai.git
cd omni-doc-ai
```

### 2. Backend Setup
```bash
cd backend
python -m venv .venv

# Windows
.\.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in `backend/`:
```env
# Primary Fast Inference
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here

# Vector Store (Cloud or Local)
QDRANT_URL=https://your-cluster-url.qdrant.tech:6333
QDRANT_API_KEY=your_qdrant_api_key_here

# Redis In-Memory Caching (Optional)
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_ENABLED=true
REDIS_TTL_SECONDS=3600

# Database
CHAT_HISTORY_DATABASE_URL=sqlite+aiosqlite:///./data/chat_history.db
```

Start the backend:
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Frontend Setup
In a new terminal:
```bash
cd frontend
npm install
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) in your browser.

---

## 📚 Documentation Reference

Detailed guides are available in the `docs/` folder:
- [Architecture Overview](./docs/architecture_overview.md)
- [Redis In-Memory Cache Guide](./docs/redis_in_memory_cache_guide.md)
- [Multi-Agent Swarm Tutorial](./docs/multi_agent_swarm_tutorial.md)
- [Self-Correcting RAG (CRAG) Guide](./docs/self_correcting_rag_tutorial.md)
- [Human-in-the-Loop Web Search](./docs/human_in_the_loop_tutorial.md)
- [API Reference](./docs/api_reference.md)
- [Deployment Guide](./docs/deployment_guide.md)
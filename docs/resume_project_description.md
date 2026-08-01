# 📄 Resume & Portfolio Description

If you are adding OmniDoc AI to your resume, LinkedIn, or portfolio, here is a highly professional, technical description you can use to highlight your engineering skills.

## Project Title Ideas
- **OmniDoc AI:** Multi-Source RAG Application
- **Enterprise Retrieval-Augmented Generation Platform**
- **Full-Stack AI Knowledge Assistant**

---

## 📝 Bullet Points for Resume

*Pick 3-4 bullet points that best align with the role you are applying for (e.g., Frontend, Backend, AI/ML, or DevOps).*

**AI & Machine Learning Integration**
- Engineered a production-grade Retrieval-Augmented Generation (RAG) pipeline utilizing Mistral AI and Google Gemini embeddings to eliminate LLM hallucinations and ground responses in user-uploaded documents.
- Implemented a complex hybrid search architecture (Dense Vector + BM25 Sparse Keyword) on Qdrant Cloud, utilizing Reciprocal Rank Fusion (RRF) and BAAI Cross-Encoder re-ranking to achieve maximum retrieval accuracy.
- Developed an intelligent document ingestion system with hierarchical text chunking and metadata extraction for PDFs, DOCX, and web URLs.

**Backend & Data Engineering**
- Architected a high-performance REST API using Python and FastAPI to orchestrate the LangChain AI workflow, ensuring low latency and strictly typed schemas.
- Designed and deployed an AWS RDS PostgreSQL database utilizing SQLAlchemy for persistent conversational memory and session tracking.

**Frontend & User Experience**
- Built a highly responsive, modern user interface using Next.js 14, React, and Tailwind CSS.
- Developed a real-time conversational streaming UI utilizing Server-Sent Events (SSE), dynamically parsing streaming JSON chunks to display instant word-by-word AI responses.
- Implemented Framer Motion micro-animations and a sleek dark-mode aesthetic to deliver a premium, native-feeling web experience.

**DevOps & Cloud Architecture**
- Containerized the entire application stack using Docker and Docker Compose, ensuring identical execution environments across local development and production.
- Deployed and managed the full-stack architecture on Amazon Web Services (AWS EC2), utilizing internal Docker bridge networks for secure inter-service communication.
- Secured the cloud deployment with Nginx reverse proxy and Let's Encrypt automated SSL certificates.

---

## 🗣️ How to Talk About It in an Interview

**"What was the biggest challenge?"**
> "The biggest challenge was ensuring the AI didn't hallucinate. Standard vector search isn't perfect, so I implemented a Hybrid Search approach. By combining mathematical dense vectors with exact keyword matching, and then passing the results through a Cross-Encoder to re-rank them strictly against the user's query, I was able to guarantee that the LLM only received the most hyper-relevant context before generating its answer."

**"Why did you choose FastAPI and Next.js?"**
> "I chose FastAPI for the backend because it provides incredible performance for async I/O operations, which is crucial when streaming LLM tokens via Server-Sent Events. Next.js was the perfect choice for the frontend because of its robust App Router and API proxying capabilities, which allowed me to securely isolate my backend behind a Docker network without exposing it to the public internet."

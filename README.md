# 🧠 OmniDoc AI - Production Multi-Source RAG Application

OmniDoc AI is a highly advanced, production-ready **Retrieval-Augmented Generation (RAG)** web application. It allows users to upload documents, websites, and data sources, and interact with them through a real-time, streaming conversational interface. 

The application is engineered for high accuracy and performance, featuring a hybrid search retrieval pipeline, cross-encoder re-ranking, and seamless cloud deployment.

---

## 🎯 Project Goal & Purpose
The primary goal of this project is to eliminate AI hallucinations by grounding Large Language Models (LLMs) in real, user-provided data. 
Whether analyzing massive PDFs, extracting insights from web pages, or querying internal knowledge bases, OmniDoc AI acts as an intelligent assistant that provides verifiable answers with direct citations to the source material.

---

## 💻 Technology Stack

### Frontend (User Interface)
* **Framework:** Next.js (App Router) & React 19
* **Styling:** TailwindCSS & Framer Motion (Micro-animations)
* **Language:** TypeScript
* **Real-time:** Server-Sent Events (SSE) for word-by-word streaming responses

### Backend (API & Orchestration)
* **Framework:** FastAPI & Python 3.11
* **Orchestration:** LangChain Core
* **Database (Memory):** PostgreSQL (AWS RDS) via SQLAlchemy

### AI & Data Infrastructure
* **LLM Engine:** Mistral AI (`mistral-large-latest`)
* **Embedding Model:** Google Gemini (`models/gemini-embedding-001`)
* **Vector Database:** Qdrant Cloud
* **Re-ranker:** BAAI Cross-Encoder (`bge-reranker-large`)

### Deployment & DevOps
* **Containerization:** Docker & Docker Compose
* **Hosting:** AWS EC2 (Ubuntu)
* **Networking:** Internal Docker Bridge Networks & Next.js API Proxying

---

## ⚙️ How It Works (Architecture & Flowchart)

The system is broken into two main pipelines: **Data Ingestion** and **Conversational Retrieval**.

![OmniDoc AI Architecture Flowchart](./architecture.png)

### 1. The Ingestion Pipeline (When you upload a file)
1. **Extraction:** Text is extracted from the uploaded document or URL.
2. **Hierarchical Chunking:** The text is smartly split into smaller, meaningful chunks using Markdown headers and recursive character splitting.
3. **Embedding:** The chunks are sent to the **Google Gemini API** to be converted into mathematical vectors (768 dimensions).
4. **Storage:** The vectors and metadata are stored securely in **Qdrant Cloud**.

### 2. The Retrieval Pipeline (When you ask a question)
1. **Query Expansion:** The backend fetches your chat history from **AWS RDS Postgres** to understand the context of your question.
2. **Hybrid Search:** The backend searches Qdrant using both Dense Vectors (meaning) and BM25 Sparse Vectors (exact keyword matches).
3. **Reciprocal Rank Fusion (RRF):** The results from both searches are mathematically fused together.
4. **Re-ranking:** The top chunks are sent to a Cross-Encoder to be strictly re-scored based on how well they actually answer your specific question.
5. **Generation:** The absolute best chunks are packaged together and sent to **Mistral AI**. Mistral streams the final answer back to the frontend in real-time.

---

## 🚀 Deployment

This application is containerized using Docker and runs continuously on an **AWS EC2 Virtual Server**.

### Running the App on AWS
Because the app is fully dockerized, deploying updates or restarting the server requires only two commands:

1. **Pull the latest images from Docker Hub:**
   ```bash
   sudo docker compose pull
   ```
2. **Start the application in detached mode:**
   ```bash
   sudo docker compose up -d
   ```

### Internal Networking
The Next.js Frontend does not communicate with the backend over the public internet. Instead, it uses a highly secure internal Docker Bridge Network. The frontend proxy sends API requests directly to `http://backend:8000`, completely bypassing AWS firewalls and ensuring lightning-fast communication.

🚀 Deployment Guide: Updating Your App on AWS
Whenever you make changes to your code in VS Code (like adding a new feature or changing colors), follow these exact steps to push those updates live to your AWS server.

Step 1: Build the Docker Images
You only need to build the image for the part of the code you changed.

If you changed the Frontend (UI, React components):

bash

docker build -t soumyadip0maji/rag-frontend:latest ./frontend
If you changed the Backend (FastAPI, RAG logic, Database):

bash

docker build -t soumyadip0maji/rag-backend:latest ./backend
TIP

If you changed both, run both commands!

Step 2: Push to Docker Hub
Upload your new image(s) to the cloud so your AWS server can download them.

bash

docker push soumyadip0maji/rag-frontend:latest
# and/or
docker push soumyadip0maji/rag-backend:latest
Step 3: Update the AWS Server
Log into your AWS EC2 terminal (where your app is currently running).

Pull the latest images you just uploaded:

bash

sudo docker compose pull
Restart the containers to apply the new code smoothly in the background:

bash

sudo docker compose up -d
NOTE

docker compose up -d is smart! It will automatically detect which image was updated, safely shut down the old container, and start the new one without breaking the other services.

🎉 That's it! If you refresh your website, your new code will be live for the world to see!
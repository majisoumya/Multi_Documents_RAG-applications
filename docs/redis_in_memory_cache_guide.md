# Redis In-Memory Caching Guide

This document explains how **Redis** is configured and used as a high-performance in-memory cache for the Multi-Source RAG application, how data is stored on local devices, memory eviction policies, disk persistence, and the application's fallback mechanisms.

---

## 🚀 Overview

The RAG application uses a **Semantic Vector Cache** ([semantic_cache.py](file:///d:/coding%20world/projects/RAG_applications/backend/src/memory/semantic_cache.py)) to deliver instant answers (< 5ms response time) for semantically similar user questions.

Redis serves as the **in-memory data store** for this cache:
- **Fast Lookup**: Query vectors are compared against cached query vectors using Cosine Similarity ($> 0.92$ similarity threshold).
- **Multi-Worker Scaling**: Multiple API server instances (or Uvicorn workers) can read and write to the same shared Redis cache memory.
- **Automatic TTL Eviction**: Inactive cache entries expire automatically based on configurable Time-To-Live (TTL) rules.

---

## 📦 Local Device Setup & Installation

To run Redis on your local development machine:

### Option A: Docker (Recommended)
Run Redis in a lightweight Docker container exposed on port `6379`:
```bash
docker run -d --name redis-rag -p 6379:6379 redis:alpine
```

### Option B: Windows Subsystem for Linux (WSL2)
Inside WSL (Ubuntu):
```bash
sudo apt update
sudo apt install redis-server
sudo service redis-server start
```

### Option C: Native Windows (Memurai / Redis Port)
Download and run Memurai or Redis for Windows on port `6379`.

---

## 🧠 How Redis Stores Cache Memory

### 1. Key-Value Storage Format
Each cached item is assigned a key with the prefix `rag_cache:<md5_hash>`:

- **Key**: `rag_cache:e10adc3949ba59abbe56e057f20f883e`
- **Value**: JSON string containing:
  - `query`: Original user query string.
  - `vector`: Float array representing the query's dense vector embedding.
  - `response`: Full JSON schema of `ChatResponse` (answer text, sources, summary, confidence, follow-up questions).

### 2. Time-To-Live (TTL) Expiration
When writing to Redis, keys are stored with an explicit expiration time:
```python
self.redis_client.setex(redis_key, ttl_seconds, json.dumps(payload))
```
By default, entries expire after **3600 seconds (1 hour)** unless customized via `REDIS_TTL_SECONDS`.

### 3. Local Disk Persistence (RDB & AOF)
Although Redis operates in RAM for sub-millisecond access speed, it maintains local disk persistence on your device to survive system reboots:

1. **RDB (Redis Database Snapshots)**:
   - Takes point-in-time snapshots of memory and saves them to a binary file (`dump.rdb`) on your local drive.
2. **AOF (Append-Only File)**:
   - Logs every write operation to `appendonly.aof`. Upon restart, Redis replays this log to reconstruct the in-memory state.

---

## ⚡ Fallback Architecture & Cache Invalidation

```
                       +-------------------------------+
                       |   User Question Received      |
                       +---------------+---------------+
                                       |
                                       v
                       +---------------+---------------+
                       | Embed Query Vector            |
                       +---------------+---------------+
                                       |
                                       v
                     +-----------------------------------+
                     | Is Redis Online & Enabled?        |
                     +--------+-----------------+--------+
                              |                 |
                     YES      |                 | NO (Offline/Disabled)
                              v                 v
            +-------------------+             +-----------------------+
            | Redis In-Memory   |             | Python Local Memory   |
            | Cache Lookup      |             | (_entries List)       |
            +---------+---------+             +-----------+-----------+
                      |                                   |
                      +----------------+------------------+
                                       |
                                       v
                     +-----------------------------------+
                     | Cosine Similarity >= 0.92?        |
                     +--------+-----------------+--------+
                              |                 |
                     YES      |                 | NO
                              v                 v
            +-------------------+             +-----------------------+
            | ⚡ Instant Return  |             | Full RAG Execution    |
            | (< 5ms response)  |             | (Qdrant + LLM Swarm)  |
            +-------------------+             +-----------------------+
```

### Automatic Cache Invalidation on Ingestion
When a user uploads or ingests a new document via `/api/v1/ingest` or `/api/v1/ingest/file`:
1. `_sync_retrieval_indices` triggers `get_semantic_cache().clear()`.
2. All keys matching `rag_cache:*` are deleted from Redis.
3. This prevents stale "information not in document" cached hits from interfering with fresh searches.

---

## ⚙️ Configuration Settings

Configure Redis behavior in `.env` or [settings.py](file:///d:/coding%20world/projects/RAG_applications/backend/src/config/settings.py):

```env
# Redis Configuration
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0
REDIS_PASSWORD=
REDIS_TTL_SECONDS=3600
REDIS_ENABLED=true
```

---

## 🔍 Verification & CLI Management

To inspect Redis cache memory on your local machine using `redis-cli`:

```bash
# Connect to local Redis CLI
redis-cli

# Ping server
127.0.0.1:6379> PING
PONG

# List all RAG cache keys
127.0.0.1:6379> KEYS "rag_cache:*"

# Inspect TTL remaining on a key
127.0.0.1:6379> TTL rag_cache:<hash>

# Manually flush all cache keys
127.0.0.1:6379> DEL rag_cache:*
```

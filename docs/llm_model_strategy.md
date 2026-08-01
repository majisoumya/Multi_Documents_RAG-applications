# 🚀 Free Multi-Model LLM Strategy for Multi-Agent Systems

This document outlines the optimal **Free LLM Provider & Model Assignment Strategy** for each agent in the OmniDoc AI Multi-Agent Swarm. 

By assigning specialized, fast, free LLM models to each agent (instead of relying on a single model for everything), we achieve **sub-second latency**, **zero rate limit errors**, and **1 Million Token context windows**!

---

## 📊 Optimal Free LLM Assignment Matrix

| Agent Name | Recommended Free Model | Provider | Context Window | Rate Limits | Why it is Best for this Agent |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **👑 Supervisor / Router Agent** | `llama-3.1-8b-instant` | **Groq Cloud** | 128,000 tokens | 30 RPM / 14.4k TPM | **⚡ Ultra-Fast (<0.2s):** Classifies intent and routes tasks instantly with zero delay. |
| **📝 Planner Agent** | `llama-3.3-70b-versatile` | **Groq Cloud** | 128,000 tokens | 30 RPM / 14.4k TPM | **🧠 High Reasoning:** Excellent multi-step task decomposition without missing requirements. |
| **🌐 Web Search Agent** | `llama-3.1-8b-instant` | **Groq Cloud** | 128,000 tokens | 30 RPM / 14.4k TPM | **⚡ Fast Decision:** Quickly determines if web search is needed and crafts clean search queries. |
| **✍️ Writer Agent** | `gemini-1.5-flash` or `llama-3.3-70b` | **Google Gemini / Groq** | **1,000,000+ tokens** | 15 RPM / 1M TPM | **📚 Massive Context:** Can digest dozens of document chunks + web results at once and output Markdown tables & diagrams. |
| **🔬 Critic Agent** | `llama-3.3-70b-versatile` | **Groq Cloud** | 128,000 tokens | 30 RPM / 14.4k TPM | **🎯 Strict Fact Auditing:** High accuracy for catching hallucinations, missing citations, and contradictions. |

---

## ⚡ Key Benefits of this Multi-Model Architecture

1. **Groq LPU Acceleration (1,000+ Tokens/Sec):**
   Groq uses custom Language Processing Units (LPUs) instead of standard GPUs. It types out responses up to **10x faster** than OpenAI or Mistral, completely eliminating slow response times.

2. **1 Million Token Context Window (Google Gemini 1.5 Flash):**
   When users upload massive 100-page PDFs, Gemini 1.5 Flash can ingest the entire document without hitting context limit errors.

3. **Distributed Rate Limits:**
   Because tasks are distributed between Groq and Gemini, you never hit rate limit errors on a single API provider!

---

## 🔑 Required Free Environment Keys (`backend/.env`)

To enable Groq Cloud alongside Google Gemini, add the following keys to `backend/.env`:

```env
# Groq Cloud API Settings (Free Tier: https://console.groq.com)
GROQ_API_KEY="gsk_your_free_groq_api_key_here"

# Primary Groq Models
GROQ_FAST_MODEL="llama-3.1-8b-instant"
GROQ_SMART_MODEL="llama-3.3-70b-versatile"

# Gemini 1.5 Flash for Massive Context Generation
GEMINI_FLASH_MODEL="gemini-1.5-flash"
GEMINI_API_KEY="your_gemini_api_key"
```

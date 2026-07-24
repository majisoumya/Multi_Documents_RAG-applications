"""
Unit tests for RAG Prompt templates and formatting builders (`src/prompts/rag_prompts.py`).

Verifies inclusion of all 7 mandatory operating rules, exact YouTube timestamp formatting,
citation header layout, conversation history handling, and strict decoupling from business logic.
"""

import pytest
from langchain_core.documents import Document

from src.prompts.rag_prompts import (
    RAG_SYSTEM_PROMPT,
    RAG_USER_PROMPT_TEMPLATE,
    build_rag_prompt,
    format_chat_history,
    format_context_passages,
)


def test_rag_prompts_enforce_all_rules():
    # Rule 1: Answer only from retrieved context
    assert "Answer ONLY from Retrieved Context" in RAG_SYSTEM_PROMPT
    # Rule 2: If answer not present, clearly say so
    assert "I cannot answer this question based on the provided context" in RAG_SYSTEM_PROMPT
    # Rule 3: Do not hallucinate
    assert "Do Not Hallucinate" in RAG_SYSTEM_PROMPT
    # Rule 4: Use conversation history for context
    assert "Use Conversation History for Context" in RAG_SYSTEM_PROMPT
    # Rule 5: Cite sources
    assert "Cite Sources Accurately" in RAG_SYSTEM_PROMPT
    assert "[Source 1]" in RAG_SYSTEM_PROMPT
    # Rule 6: YouTube timestamps where possible
    assert "Include YouTube Timestamps" in RAG_SYSTEM_PROMPT
    # Rule 7: Keep answer clear and structured like ChatGPT
    assert "Keep Answer Clear, Professional & Structured Like ChatGPT" in RAG_SYSTEM_PROMPT


def test_format_context_passages_youtube_timestamps_and_citations():
    youtube_doc = Document(
        page_content="Mistral embeddings process 1024 dimensions accurately.",
        metadata={
            "source_type": "youtube",
            "source_url": "https://youtube.com/watch?v=rag123",
            "title": "Advanced RAG Pipelines",
            "start_time": 195.0,  # 03:15
            "end_time": 260.0,    # 04:20
        },
    )
    pdf_doc = Document(
        page_content="Qdrant HNSW parameters allow sub-millisecond retrieval.",
        metadata={
            "source_type": "pdf",
            "file_path": "/docs/qdrant_guide.pdf",
            "page_number": 12,
        },
    )

    formatted = format_context_passages([youtube_doc, pdf_doc])

    # Check Source 1 header and YouTube timestamp
    assert "[Source 1 | Type: YOUTUBE | Title: Advanced RAG Pipelines | Location: https://youtube.com/watch?v=rag123 | Time: 03:15 - 04:20]" in formatted
    assert "Mistral embeddings process 1024 dimensions accurately." in formatted

    # Check Source 2 header and page number
    assert "[Source 2 | Type: PDF | Location: /docs/qdrant_guide.pdf | Page: 12]" in formatted
    assert "Qdrant HNSW parameters allow sub-millisecond retrieval." in formatted


def test_format_chat_history_and_build_prompt():
    history = [
        {"role": "user", "content": "What is Qdrant?"},
        {"role": "assistant", "content": "Qdrant is a vector database."},
    ]
    doc = Document(page_content="Context text", metadata={"source_type": "txt"})

    system_p, user_p = build_rag_prompt(
        question="How does it scale?",
        context_chunks=[doc],
        chat_history=history,
    )

    assert system_p == RAG_SYSTEM_PROMPT
    assert "USER: What is Qdrant?" in user_p
    assert "ASSISTANT: Qdrant is a vector database." in user_p
    assert "[Source 1 | Type: TXT | Location: Unknown location]" in user_p
    assert "How does it scale?" in user_p


def test_rag_prompts_empty_or_missing_handling():
    assert format_context_passages([]) == "No retrieved context passages available."
    assert format_chat_history([]) == "No prior conversation history."
    assert format_chat_history(None) == "No prior conversation history."

    with pytest.raises(ValueError, match="cannot be empty"):
        build_rag_prompt("", [])

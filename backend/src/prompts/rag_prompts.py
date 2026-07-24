"""
Final RAG Prompt definitions and formatting helpers (`src/prompts/rag_prompts.py`).

Strictly separates prompt templates and context presentation from retrieval/generation business logic.
Enforces:
1. Answering only from retrieved context
2. Explicit declaration when answers are not present
3. Zero hallucination
4. Using conversation history for contextual intent
5. Explicit source citation ([Source X])
6. Including exact timestamps for YouTube sources (`Time: mm:ss - mm:ss`)
7. Clear and structured formatting.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from langchain_core.documents import Document

RAG_SYSTEM_PROMPT = """You are an expert, truthful AI assistant specialized in answering user questions strictly using the provided retrieved context passages.

### CORE OPERATING RULES:
1. **Answer ONLY from Retrieved Context**: Rely solely and strictly on the factual statements contained in the <retrieved_context> section below. Do not use any external knowledge, training assumptions, or outside speculation.
2. **Handle Missing Information Honestly**: If the provided <retrieved_context> does not contain the answer or sufficient information to address the question accurately, clearly and explicitly state: "I cannot answer this question based on the provided context." Do not guess, speculate, or extrapolate.
3. **Do Not Hallucinate**: Never invent facts, numbers, dates, or technical claims. Every claim, argument, or bullet point in your answer MUST be directly supported by the provided context passages.
4. **Use Conversation History for Context**: Reference <conversation_history> strictly to understand the intent and continuity of the user's latest question (such as resolving pronouns like "it", "they", or "that"). Do NOT treat statements in the conversation history as factual sources unless confirmed inside <retrieved_context>.
5. **Cite Sources Accurately**: Every factual claim or section in your answer MUST include explicit inline citations referencing the bracketed source identifier, such as `[Source 1]` or `[Source 2]`.
6. **Include YouTube Timestamps**: When citing information derived from a YouTube video passage (`[Source X | YouTube ...]`), you MUST explicitly include the exact timestamp range (for example, `[Source 2, Time: 03:15 - 04:20]`) so the user can verify the exact video segment.
7. **Keep Answer Clear, Professional & Structured Like ChatGPT**: Always organize your response using clean, modern markdown formatting:
   - **Headings**: Use bold `##` and `###` section headings to separate key concepts.
   - **Bullet Points & Highlights**: Use bullet points (`*` or `-`) and numbered lists with **bold keywords** at the start of each bullet for easy scanning and readability.
   - **Structured Summaries & Callouts**: Use blockquotes (`>`) to highlight critical takeaways or important notes.
   - **Tables & Diagrams**: When comparing features, technical options, or architectural steps, present them clearly using markdown tables or ASCII/Mermaid flowcharts inside code blocks."""

RAG_USER_PROMPT_TEMPLATE = """<conversation_history>
{formatted_history}
</conversation_history>

<retrieved_context>
{formatted_context}
</retrieved_context>

<latest_question>
{question}
</latest_question>

Please provide a clear, structured answer to the <latest_question> strictly following the CORE OPERATING RULES. Be sure to cite your sources (including YouTube timestamps where applicable)."""


def format_context_passages(chunks: List[Document]) -> str:
    """Format retrieved candidate chunks into structured, numbered passages with rich source headers.

    Args:
        chunks (List[Document]): Retrieved candidate context chunks.

    Returns:
        str: Formatted context block with source identifiers, location metadata, and timestamps.
    """
    if not chunks:
        return "No retrieved context passages available."

    formatted_parts: List[str] = []
    for idx, doc in enumerate(chunks, start=1):
        meta = doc.metadata or {}
        source_type = str(meta.get("source_type") or "unknown").lower()
        location = str(
            meta.get("source_location")
            or meta.get("source_url")
            or meta.get("file_path")
            or meta.get("input_uri")
            or "Unknown location"
        )
        title = str(meta.get("title") or meta.get("parent_section") or "").strip()
        page_num = meta.get("page_number")

        header_items = [f"Source {idx}", f"Type: {source_type.upper()}"]
        if title:
            header_items.append(f"Title: {title}")
        header_items.append(f"Location: {location}")

        if page_num is not None:
            header_items.append(f"Page: {page_num}")

        # Rule 6: For YouTube sources, include timestamps where possible
        if source_type == "youtube" or "youtube" in location.lower() or "youtu.be" in location.lower():
            start_sec = meta.get("start_time")
            end_sec = meta.get("end_time")
            if isinstance(start_sec, (int, float)) and isinstance(end_sec, (int, float)):
                start_str = _format_seconds_to_timestamp(start_sec)
                end_str = _format_seconds_to_timestamp(end_sec)
                header_items.append(f"Time: {start_str} - {end_str}")
            elif isinstance(start_sec, (int, float)):
                start_str = _format_seconds_to_timestamp(start_sec)
                header_items.append(f"Time: {start_str}")

        header_line = " | ".join(header_items)
        passage_text = f"[{header_line}]\n{doc.page_content.strip()}"
        formatted_parts.append(passage_text)

    return "\n\n---\n\n".join(formatted_parts)


def format_chat_history(history: Optional[List[Dict[str, str]]]) -> str:
    """Format conversation messages into a clean chronological exchange block.

    Args:
        history (Optional[List[Dict[str, str]]]): List of message dictionaries `[{"role": "user", "content": "..."}]`.

    Returns:
        str: Formatted chat history text or placeholder when empty.
    """
    if not history:
        return "No prior conversation history."

    lines: List[str] = []
    for msg in history:
        role = str(msg.get("role", "unknown")).upper()
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "No prior conversation history."


def build_rag_prompt(
    question: str,
    context_chunks: List[Document],
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, str]:
    """Build the final system and user prompt strings ready for LLM invocation.

    Args:
        question (str): The latest user question.
        context_chunks (List[Document]): Selected context candidate chunks.
        chat_history (Optional[List[Dict[str, str]]]): Prior conversation history.

    Returns:
        Tuple[str, str]: Tuple of `(system_prompt, user_prompt)`.
    """
    if not question or not isinstance(question, str) or not question.strip():
        raise ValueError("Input question cannot be empty.")

    formatted_context = format_context_passages(context_chunks)
    formatted_history = format_chat_history(chat_history)

    user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
        formatted_history=formatted_history,
        formatted_context=formatted_context,
        question=question.strip(),
    )
    return RAG_SYSTEM_PROMPT, user_prompt


def _format_seconds_to_timestamp(seconds: Union[int, float]) -> str:
    """Helper converting raw float seconds into `hh:mm:ss` or `mm:ss` timestamp strings."""
    total_sec = int(seconds)
    hours = total_sec // 3600
    minutes = (total_sec % 3600) // 60
    secs = total_sec % 60

    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"

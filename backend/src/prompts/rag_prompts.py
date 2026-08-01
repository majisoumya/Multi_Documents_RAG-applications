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
6. **ADAPTIVE ANSWER LENGTH & DEPTH**:
   - Match your output length and detail directly to the question's scope and the available context.
   - For simple or concise questions, provide a clear, direct, well-structured short answer.
   - For complex, open-ended, or multi-part questions, provide an in-depth, thorough breakdown with sub-aspects and details from context.
7. **CHATGPT / PERPLEXITY PROFESSIONAL STRUCTURED OUTPUT**:
   Format your response cleanly using this structured layout:

   ### **[Main Title / Topic Overview]**
   Direct, clear contextual response to the question with inline citations `[Source X]`.

   - **[Key Point / Sub-Aspect 1]**: Explanation with inline citations `[Source X, Time: mm:ss - mm:ss]`.
   - **[Key Point / Sub-Aspect 2]**: Explanation with inline citations `[Source Y]`.
   > **Quote**: *"Direct quote from context passage if relevant"* `[Source X]`

   *(Optional Summary Table - Include only when multiple categories, comparisons, or features exist in context)*:
   ### 📊 **Summary Table**
   | Category / Feature / Metric | Description & Key Details | Source Citation |
   | :--- | :--- | :--- |
   | [Category 1] | [Description] | [Source 1] |

8. **EXHAUSTIVE RECALL OF ALL EXPERIENCES, JOBS & LIST ITEMS**:
   When the user asks about job experiences, internships, projects, skills, or list items, you MUST extract and report EVERY SINGLE job experience, internship, and item mentioned across ALL retrieved context passages. Never omit or leave out any experience or item present in the context passages.
"""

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


def format_context_passages(
    chunks: List[Document], max_chunks: int = 10, max_char_per_chunk: int = 3000
) -> str:
    """Format retrieved candidate chunks into structured, numbered passages with strict character bounds.

    Args:
        chunks (List[Document]): Retrieved candidate context chunks.
        max_chunks (int): Maximum number of top chunks to include to fit within LLM context window (default 10).
        max_char_per_chunk (int): Maximum characters per chunk to prevent API payload errors (default 3000).


    Returns:
        str: Formatted context block with source identifiers, location metadata, and timestamps.
    """
    if not chunks:
        return "No retrieved context passages available."

    selected = chunks[:max_chunks]
    formatted_parts: List[str] = []

    for idx, doc in enumerate(selected, start=1):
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
            header_items.append(f"Title: {title[:40]}")
        header_items.append(f"Location: {location[:50]}")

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
        content_text = doc.page_content.strip()
        if len(content_text) > max_char_per_chunk:
            content_text = content_text[:max_char_per_chunk] + "... [truncated]"

        passage_text = f"[{header_line}]\n{content_text}"
        formatted_parts.append(passage_text)

    return "\n\n---\n\n".join(formatted_parts)


def format_chat_history(
    history: Optional[List[Dict[str, str]]], max_turns: int = 2, max_char_per_msg: int = 250
) -> str:
    """Format conversation messages into a clean chronological exchange block capped to recent turns.

    Args:
        history (Optional[List[Dict[str, str]]]): List of message dictionaries `[{"role": "user", "content": "..."}]`.
        max_turns (int): Number of recent message turns to retain (default 2).
        max_char_per_msg (int): Maximum characters per history message (default 250).

    Returns:
        str: Formatted chat history text or placeholder when empty.
    """
    if not history:
        return "No prior conversation history."

    # Keep only most recent turns
    recent_history = history[-max_turns * 2 :] if len(history) > max_turns * 2 else history
    lines: List[str] = []

    for msg in recent_history:
        role = str(msg.get("role", "unknown")).upper()
        content = str(msg.get("content", "")).strip()
        if content:
            if len(content) > max_char_per_msg:
                content = content[:max_char_per_msg] + "..."
            lines.append(f"{role}: {content}")

    return "\n".join(lines) if lines else "No prior conversation history."


def build_rag_prompt(
    question: str,
    context_chunks: List[Document],
    chat_history: Optional[List[Dict[str, str]]] = None,
    max_total_chars: int = 8000,
) -> Tuple[str, str]:
    """Build system and user prompt strings strictly bounded to fit within LLM rate limit token budgets.

    Args:
        question (str): The latest user question.
        context_chunks (List[Document]): Selected context candidate chunks.
        chat_history (Optional[List[Dict[str, str]]]): Prior conversation history.
        max_total_chars (int): Hard safety limit on user prompt characters (~2000 tokens).

    Returns:
        Tuple[str, str]: Tuple of `(system_prompt, user_prompt)`.
    """
    if not question or not isinstance(question, str) or not question.strip():
        raise ValueError("Input question cannot be empty.")

    formatted_context = format_context_passages(context_chunks, max_chunks=3, max_char_per_chunk=800)
    formatted_history = format_chat_history(chat_history, max_turns=2, max_char_per_msg=250)

    user_prompt = RAG_USER_PROMPT_TEMPLATE.format(
        formatted_history=formatted_history,
        formatted_context=formatted_context,
        question=question.strip(),
    )

    # Hard safety truncation to guarantee prompt stays well under 2,500 tokens (< 6,000 TPM limit)
    if len(user_prompt) > max_total_chars:
        user_prompt = user_prompt[:max_total_chars] + "\n... [Prompt truncated for token budget safety]"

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

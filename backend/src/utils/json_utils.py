"""
JSON and LLM Response Utilities (`src/utils/json_utils.py`).

Provides centralized helper functions for:
1. Parsing raw LLM Markdown/JSON responses into clean Python dictionaries.
2. Extracting token usage metadata from LangChain LLM responses.
3. Detecting explicit user approval messages.
"""

import json
import re
from typing import Any, Dict

APPROVAL_PHRASES = [
    "yes", "yeah", "yep", "sure", "ok", "okay", "search", "search web", "search on web",
    "search the web", "yes search on web", "go ahead", "proceed", "do it", "please search",
    "yes search", "search internet", "fine"
]

DECLINE_PHRASES = [
    "no", "nope", "cancel", "don't search", "dont search", "no thanks", "no, thanks", "stop"
]


def parse_json_llm_response(response: Any) -> Dict[str, Any]:
    """Parse raw LLM response content into a clean JSON dictionary."""
    raw_text = getattr(response, "content", str(response)).strip()
    cleaned_json = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.IGNORECASE)
    cleaned_json = re.sub(r"\s*```$", "", cleaned_json).strip()
    return json.loads(cleaned_json)


def extract_token_usage(response: Any) -> Dict[str, int]:
    """Extract input and output token counts from an LLM response."""
    usage_meta = getattr(response, "usage_metadata", {}) or getattr(response, "response_metadata", {}).get("token_usage", {})
    return {
        "input_tokens": usage_meta.get("input_tokens") or usage_meta.get("prompt_tokens", 0),
        "output_tokens": usage_meta.get("output_tokens") or usage_meta.get("completion_tokens", 0),
    }


def is_approval_message(text: str) -> bool:
    """Check if text is an explicit user web-search approval message."""
    if not text or not isinstance(text, str):
        return False
    clean = text.strip().lower()
    if clean in APPROVAL_PHRASES:
        return True

    # Detect web search intent keywords (including common typos like 'seacrh')
    has_search_kw = any(k in clean for k in ["search", "seacrh", "find", "lookup", "google"])
    has_target_kw = any(k in clean for k in ["web", "internet", "online", "google", "browser"])
    if has_search_kw and has_target_kw:
        return True

    words = re.findall(r'\b\w+\b', clean)
    if not words:
        return False

    if any(w in ["yes", "yeah", "yep", "sure", "okay", "ok", "proceed", "approve"] for w in words):
        return True

    first_word = words[0]
    first_two = " ".join(words[:2]) if len(words) >= 2 else first_word
    first_three = " ".join(words[:3]) if len(words) >= 3 else first_two
    first_four = " ".join(words[:4]) if len(words) >= 4 else first_three

    return (
        first_word in ["yes", "yeah", "yep", "sure", "okay", "ok", "search", "proceed"]
        or first_two in ["search web", "go ahead", "do it", "please search", "yes search", "search internet", "so search"]
        or first_three in ["search the web", "search on web", "search in web"]
        or first_four in ["yes search on web", "so you search", "so you seacrh"]
    )



def is_decline_message(text: str) -> bool:
    """Check if text is an explicit user web-search decline message."""
    if not text or not isinstance(text, str):
        return False
    clean = text.strip().lower()
    if clean in DECLINE_PHRASES:
        return True
    words = re.findall(r'\b\w+\b', clean)
    if not words:
        return False
    first_word = words[0]
    first_two = " ".join(words[:2]) if len(words) >= 2 else first_word
    return (
        first_word in ["no", "nope", "cancel", "stop"]
        or first_two in ["no thanks", "dont search", "don't search"]
    )


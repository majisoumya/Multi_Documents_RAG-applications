"""
Generation engine package (`src/generation/`) responsible for invoking LLM endpoints
and returning validated, structured Pydantic (`RAGResponse`) outputs.
"""

from src.generation.generator import StructuredGenerator
from src.models.schemas import RAGResponse

__all__ = ["StructuredGenerator", "RAGResponse"]

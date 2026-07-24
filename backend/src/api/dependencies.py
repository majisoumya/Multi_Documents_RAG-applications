"""FastAPI dependency injection utilities (`src/api/dependencies.py`)."""

from functools import lru_cache
from src.orchestrator.chat_service import ChatService
from src.orchestrator.pipeline import IngestionOrchestrator


@lru_cache()
def get_chat_service() -> ChatService:
    """Return a singleton instance of the end-to-end ChatService."""
    return ChatService()


@lru_cache()
def get_ingestion_orchestrator() -> IngestionOrchestrator:
    """Return a singleton instance of the end-to-end IngestionOrchestrator."""
    return IngestionOrchestrator()

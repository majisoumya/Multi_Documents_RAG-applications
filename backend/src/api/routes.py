"""FastAPI routes (`src/api/routes.py`) for Chat, Ingestion, and Conversation Memory."""

import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional
from fastapi import APIRouter, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api.dependencies import get_chat_service, get_ingestion_orchestrator
from src.models.schemas import ChatResponse, IngestionResult
from src.orchestrator.chat_service import ChatService
from src.orchestrator.pipeline import IngestionOrchestrator

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["RAG API v1"])


class ChatRequestPayload(BaseModel):
    """Payload for standard and streaming chat requests."""
    question: str = Field(..., min_length=1, description="User question to answer.")
    conversation_id: Optional[str] = Field(default=None, description="Session ID for multi-turn history.")
    top_k: int = Field(default=5, gt=0, description="Target number of chunks to retrieve.")
    window_size: int = Field(default=4, ge=0, description="Conversation memory sliding window size.")
    stream: bool = Field(default=False, description="Whether to stream response via Server-Sent Events.")


class IngestRequestPayload(BaseModel):
    """Payload for knowledge source ingestion requests."""
    input_uri: str = Field(..., min_length=1, description="Local file path or web/YouTube URL.")
    document_id: Optional[str] = Field(default=None, description="Optional custom document identifier.")
    re_ingest: bool = Field(default=False, description="Force re-ingest and overwrite existing chunks.")
    conversation_id: Optional[str] = Field(default=None, description="Optional chat session ID to link this document to.")


class CreateConversationPayload(BaseModel):
    """Payload for creating or registering a conversation session."""
    conversation_id: Optional[str] = None
    title: Optional[str] = "New Conversation"


@router.post("/chat", response_model=ChatResponse, status_code=status.HTTP_200_OK)
def handle_chat(
    payload: ChatRequestPayload,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Execute a complete conversational RAG turn and return structured JSON."""
    try:
        response = service.chat(
            question=payload.question,
            conversation_id=payload.conversation_id,
            top_k=payload.top_k,
            window_size=payload.window_size,
        )
        return response
    except Exception as e:
        logger.error(f"Error executing chat turn: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat execution failed: {str(e)}")


@router.post("/chat/stream")
def handle_chat_stream(
    payload: ChatRequestPayload,
    service: ChatService = Depends(get_chat_service),
):
    """Stream real-time SSE tokens and final metadata for a chat request."""
    def event_stream() -> Generator[str, None, None]:
        try:
            yield f"data: {json.dumps({'status': 'Initializing 5-Agent Swarm...'})}\n\n"

            for item in service.chat_stream(
                question=payload.question,
                conversation_id=payload.conversation_id,
                top_k=payload.top_k,
                window_size=payload.window_size,
            ):
                if "agent_event" in item:
                    yield f"data: {json.dumps({'agent_event': item['agent_event']})}\n\n"
                elif "final_response" in item:
                    res = item["final_response"]
                    words = res.answer.split(" ")
                    for i, word in enumerate(words):
                        token = word if i == 0 else " " + word
                        chunk_payload = json.dumps({"chunk": token})
                        yield f"data: {chunk_payload}\n\n"

                    meta_payload = json.dumps(res.model_dump(mode="json"))
                    yield f"data: {meta_payload}\n\n"
                    yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Error during SSE stream: {e}", exc_info=True)
            err_payload = json.dumps({"error": str(e)})
            yield f"data: {err_payload}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _link_source_to_conversation(service: ChatService, conversation_id: Optional[str], result: IngestionResult) -> None:
    """Link ingested document_id to active conversation session metadata so queries in this session only search relevant sources."""
    if not conversation_id or not result.document_id:
        return
    try:
        conv = service.memory_manager.get_conversation(conversation_id)
        if not conv:
            conv = service.memory_manager.create_conversation(conversation_id=conversation_id)
        
        meta = dict(conv.metadata or {})
        active_ids = list(meta.get("active_document_ids", []))
        if result.document_id not in active_ids:
            active_ids.append(result.document_id)
            meta["active_document_ids"] = active_ids
            if hasattr(service.memory_manager, "SessionLocal"):
                with service.memory_manager.SessionLocal() as db:
                    from src.memory.chat_history import SessionORM
                    s = db.query(SessionORM).filter(SessionORM.conversation_id == conversation_id).first()
                    if s:
                        s.metadata_json = meta
                        db.commit()
            logger.info(f"Linked document_id '{result.document_id}' to conversation '{conversation_id}'. Active documents: {active_ids}")
    except Exception as exc:
        logger.warning(f"Error linking document to conversation: {exc}")


def _sync_retrieval_indices(service: ChatService) -> None:
    """Force immediate synchronization of keyword BM25 index with live Qdrant store after ingestion."""
    try:
        retriever = service.retrieval_pipeline.retriever if hasattr(service.retrieval_pipeline, "retriever") else service.retrieval_pipeline.hybrid_retriever
        if hasattr(retriever, "keyword_retriever") and hasattr(retriever.keyword_retriever, "sync_with_vectorstore"):
            retriever.keyword_retriever.sync_with_vectorstore(force=True)
            logger.info("Successfully synchronized KeywordRetriever with live Qdrant store after ingestion.")
        elif hasattr(retriever, "sync_with_vectorstore"):
            retriever.sync_with_vectorstore(force=True)

        # Clear semantic cache so stale 'answer not in doc' cache hits are invalidated
        from src.memory.semantic_cache import get_semantic_cache
        get_semantic_cache().clear()
    except Exception as exc:
        logger.warning(f"Error syncing retrieval indices after ingestion: {exc}")


@router.post("/ingest", response_model=IngestionResult, status_code=status.HTTP_200_OK)
def handle_ingest(
    payload: IngestRequestPayload,
    orchestrator: IngestionOrchestrator = Depends(get_ingestion_orchestrator),
    service: ChatService = Depends(get_chat_service),
) -> IngestionResult:
    """Trigger end-to-end ingestion of a local file, website, or YouTube URL into Qdrant."""
    try:
        result = orchestrator.ingest(
            input_uri=payload.input_uri,
            document_id=payload.document_id,
            re_ingest=payload.re_ingest,
        )
        _sync_retrieval_indices(service)
        _link_source_to_conversation(service, payload.conversation_id, result)
        return result
    except Exception as e:
        logger.error(f"Error executing ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@router.post("/ingest/file", response_model=IngestionResult, status_code=status.HTTP_200_OK)
def handle_ingest_file(
    file: UploadFile = File(...),
    document_id: Optional[str] = Form(None),
    re_ingest: bool = Form(False),
    conversation_id: Optional[str] = Form(None),
    orchestrator: IngestionOrchestrator = Depends(get_ingestion_orchestrator),
    service: ChatService = Depends(get_chat_service),
) -> IngestionResult:
    """Trigger end-to-end ingestion of an uploaded document right from the user's device."""
    try:
        upload_dir = Path("data") / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)

        file_name = file.filename or "uploaded_document.pdf"
        dest_path = upload_dir / file_name

        with open(dest_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"Saved device uploaded file to: {dest_path}")

        result = orchestrator.ingest(
            input_uri=str(dest_path),
            document_id=document_id or None,
            re_ingest=re_ingest,
        )
        _sync_retrieval_indices(service)
        _link_source_to_conversation(service, conversation_id, result)
        return result

    except Exception as e:
        logger.error(f"Error executing file upload ingestion: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"File upload ingestion failed: {str(e)}")


@router.get("/conversations", status_code=status.HTTP_200_OK)
def list_conversations(service: ChatService = Depends(get_chat_service)) -> List[Dict[str, Any]]:
    """List all active conversation sessions and metadata."""
    try:
        return service.memory_manager.list_conversations()
    except Exception as e:
        logger.error(f"Error listing conversations: {e}", exc_info=True)
        return []


@router.post("/conversations", status_code=status.HTTP_201_CREATED)
def create_conversation(
    payload: CreateConversationPayload,
    service: ChatService = Depends(get_chat_service),
) -> Dict[str, Any]:
    """Create or register a new conversation session."""
    import uuid
    from datetime import datetime
    
    cid = payload.conversation_id or f"session-{uuid.uuid4().hex[:8]}"
    return {
        "conversation_id": cid,
        "title": payload.title or "New Conversation",
        "created_at": datetime.utcnow().isoformat(),
        "updated_at": datetime.utcnow().isoformat(),
        "message_count": 0,
    }


@router.get("/conversations/{conversation_id}/history", status_code=status.HTTP_200_OK)
def get_conversation_history(
    conversation_id: str,
    service: ChatService = Depends(get_chat_service),
) -> List[Dict[str, Any]]:
    """Fetch chronological message history for a specific conversation session."""
    try:
        history = service.memory_manager.get_conversation_history(conversation_id)
        return [msg.model_dump() for msg in history]
    except Exception as e:
        logger.error(f"Error fetching history for {conversation_id}: {e}", exc_info=True)
        return []


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_200_OK)
def delete_conversation(
    conversation_id: str,
    service: ChatService = Depends(get_chat_service),
) -> Dict[str, Any]:
    """Delete a conversation session and all its stored messages."""
    try:
        success = service.memory_manager.delete_conversation(conversation_id)
        return {"success": success, "conversation_id": conversation_id}
    except Exception as e:
        logger.error(f"Error deleting session {conversation_id}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to delete session: {str(e)}")

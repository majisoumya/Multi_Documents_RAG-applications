"""
SQLAlchemy conversation management implementation (`SQLAlchemyConversationManager`).

Adheres to `BaseConversationManager` and manages session persistence, chronological message
turn tracking, sliding window prompt limiting, and automatic conversation summarization
using SQLAlchemy 2.0 (compatible with SQLite/PostgreSQL/in-memory).
"""

from datetime import datetime
import logging
import os
from typing import Any, Callable, Dict, List, Optional
import uuid

from sqlalchemy import Column, DateTime, ForeignKey, JSON, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

from src.config.settings import ChatHistorySettings, get_settings
from src.memory.base import BaseConversationManager
from src.memory.models import (
    ChatMessage,
    ConversationContext,
    ConversationSession,
    MessageRole,
)

logger = logging.getLogger(__name__)

Base = declarative_base()


class SessionORM(Base):
    """SQLAlchemy ORM model for conversation sessions."""

    __tablename__ = "conversation_sessions"

    conversation_id = Column(String(36), primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    summary = Column(Text, nullable=True)
    metadata_json = Column(JSON, default=dict)

    messages = relationship(
        "MessageORM",
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="MessageORM.timestamp.asc()",
    )


class MessageORM(Base):
    """SQLAlchemy ORM model for individual dialogue messages."""

    __tablename__ = "conversation_messages"

    message_id = Column(String(36), primary_key=True, index=True)
    conversation_id = Column(
        String(36), ForeignKey("conversation_sessions.conversation_id"), nullable=False, index=True
    )
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    metadata_json = Column(JSON, default=dict)

    session = relationship("SessionORM", back_populates="messages")


class SQLAlchemyConversationManager(BaseConversationManager):
    """Manages multi-turn conversation sessions, history windows, and automatic running summaries."""

    def __init__(
        self,
        engine_url: Optional[str] = None,
        window_size: Optional[int] = None,
        enable_summarization: Optional[bool] = None,
        summarizer_func: Optional[Callable[[str, Optional[str]], str]] = None,
    ):
        """Initialize the conversation manager and ensure database tables are created.

        Args:
            engine_url (Optional[str]): Database connection URL. Defaults to `ChatHistorySettings.database_url`.
            window_size (Optional[int]): Sliding window size in dialogue turns (`user`+`assistant` pairs).
            enable_summarization (Optional[bool]): If True, triggers summarization when window is exceeded.
            summarizer_func (Optional[Callable[[str, Optional[str]], str]]): Hook accepting `(old_dialogue, existing_summary)` to generate updated summaries via LLM.
        """
        settings: ChatHistorySettings = get_settings().chat_history

        if engine_url is not None:
            clean_url = engine_url
        else:
            clean_url = settings.database_url

        # Strip accidental quotes that might be parsed from the .env file
        clean_url = clean_url.strip('"').strip("'")
        
        # Convert async URLs to sync URLs for standard synchronous SessionMaker compatibility
        clean_url = clean_url.replace("sqlite+aiosqlite://", "sqlite://")
        clean_url = clean_url.replace("postgresql+asyncpg://", "postgresql+psycopg2://")

        connect_args = {}
        if clean_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
            # Ensure parent directories exist for file-based SQLite databases
            db_path = clean_url.split(":///")[-1] if ":///" in clean_url else clean_url.split("://")[-1]
            if db_path and db_path != ":memory:":
                db_dir = os.path.dirname(os.path.abspath(db_path))
                if db_dir and not os.path.exists(db_dir):
                    os.makedirs(db_dir, exist_ok=True)
                    logger.info(f"Created parent directory for SQLite database: {db_dir}")

        logger.info(f"Initializing SQLAlchemyConversationManager with database URL: {clean_url}")
        try:
            self.engine = create_engine(
                clean_url,
                connect_args=connect_args,
                pool_pre_ping=True,
                pool_recycle=300,
                echo=False,
            )
            Base.metadata.create_all(self.engine)
        except Exception as exc:
            logger.warning(
                f"Failed to connect to primary database ({clean_url}): {exc}. "
                "Automatically falling back to local SQLite database ('sqlite:///chat_history.db') for zero-downtime resilience."
            )
            sqlite_url = "sqlite:///chat_history.db"
            db_dir = os.path.dirname(os.path.abspath("chat_history.db"))
            if db_dir and not os.path.exists(db_dir):
                os.makedirs(db_dir, exist_ok=True)
            self.engine = create_engine(
                sqlite_url,
                connect_args={"check_same_thread": False},
                pool_pre_ping=True,
                pool_recycle=300,
                echo=False,
            )
            Base.metadata.create_all(self.engine)

        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.window_size = window_size if window_size is not None else settings.window_size
        self.enable_summarization = (
            enable_summarization if enable_summarization is not None else settings.enable_summarization
        )
        self.summarizer_func = summarizer_func

    def create_conversation(
        self,
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConversationSession:
        """Create and initialize a new conversation session.

        Args:
            conversation_id (Optional[str]): Target session identifier. If None, derives a UUID.
            metadata (Optional[Dict[str, Any]]): Optional initial session metadata.

        Returns:
            ConversationSession: The created session model.
        """
        conv_id = conversation_id or str(uuid.uuid4())
        logger.info(f"Creating conversation session: '{conv_id}'")

        with self.SessionLocal() as db:
            existing = db.query(SessionORM).filter(SessionORM.conversation_id == conv_id).first()
            if existing:
                return self._to_session_model(existing)

            session_orm = SessionORM(
                conversation_id=conv_id,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
                summary=None,
                metadata_json=metadata or {},
            )
            db.add(session_orm)
            db.commit()
            db.refresh(session_orm)
            return self._to_session_model(session_orm)

    def get_conversation(self, conversation_id: str) -> Optional[ConversationSession]:
        """Retrieve a conversation session by its ID.

        Args:
            conversation_id (str): The target session ID.

        Returns:
            Optional[ConversationSession]: Session model or None if not found.
        """
        with self.SessionLocal() as db:
            orm_obj = db.query(SessionORM).filter(SessionORM.conversation_id == conversation_id).first()
            if not orm_obj:
                return None
            return self._to_session_model(orm_obj)

    def list_conversations(self) -> List[Dict[str, Any]]:
        """List all active conversation sessions ordered by updated_at descending with message count and title.

        Returns:
            List[Dict[str, Any]]: List of session summary dictionaries.
        """
        with self.SessionLocal() as db:
            sessions = db.query(SessionORM).order_by(SessionORM.updated_at.desc()).all()
            results: List[Dict[str, Any]] = []
            for s in sessions:
                msg_count = len(s.messages)
                title = "New Conversation"
                first_msg = next((m.content for m in s.messages if m.role == MessageRole.USER.value), None)
                if first_msg:
                    title = first_msg[:45] + ("..." if len(first_msg) > 45 else "")
                elif s.summary:
                    title = s.summary[:45] + ("..." if len(s.summary) > 45 else "")

                results.append(
                    {
                        "conversation_id": s.conversation_id,
                        "created_at": s.created_at.isoformat() + "Z" if s.created_at else "",
                        "updated_at": s.updated_at.isoformat() + "Z" if s.updated_at else "",
                        "summary": s.summary,
                        "metadata": s.metadata_json or {},
                        "title": title,
                        "message_count": msg_count,
                    }
                )
            return results

    def add_message(
        self,
        conversation_id: str,
        role: MessageRole,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ChatMessage:
        """Append a message to the conversation history, creating the session if needed.

        Args:
            conversation_id (str): Target session ID.
            role (MessageRole): Sender classification ('user', 'assistant', 'system').
            content (str): Text content of the message.
            metadata (Optional[Dict[str, Any]]): Optional metadata/citations.

        Returns:
            ChatMessage: The persisted message model.
        """
        if not conversation_id or not content.strip():
            raise ValueError("conversation_id and non-empty content are required.")

        role_str = role.value if isinstance(role, MessageRole) else str(role)

        with self.SessionLocal() as db:
            session_orm = db.query(SessionORM).filter(SessionORM.conversation_id == conversation_id).first()
            if not session_orm:
                logger.info(f"Conversation '{conversation_id}' not found. Auto-creating session on message insert.")
                session_orm = SessionORM(
                    conversation_id=conversation_id,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow(),
                    metadata_json={},
                )
                db.add(session_orm)

            msg_id = str(uuid.uuid4())
            msg_orm = MessageORM(
                message_id=msg_id,
                conversation_id=conversation_id,
                role=role_str,
                content=content.strip(),
                timestamp=datetime.utcnow(),
                metadata_json=metadata or {},
            )
            session_orm.updated_at = datetime.utcnow()
            db.add(msg_orm)
            db.commit()
            db.refresh(msg_orm)
            result_msg = self._to_message_model(msg_orm)

        # Trigger automatic summarization check when an assistant response completes a turn
        if role_str == MessageRole.ASSISTANT.value and self.enable_summarization:
            try:
                all_messages = self.get_messages(conversation_id)
                if len(all_messages) > self.window_size * 2:
                    logger.info(
                        f"Conversation '{conversation_id}' has {len(all_messages)} messages (exceeding window_size={self.window_size} turns). Triggering summary check."
                    )
                    self.summarize_conversation(conversation_id)
            except Exception as exc:
                logger.warning(f"Background summarization check failed safely: {exc}")

        return result_msg

    def add_user_message(
        self, conversation_id: str, content: str, metadata: Optional[Dict[str, Any]] = None
    ) -> ChatMessage:
        """Helper method to append a user message."""
        return self.add_message(conversation_id, MessageRole.USER, content, metadata)

    def add_assistant_message(
        self, conversation_id: str, content: str, metadata: Optional[Dict[str, Any]] = None
    ) -> ChatMessage:
        """Helper method to append an assistant response."""
        return self.add_message(conversation_id, MessageRole.ASSISTANT, content, metadata)

    def get_messages(
        self, conversation_id: str, limit: Optional[int] = None
    ) -> List[ChatMessage]:
        """Retrieve chronological messages for a conversation session.

        Args:
            conversation_id (str): Target session ID.
            limit (Optional[int]): Optional maximum number of recent messages to return.

        Returns:
            List[ChatMessage]: Chronological list of messages.
        """
        with self.SessionLocal() as db:
            query = (
                db.query(MessageORM)
                .filter(MessageORM.conversation_id == conversation_id)
                .order_by(MessageORM.timestamp.asc())
            )
            orm_messages = query.all()

            messages = [self._to_message_model(m) for m in orm_messages]
            if limit is not None and limit > 0:
                return messages[-limit:]
            return messages

    def get_conversation_history(
        self, conversation_id: str, max_turns: Optional[int] = None, limit: Optional[int] = None
    ) -> List[ChatMessage]:
        """Retrieve chronological messages for a conversation session (alias for get_messages).

        Args:
            conversation_id (str): Target session ID.
            max_turns (Optional[int]): Maximum number of recent dialogue turns (each turn = 2 messages).
            limit (Optional[int]): Maximum number of individual messages.

        Returns:
            List[ChatMessage]: Chronological list of messages.
        """
        effective_limit = limit if limit is not None else (max_turns * 2 if max_turns is not None else None)
        return self.get_messages(conversation_id=conversation_id, limit=effective_limit)

    def get_context_for_llm(
        self, conversation_id: str, window_size: Optional[int] = None
    ) -> ConversationContext:
        """Retrieve bounded conversation context (running summary + recent verbatim turns).

        Args:
            conversation_id (str): Target session ID.
            window_size (Optional[int]): Number of recent turns (`user`+`assistant` pairs) to keep verbatim.

        Returns:
            ConversationContext: Bounded context containing summary of older turns and recent messages.

        Raises:
            ValueError: If the conversation session does not exist.
        """
        session = self.get_conversation(conversation_id)
        if not session:
            raise ValueError(f"Conversation session '{conversation_id}' does not exist.")

        all_messages = self.get_messages(conversation_id)
        effective_turns = window_size if window_size is not None else self.window_size
        effective_msg_limit = effective_turns * 2

        if len(all_messages) > effective_msg_limit:
            recent_messages = all_messages[-effective_msg_limit:]
            summary = session.summary
            if self.enable_summarization and not summary:
                summary = self.summarize_conversation(conversation_id)
        else:
            recent_messages = all_messages
            summary = session.summary

        return ConversationContext(
            conversation_id=conversation_id,
            summary=summary,
            messages=recent_messages,
        )

    def summarize_conversation(self, conversation_id: str) -> Optional[str]:
        """Trigger summary generation for older messages outside the active sliding window.

        Args:
            conversation_id (str): Target session ID.

        Returns:
            Optional[str]: The updated running summary string.
        """
        all_messages = self.get_messages(conversation_id)
        effective_msg_limit = self.window_size * 2

        if len(all_messages) <= effective_msg_limit:
            session = self.get_conversation(conversation_id)
            return session.summary if session else None

        old_messages = all_messages[:-effective_msg_limit]
        session = self.get_conversation(conversation_id)
        existing_summary = session.summary if session else None

        old_dialogue = "\n".join([f"{m.role.value.upper()}: {m.content}" for m in old_messages])

        if self.summarizer_func:
            logger.info(f"Invoking custom summarizer_func for conversation '{conversation_id}'.")
            new_summary = self.summarizer_func(old_dialogue, existing_summary)
        else:
            logger.info(f"Using deterministic fallback summarization for conversation '{conversation_id}'.")
            if existing_summary:
                new_summary = f"{existing_summary}\n[Summary of {len(old_messages)} earlier turns]: {old_dialogue[:350]}..."
            else:
                new_summary = f"[Summary of {len(old_messages)} earlier turns]: {old_dialogue[:450]}..."

        with self.SessionLocal() as db:
            session_orm = db.query(SessionORM).filter(SessionORM.conversation_id == conversation_id).first()
            if session_orm:
                session_orm.summary = new_summary
                session_orm.updated_at = datetime.utcnow()
                db.commit()

        logger.info(f"Updated summary for conversation '{conversation_id}'.")
        return new_summary

    def delete_conversation(self, conversation_id: str) -> bool:
        """Delete a conversation session and all its child messages.

        Args:
            conversation_id (str): Target session ID.

        Returns:
            bool: True if deleted successfully, False if not found.
        """
        with self.SessionLocal() as db:
            session_orm = db.query(SessionORM).filter(SessionORM.conversation_id == conversation_id).first()
            if not session_orm:
                return False
            db.delete(session_orm)
            db.commit()
            logger.info(f"Deleted conversation session '{conversation_id}' and all associated messages.")
            return True

    @staticmethod
    def _to_session_model(orm_obj: SessionORM) -> ConversationSession:
        return ConversationSession(
            conversation_id=orm_obj.conversation_id,
            created_at=orm_obj.created_at,
            updated_at=orm_obj.updated_at,
            summary=orm_obj.summary,
            metadata=orm_obj.metadata_json or {},
        )

    @staticmethod
    def _to_message_model(orm_obj: MessageORM) -> ChatMessage:
        return ChatMessage(
            message_id=orm_obj.message_id,
            conversation_id=orm_obj.conversation_id,
            role=MessageRole(orm_obj.role),
            content=orm_obj.content,
            timestamp=orm_obj.timestamp,
            metadata=orm_obj.metadata_json or {},
        )

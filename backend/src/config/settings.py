"""
Application configuration module using Pydantic Settings.

Loads environment variables from `.env` and provides strongly-typed, validated
configuration classes for each modular subsystem of the RAG application:
- LLMSettings: Large Language Model parameters
- EmbeddingSettings: Vector embedding model parameters
- QdrantSettings: Qdrant vector store connection and indexing parameters
- ChunkingSettings: Document chunking and splitting rules
- RetrievalSettings: Hybrid search, RRF, query expansion, and re-ranking rules
- ChatHistorySettings: Conversational memory, sliding window, and persistence rules
"""

from functools import lru_cache
from typing import Any, List, Optional, Tuple
from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class LLMSettings(BaseSettings):
    """Configuration for the Large Language Model used for response generation."""
    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env", extra="ignore")

    model_name: str = Field(
        default="mistral-large-latest",
        description="Identifier of the Mistral AI model to use for generation (e.g., 'mistral-large-latest', 'mistral-small-latest', 'open-mistral-7b')."
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Sampling temperature controlling randomness. Lower values (0.1) yield more deterministic, factual responses."
    )
    max_tokens: int = Field(
        default=2048,
        gt=0,
        description="Maximum number of tokens generated in the LLM completion response."
    )
    api_key: Optional[SecretStr] = Field(
        default=None,
        description="API key for Mistral AI provider (`MISTRAL_API_KEY`). Stored as SecretStr to prevent accidental exposure in logs."
    )
    timeout: float = Field(
        default=60.0,
        gt=0.0,
        description="HTTP request timeout in seconds when calling the Mistral AI API."
    )
    max_retries: int = Field(
        default=3,
        ge=0,
        description="Maximum number of automatic retries on transient API connection errors or rate limits."
    )


class EmbeddingSettings(BaseSettings):
    """Configuration for the vector embedding model used during ingestion and search."""
    model_config = SettingsConfigDict(env_prefix="EMBEDDING_", env_file=".env", extra="ignore")

    model_name: str = Field(
        default="models/gemini-embedding-001",
        description="Identifier of the text embedding model (e.g., 'models/gemini-embedding-001', 'mistral-embed')."
    )
    dimensions: int = Field(
        default=768,
        gt=0,
        description="Dimensionality of the dense vectors produced by the embedding model (`768` for `gemini-embedding-001`)."
    )
    batch_size: int = Field(
        default=32,
        gt=0,
        description="Number of text chunks embedded in a single batch API call during ingestion."
    )
    api_key: Optional[SecretStr] = Field(
        default=None,
        description="Optional API key specifically for the embedding service if different from the LLM provider."
    )


class QdrantSettings(BaseSettings):
    """Configuration for connecting to and interacting with the Qdrant vector database."""
    model_config = SettingsConfigDict(env_prefix="QDRANT_", env_file=".env", extra="ignore")

    url: str = Field(
        default="http://localhost:6333",
        description="URL of the Qdrant server (REST endpoint or Qdrant Cloud Cluster URL)."
    )
    api_key: Optional[SecretStr] = Field(
        default=None,
        description="API key for authenticating with Qdrant Cloud or protected instances."
    )
    collection_name: str = Field(
        default="rag_documents",
        description="Name of the Qdrant collection storing document chunks and vector payloads."
    )
    prefer_grpc: bool = Field(
        default=False,
        description="Whether to use high-throughput gRPC connections instead of REST HTTP."
    )
    timeout: float = Field(
        default=10.0,
        gt=0.0,
        description="Timeout in seconds for Qdrant vector search and payload indexing operations."
    )
    dense_vector_name: str = Field(
        default="dense",
        description="Named vector configuration identifier in Qdrant for dense semantic vectors."
    )
    sparse_vector_name: str = Field(
        default="sparse",
        description="Named vector configuration identifier in Qdrant for sparse BM25 keyword vectors."
    )


class ChunkingSettings(BaseSettings):
    """Configuration parameters controlling text chunking and splitting behavior."""
    model_config = SettingsConfigDict(env_prefix="CHUNKING_", env_file=".env", extra="ignore")

    chunk_size: int = Field(
        default=1000,
        gt=0,
        description="Target maximum character length (or token limit) for each split document chunk."
    )
    chunk_overlap: int = Field(
        default=150,
        ge=0,
        description="Number of overlapping characters between adjacent chunks to preserve semantic context across boundaries."
    )
    separators: List[str] = Field(
        default=["\n\n", "\n", ". ", " ", ""],
        description="Ordered hierarchy of string delimiters used by the recursive character text splitter."
    )
    keep_separator: bool = Field(
        default=True,
        description="Whether to retain the splitting delimiter inside the resulting chunks."
    )


class RetrievalSettings(BaseSettings):
    """Configuration for hybrid search, Reciprocal Rank Fusion, query expansion, and re-ranking."""
    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_", env_file=".env", extra="ignore")

    top_k_dense: int = Field(
        default=20,
        gt=0,
        description="Number of top candidate chunks to retrieve using dense vector semantic similarity."
    )
    top_k_sparse: int = Field(
        default=20,
        gt=0,
        description="Number of top candidate chunks to retrieve using sparse (BM25) keyword matching."
    )
    rrf_k: int = Field(
        default=60,
        gt=0,
        description="Smoothing constant 'k' used in Reciprocal Rank Fusion (RRF) formula to combine dense and sparse rankings."
    )
    rerank_model_name: str = Field(
        default="BAAI/bge-reranker-large",
        description="Identifier of the Cross-Encoder re-ranking model used to score candidate passages against the exact query."
    )
    top_k_final: int = Field(
        default=5,
        gt=0,
        description="Final number of highest-scoring passages passed to the LLM context window after Cross-Encoder re-ranking."
    )
    score_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum normalized relevance score required for a passage to be included in the generation context."
    )
    enable_query_expansion: bool = Field(
        default=True,
        description="Whether to enable multi-query expansion or HyDE (Hypothetical Document Embeddings) before retrieval."
    )


class ChatHistorySettings(BaseSettings):
    """Configuration for conversational memory, sliding history buffer, and database persistence."""
    model_config = SettingsConfigDict(env_prefix="CHAT_HISTORY_", env_file=".env", extra="ignore")

    database_url: str = Field(
        default="sqlite+aiosqlite:///./data/chat_history.db",
        description="Connection URL for the relational database storing chat sessions and turn logs (SQLAlchemy format)."
    )
    window_size: int = Field(
        default=4,
        ge=1,
        description="Number of most recent conversation turns kept verbatim in fast working memory."
    )
    enable_summarization: bool = Field(
        default=True,
        description="Whether to trigger background summarization for conversation turns older than the sliding window."
    )
    summary_max_tokens: int = Field(
        default=512,
        gt=0,
        description="Maximum token allocation for compressed running summaries of older dialogue history."
    )
    session_ttl_days: int = Field(
        default=30,
        gt=0,
        description="Time-to-live in days before inactive user chat sessions are archived or pruned."
    )


class RedisSettings(BaseSettings):
    """Configuration for in-memory Redis caching."""
    model_config = SettingsConfigDict(env_prefix="REDIS_", env_file=".env", extra="ignore")

    host: str = Field(default="localhost", description="Redis server hostname or IP address.")
    port: int = Field(default=6379, gt=0, description="Redis server port number.")
    db: int = Field(default=0, ge=0, description="Redis database index.")
    password: Optional[SecretStr] = Field(default=None, description="Optional Redis authentication password.")
    ttl_seconds: int = Field(default=3600, gt=0, description="Default cache time-to-live in seconds.")
    enabled: bool = Field(default=True, description="Whether to attempt Redis in-memory cache connections.")


class Settings(BaseSettings):
    """Main application configuration container composing all subsystem settings."""
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = Field(
        default="Production Multi-Source RAG API",
        description="Human-readable name of the backend service."
    )
    app_env: str = Field(
        default="development",
        description="Runtime environment mode ('development', 'staging', 'production')."
    )
    debug: bool = Field(
        default=True,
        description="Flag to enable verbose debug logging and detailed API error traces."
    )

    # Subsystem configurations instantiated with automatic prefix environment loading
    llm: LLMSettings = Field(default_factory=LLMSettings, description="LLM configuration.")
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings, description="Embedding configuration.")
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings, description="Qdrant vector store configuration.")
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings, description="Chunking configuration.")
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings, description="Retrieval & re-ranking configuration.")
    chat_history: ChatHistorySettings = Field(default_factory=ChatHistorySettings, description="Chat history & memory configuration.")
    redis: RedisSettings = Field(default_factory=RedisSettings, description="Redis in-memory cache configuration.")



@lru_cache()
def get_settings() -> Settings:
    """Cached factory function returning the application Settings singleton instance.

    Returns:
        Settings: Loaded and validated configuration settings.
    """
    return Settings()


def _get_fallback_llms_except_gemini() -> List[Any]:
    """Returns fallback LLM clients [Groq, Mistral AI]."""
    fallbacks = []
    settings = get_settings()

    mistral_llm = None
    try:
        from langchain_mistralai import ChatMistralAI
        mistral_key = settings.llm.api_key.get_secret_value() if settings.llm.api_key else None
        if mistral_key:
            mistral_llm = ChatMistralAI(
                model=settings.llm.model_name,
                temperature=settings.llm.temperature,
                max_tokens=settings.llm.max_tokens,
                api_key=mistral_key,
            )
    except Exception:
        pass

    try:
        import os
        raw_key = os.getenv("GROQ_API_KEY", "")
        groq_key = raw_key.strip().strip('"').strip("'")
        if groq_key:
            from langchain_groq import ChatGroq
            groq_llm = ChatGroq(
                model_name="llama-3.1-8b-instant",
                temperature=0.1,
                max_tokens=4096,
                max_retries=0,
                groq_api_key=groq_key,
            )
            if mistral_llm:
                fallbacks.append(groq_llm.with_fallbacks([mistral_llm]))
            else:
                fallbacks.append(groq_llm)
    except Exception:
        pass

    if mistral_llm and not fallbacks:
        fallbacks.append(mistral_llm)

    return fallbacks



@lru_cache()
def get_gemini_llm() -> Any:
    """Returns primary ChatGoogleGenerativeAI if valid AIzaSy key, else 28ms Groq Cloud client."""
    import os
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    gemini_key = gemini_key.strip().strip('"').strip("'") if gemini_key else ""

    # Only instantiate Google Gemini if key has valid AIzaSy prefix
    if gemini_key and gemini_key.startswith("AIzaSy"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            primary = ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
                temperature=0.1,
                google_api_key=gemini_key,
            )
            fallbacks = _get_fallback_llms_except_gemini()
            if fallbacks:
                return primary.with_fallbacks(fallbacks)
            return primary
        except Exception:
            pass

    # Fast 28ms Groq Cloud primary execution
    fallbacks = _get_fallback_llms_except_gemini()
    if fallbacks:
        return fallbacks[0]
    return None




def get_provider_pool() -> List[Tuple[str, Any]]:
    """Returns structured provider list [(name, llm)] prioritized for sub-2s execution speed."""
    pool = []
    import os
    settings = get_settings()

    # 1. Google Gemini 1.5 Flash (Primary High-Speed 1M Context Model)
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    gemini_key = gemini_key.strip().strip('"').strip("'") if gemini_key else ""
    if gemini_key and gemini_key.startswith("AIzaSy"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            gemini_llm = ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-1.5-flash"),
                temperature=0.1,
                google_api_key=gemini_key,
                request_timeout=8.0,
            )
            pool.append(("Google-Gemini-Flash", gemini_llm))
        except Exception:
            pass

    # 2. Groq Llama3 Instant (28ms Low-Latency Inference)
    raw_groq = os.getenv("GROQ_API_KEY", "")
    groq_key = raw_groq.strip().strip('"').strip("'") if raw_groq else ""
    if groq_key:
        try:
            from langchain_groq import ChatGroq
            groq_llm = ChatGroq(
                model_name="llama-3.1-8b-instant",
                temperature=0.1,
                max_tokens=4096,
                max_retries=0,
                request_timeout=6.0,
                groq_api_key=groq_key,
            )
            pool.append(("Groq-Llama3-Instant", groq_llm))
        except Exception:
            pass

    # 3. Mistral AI Small (Fast 12B Fallback Model)
    try:
        from langchain_mistralai import ChatMistralAI
        mistral_key = settings.llm.api_key.get_secret_value() if settings.llm.api_key else None
        if mistral_key:
            mistral_llm = ChatMistralAI(
                model="mistral-small-latest",
                temperature=0.1,
                max_tokens=2048,
                api_key=mistral_key,
            )
            pool.append(("Mistral-Small", mistral_llm))
    except Exception:
        pass

    return pool



@lru_cache()
def get_groq_fast_llm() -> Any:
    """Returns primary Gemini 1.5 Flash client (with Groq/Mistral fallbacks)."""
    return get_gemini_llm()


@lru_cache()
def get_groq_smart_llm() -> Any:
    """Returns primary Gemini 1.5 Flash client (with Groq/Mistral fallbacks)."""
    return get_gemini_llm()


@lru_cache()
def get_llm_client() -> Any:
    """Cached factory function returning primary LLM client (Google Gemini 1.5 Flash)."""
    return get_gemini_llm()




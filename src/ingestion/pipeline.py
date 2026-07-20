"""
Unified ingestion pipeline for multi-source document and web content loading.

Orchestrates source detection, dynamic loader registry selection, content loading,
and metadata normalization into standardized LangChain `Document` objects.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Type
from langchain_core.documents import Document

from src.ingestion.loaders.base import BaseLoader
from src.ingestion.loaders.docx_loader import DOCXLoader
from src.ingestion.loaders.pdf_loader import PDFLoader
from src.ingestion.loaders.text_loader import TextLoader
from src.ingestion.loaders.web_loader import WebLoader
from src.ingestion.loaders.youtube_loader import YouTubeLoader
from src.ingestion.source_detector import SourceDetector
from src.models.schemas import SourceDetectionResult, SourceType


class IngestionPipeline:
    """Unified orchestration pipeline for detecting, loading, and normalizing multi-source content."""

    def __init__(self, registry_overrides: Optional[Dict[SourceType, Type[BaseLoader]]] = None):
        """Initialize the IngestionPipeline with default and optional custom loader registries.

        Args:
            registry_overrides (Optional[Dict[SourceType, Type[BaseLoader]]]): Custom mapping
                of `SourceType` to `BaseLoader` classes to override or extend defaults.
        """
        self.detector = SourceDetector()
        self._registry: Dict[SourceType, Type[BaseLoader]] = {
            SourceType.PDF: PDFLoader,
            SourceType.DOCX: DOCXLoader,
            SourceType.TXT: TextLoader,
            SourceType.MARKDOWN: TextLoader,
            SourceType.WEBSITE: WebLoader,
            SourceType.YOUTUBE: YouTubeLoader,
        }
        if registry_overrides:
            self._registry.update(registry_overrides)

    def register_loader(self, source_type: SourceType, loader_cls: Type[BaseLoader]) -> None:
        """Dynamically register or replace a loader class for a specific SourceType.

        Args:
            source_type (SourceType): The source classification enum item.
            loader_cls (Type[BaseLoader]): Subclass of `BaseLoader` responsible for loading.

        Raises:
            TypeError: If `loader_cls` is not a subclass of `BaseLoader`.
        """
        if not (isinstance(loader_cls, type) and issubclass(loader_cls, BaseLoader)):
            raise TypeError(f"loader_cls must be a subclass of BaseLoader, got {loader_cls}")
        self._registry[source_type] = loader_cls

    def detect_source(self, input_uri: str | Path) -> SourceDetectionResult:
        """Detect the source type of the provided file path or URL.

        Args:
            input_uri (str | Path): Local file path or network URL string.

        Returns:
            SourceDetectionResult: Strongly typed detection result.

        Raises:
            ValueError: If the source type cannot be identified (`SourceType.UNKNOWN`).
        """
        result = self.detector.detect(str(input_uri))
        if result.source_type == SourceType.UNKNOWN:
            raise ValueError(f"Unsupported or unknown source type for input URI: {input_uri}")
        return result

    def load(
        self,
        input_uri: str | Path,
        document_id: Optional[str] = None,
        loader_kwargs: Optional[Dict[str, Any]] = None,
    ) -> List[Document]:
        """Detect source type, load content via appropriate loader, normalize metadata, and return Documents.

        Args:
            input_uri (str | Path): Local file path or network URL string (`http`/`https`).
            document_id (Optional[str]): Unique document ID override. If omitted, the loader
                computes a deterministic ID based on the input path/URL.
            loader_kwargs (Optional[Dict[str, Any]]): Additional keyword arguments passed
                directly to the target loader constructor (e.g., `languages`, `timeout`).

        Returns:
            List[Document]: Normalized LangChain `Document` objects across all sources.

        Raises:
            ValueError: If the source type is unsupported or no registered loader exists.
            RuntimeError: If document extraction fails during loader execution.
        """
        detection = self.detect_source(input_uri)
        loader_cls = self._registry.get(detection.source_type)

        if not loader_cls:
            raise ValueError(
                f"No registered loader found for detected source type: {detection.source_type.value}"
            )

        kwargs = loader_kwargs or {}
        loader = loader_cls(str(input_uri), document_id=document_id, **kwargs)
        raw_docs = loader.load()

        default_doc_id = getattr(loader, "document_id", None) or "unknown-doc-id"
        normalized_docs = [
            self._normalize_metadata(doc, detection, default_doc_id) for doc in raw_docs
        ]
        return normalized_docs

    @staticmethod
    def _normalize_metadata(
        doc: Document,
        detection: SourceDetectionResult,
        default_doc_id: str,
    ) -> Document:
        """Inject standardized baseline metadata across all documents while preserving source specific keys."""
        metadata = dict(doc.metadata)

        # Baseline mandatory normalized fields
        metadata["document_id"] = metadata.get("document_id") or default_doc_id
        metadata["source_type"] = detection.source_type.value
        metadata["source_uri"] = detection.input_uri
        metadata["is_url"] = detection.is_url

        if "source_name" not in metadata or not metadata["source_name"]:
            metadata["source_name"] = (
                detection.metadata.get("domain")
                or detection.metadata.get("file_name")
                or detection.input_uri
            )

        doc.metadata = metadata
        return doc

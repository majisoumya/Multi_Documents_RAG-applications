"""
Text and Markdown file loader implementation.

Reads local `.txt` and `.md`/`.markdown` files with robust encoding fallback (`utf-8`,
`utf-8-sig`, `latin-1`), and returns standardized LangChain `Document` objects with metadata.
"""

import hashlib
from pathlib import Path
from typing import Iterator, Optional
from langchain_core.documents import Document

from src.ingestion.loaders.base import BaseLoader
from src.models.schemas import SourceType


class TextLoader(BaseLoader):
    """Loads plain text (`.txt`) and Markdown (`.md`) files into LangChain Document objects."""

    def __init__(
        self,
        file_path: str | Path,
        document_id: Optional[str] = None,
        source_type: Optional[SourceType] = None,
    ):
        """Initialize the TextLoader.

        Args:
            file_path (str | Path): Path to the `.txt` or `.md` file.
            document_id (Optional[str]): Unique identifier for the document.
            source_type (Optional[SourceType]): Explicit source type override (`TXT` vs `MARKDOWN`).
                If not provided, inferred from file extension.

        Raises:
            FileNotFoundError: If the specified file does not exist on disk.
        """
        self.file_path = Path(file_path).resolve()
        if not self.file_path.exists():
            raise FileNotFoundError(f"Text file not found: {self.file_path}")

        self.source_name = self.file_path.name
        self.document_id = document_id or self._generate_deterministic_id(self.file_path)

        if source_type:
            self.source_type = source_type.value
        else:
            ext = self.file_path.suffix.lower()
            if ext in (".md", ".markdown", ".mkd"):
                self.source_type = SourceType.MARKDOWN.value
            else:
                self.source_type = SourceType.TXT.value

    @staticmethod
    def _generate_deterministic_id(file_path: Path) -> str:
        """Generate a deterministic 16-character hex ID based on the file path."""
        path_bytes = str(file_path).encode("utf-8")
        return hashlib.sha256(path_bytes).hexdigest()[:16]

    def lazy_load(self) -> Iterator[Document]:
        """Read text content with encoding fallback and yield a LangChain Document.

        Yields:
            Document: LangChain Document containing full file content and metadata.

        Raises:
            RuntimeError: If the file cannot be read under any supported encoding.
        """
        encodings_to_try = ["utf-8", "utf-8-sig", "latin-1"]
        content: Optional[str] = None
        last_exc: Optional[Exception] = None

        for encoding in encodings_to_try:
            try:
                with open(self.file_path, "r", encoding=encoding) as f:
                    content = f.read()
                break
            except (UnicodeDecodeError, OSError) as exc:
                last_exc = exc

        if content is None:
            raise RuntimeError(f"Failed to read file {self.file_path} using encodings {encodings_to_try}: {last_exc}")

        clean_text = content.strip()
        if not clean_text:
            return

        metadata = {
            "source_type": self.source_type,
            "source_name": self.source_name,
            "document_id": self.document_id,
        }

        yield Document(
            page_content=clean_text,
            metadata=metadata,
        )

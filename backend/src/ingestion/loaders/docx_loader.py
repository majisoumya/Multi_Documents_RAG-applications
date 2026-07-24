"""
DOCX document loader implementation using `python-docx`.

Extracts headings, paragraphs, and tables in exact reading order while tracking
the active heading hierarchy to preserve document structure and section context.
Returns standardized LangChain `Document` objects with rich metadata (`source_type`,
`source_name`, `document_id`, `element_type`, `section_title`, `heading_hierarchy`).
"""

import hashlib
from pathlib import Path
from typing import Dict, Iterator, List, Optional
import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document

from src.ingestion.loaders.base import BaseLoader
from src.models.schemas import SourceType


class DOCXLoader(BaseLoader):
    """Loads DOCX files element-by-element (`Heading`, `Paragraph`, `Table`) into LangChain Documents."""

    def __init__(self, file_path: str | Path, document_id: Optional[str] = None):
        """Initialize the DOCXLoader.

        Args:
            file_path (str | Path): Absolute or relative path to the DOCX file.
            document_id (Optional[str]): Unique identifier for the document. If not provided,
                a deterministic SHA-256 hash of the normalized absolute file path is computed.

        Raises:
            FileNotFoundError: If the specified DOCX file path does not exist on disk.
        """
        self.file_path = Path(file_path).resolve()
        if not self.file_path.exists():
            raise FileNotFoundError(f"DOCX file not found: {self.file_path}")

        self.source_name = self.file_path.name
        self.document_id = document_id or self._generate_deterministic_id(self.file_path)

    @staticmethod
    def _generate_deterministic_id(file_path: Path) -> str:
        """Generate a deterministic 16-character hex ID based on the file path."""
        path_bytes = str(file_path).encode("utf-8")
        return hashlib.sha256(path_bytes).hexdigest()[:16]

    @staticmethod
    def _parse_heading_level(style_name: str) -> Optional[int]:
        """Determine numerical heading level from Word style name."""
        name = style_name.strip()
        if name.lower() == "title":
            return 0
        if name.lower() == "subtitle":
            return 1
        if name.lower().startswith("heading"):
            parts = name.split()
            if len(parts) >= 2 and parts[-1].isdigit():
                return int(parts[-1])
            return 1
        return None

    @staticmethod
    def _extract_table_text(table: Table) -> str:
        """Extract table cells into structured markdown-style text rows."""
        rows_text = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        return "\n".join(rows_text)

    def lazy_load(self) -> Iterator[Document]:
        """Extract headings, paragraphs, and tables in reading order, yielding LangChain Documents.

        Preserves document structure by dynamically updating `heading_stack` whenever a new
        heading is encountered. Every yielded element includes the current active heading hierarchy
        in its metadata (`section_title` and `heading_hierarchy`).

        Yields:
            Document: LangChain Document with exact element content and rich structural metadata.

        Raises:
            RuntimeError: If `python-docx` fails to open or parse the DOCX file.
        """
        try:
            doc = docx.Document(self.file_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to open DOCX file at {self.file_path}: {exc}") from exc

        heading_stack: Dict[int, str] = {}
        element_idx = 0

        # Traverse body XML children to guarantee exact reading order between paragraphs and tables
        for child in doc.element.body:
            if child.tag.endswith("p"):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue

                style_name = para.style.name if para.style else "Normal"
                heading_level = self._parse_heading_level(style_name)

                if heading_level is not None:
                    element_type = "heading"
                    # Prune stack entries at deeper or equal hierarchy levels
                    for level in list(heading_stack.keys()):
                        if level >= heading_level:
                            del heading_stack[level]
                    heading_stack[heading_level] = text
                else:
                    element_type = "paragraph"

            elif child.tag.endswith("tbl"):
                tbl = Table(child, doc)
                text = self._extract_table_text(tbl)
                if not text:
                    continue
                style_name = "Table"
                element_type = "table"
            else:
                continue

            element_idx += 1
            sorted_levels = sorted(heading_stack.keys())
            hierarchy = [heading_stack[level] for level in sorted_levels]
            section_title = hierarchy[-1] if hierarchy else ""

            metadata = {
                "source_type": SourceType.DOCX.value,
                "source_name": self.source_name,
                "document_id": self.document_id,
                "element_type": element_type,
                "element_index": element_idx,
                "style": style_name,
                "section_title": section_title,
                "heading_hierarchy": hierarchy,
            }

            yield Document(
                page_content=text,
                metadata=metadata,
            )

"""
Hierarchical and recursive document chunker implementation (`HierarchicalChunker`).

Preserves semantic structure by first splitting on Markdown heading hierarchies, then
falling back to recursive character splitting (`RecursiveCharacterTextSplitter`) for oversized sections.
Preserves parent metadata and injects standardized chunk identifiers and structural context.
"""

from typing import Any, Dict, List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from src.ingestion.chunkers.base import BaseChunker


class HierarchicalChunker(BaseChunker):
    """Splits documents hierarchically and recursively while preserving structure and metadata."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize the HierarchicalChunker.

        Args:
            chunk_size (int): Maximum character length of each chunk. Defaults to 1000.
            chunk_overlap (int): Number of characters to overlap between adjacent recursive chunks. Defaults to 200.

        Raises:
            ValueError: If `chunk_size` <= 0 or `chunk_overlap` < 0 or `chunk_overlap` >= `chunk_size`.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be >= 0 and < chunk_size ({chunk_size})")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Headers to split on for hierarchical structure extraction
        self._headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
            ("####", "Header 4"),
        ]
        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self._headers_to_split_on,
            strip_headers=False,
        )
        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, doc: Document, start_index: int = 0) -> List[Document]:
        """Split a single LangChain Document into structural and recursive chunks with rich metadata.

        Args:
            doc (Document): Input parent Document.

        Returns:
            List[Document]: List of chunk Documents.
        """
        if not doc or not doc.page_content or not doc.page_content.strip():
            return []

        parent_meta = dict(doc.metadata)

        # 1. Hierarchical splitting on Markdown headings where possible
        # Check if the document contains Markdown heading syntax before running splitter
        has_md_headers = any(
            line.lstrip().startswith(tuple(h[0] for h in self._headers_to_split_on))
            for line in doc.page_content.splitlines()
        )

        if has_md_headers:
            structural_docs = self._markdown_splitter.split_text(doc.page_content)
        else:
            structural_docs = [Document(page_content=doc.page_content, metadata={})]

        # 2. Recursive fallback for sections that exceed chunk_size
        raw_chunks: List[Document] = []
        for sub_doc in structural_docs:
            if len(sub_doc.page_content) <= self.chunk_size:
                raw_chunks.append(sub_doc)
            else:
                recursed = self._recursive_splitter.split_documents([sub_doc])
                raw_chunks.extend(recursed)

        # 3. Inject and preserve metadata across all generated chunks
        final_chunks: List[Document] = []
        doc_id = str(parent_meta.get("document_id", "unknown-doc-id"))

        for idx, raw_chunk in enumerate(raw_chunks, start=start_index):
            chunk_meta = dict(parent_meta)
            sub_meta = dict(raw_chunk.metadata)

            parent_section = self._derive_parent_section(parent_meta, sub_meta)
            source_location = self._derive_source_location(parent_meta, sub_meta)

            chunk_meta["document_id"] = doc_id
            chunk_meta["chunk_id"] = f"{doc_id}_chunk_{idx}"
            chunk_meta["parent_section"] = parent_section
            chunk_meta["source_type"] = str(parent_meta.get("source_type", "unknown")).lower()
            chunk_meta["source_location"] = source_location

            final_chunks.append(
                Document(
                    page_content=raw_chunk.page_content.strip(),
                    metadata=chunk_meta,
                )
            )

        return final_chunks

    @staticmethod
    def _derive_parent_section(parent_meta: Dict[str, Any], sub_meta: Dict[str, Any]) -> str:
        """Derive meaningful parent section title using both local headings and parent hierarchy."""
        local_headers = [
            str(sub_meta[k])
            for k in ("Header 1", "Header 2", "Header 3", "Header 4")
            if k in sub_meta and sub_meta[k]
        ]
        parent_hierarchy = parent_meta.get("heading_hierarchy")

        if isinstance(parent_hierarchy, list) and parent_hierarchy:
            parent_str = " > ".join(str(h) for h in parent_hierarchy if h)
            if local_headers:
                local_str = " > ".join(local_headers)
                return f"{parent_str} > {local_str}" if parent_str else local_str
            return parent_str or "Main Document"

        if local_headers:
            return " > ".join(local_headers)

        if parent_meta.get("section_title"):
            return str(parent_meta["section_title"])
        if parent_meta.get("title"):
            return str(parent_meta["title"])
        if parent_meta.get("source_name"):
            return str(parent_meta["source_name"])
        return "Main Document"

    @staticmethod
    def _derive_source_location(parent_meta: Dict[str, Any], sub_meta: Dict[str, Any]) -> str:
        """Derive context-aware source location string based on source type and metadata."""
        source_type = str(parent_meta.get("source_type", "")).lower()

        if source_type == "pdf" or "page_number" in parent_meta:
            page = parent_meta.get("page_number", "unknown")
            return f"Page {page}"

        if source_type == "docx":
            hierarchy = parent_meta.get("heading_hierarchy")
            if isinstance(hierarchy, list) and hierarchy:
                return f"Section: {' > '.join(str(h) for h in hierarchy if h)}"
            return str(parent_meta.get("section_title", "DOCX Paragraph"))

        if source_type == "youtube" or ("start_time" in parent_meta and "end_time" in parent_meta):
            start = parent_meta.get("start_time", 0.0)
            end = parent_meta.get("end_time", 0.0)
            return f"{start}s - {end}s"

        if source_type == "website" or "url" in parent_meta:
            return str(parent_meta.get("url", "Website"))

        return str(
            parent_meta.get("source_name") or parent_meta.get("source_uri") or "Document"
        )

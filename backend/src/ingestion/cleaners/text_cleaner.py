"""
Document cleaning and normalization implementation (`DocumentCleaner`).

Removes excessive whitespace and duplicate blank lines, normalizes Unicode text (NFC),
and cleans invisible control characters while strictly preserving metadata, headings,
markdown tables, and fenced code blocks.
"""

import re
import unicodedata
from typing import List
from langchain_core.documents import Document

from src.ingestion.cleaners.base import BaseCleaner


class DocumentCleaner(BaseCleaner):
    """Cleans and normalizes text content while protecting code blocks and metadata."""

    # Zero-width spaces and BOM sequences to strip outside code blocks
    ZERO_WIDTH_PATTERN = re.compile(r"[\u200b\u200c\u200d\ufeff]")

    # Pattern to identify list items or numbered items
    LIST_ITEM_PATTERN = re.compile(r"^\s*([-*+]|\d+\.)\s+")

    def clean(self, doc: Document) -> Document:
        """Clean whitespace, blank lines, and Unicode issues while preserving structure.

        Args:
            doc (Document): Input LangChain Document.

        Returns:
            Document: Cleaned LangChain Document with identical metadata dictionary.
        """
        if not doc or not doc.page_content:
            return Document(page_content="", metadata=dict(doc.metadata) if doc else {})

        metadata = dict(doc.metadata)
        raw_text = doc.page_content

        lines = raw_text.splitlines()
        cleaned_lines: List[str] = []
        in_code_block = False

        for line in lines:
            stripped = line.strip()

            # Check if line toggles a fenced code block (` ``` ` or ` ~~~ `)
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_code_block = not in_code_block
                cleaned_lines.append(line.rstrip("\r"))
                continue

            # If inside code block, preserve indentation, spacing, and formatting exactly
            if in_code_block:
                cleaned_lines.append(line.rstrip("\r"))
                continue

            # 1. Unicode Normalization (NFC composed form)
            line_clean = unicodedata.normalize("NFC", line)

            # 2. Remove zero-width spaces and control markers
            line_clean = self.ZERO_WIDTH_PATTERN.sub("", line_clean)

            # 3. Replace non-breaking spaces with standard horizontal space
            line_clean = line_clean.replace("\u00a0", " ")

            # 4. Strip trailing whitespace from the end of the line
            line_clean = line_clean.rstrip()

            # 5. Check if the line is structural: heading, table row, or list item
            is_heading = line_clean.lstrip().startswith("#")
            is_table_row = line_clean.lstrip().startswith("|") and "|" in line_clean.lstrip()[1:]
            is_list_item = bool(self.LIST_ITEM_PATTERN.match(line_clean))

            if is_heading or is_table_row or is_list_item:
                # Preserve horizontal spacing structure for tables, lists, and headings
                cleaned_lines.append(line_clean)
            else:
                # For normal narrative text, strip leading/trailing spaces and collapse multiple horizontal spaces
                line_collapsed = re.sub(r"[ \t]+", " ", line_clean.strip())
                cleaned_lines.append(line_collapsed)

        # 6. Join lines and collapse 3 or more consecutive newlines into exactly 2 (\n\n)
        joined_text = "\n".join(cleaned_lines)
        final_text = re.sub(r"\n{3,}", "\n\n", joined_text).strip()

        return Document(
            page_content=final_text,
            metadata=metadata,
        )

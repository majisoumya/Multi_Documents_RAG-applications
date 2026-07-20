"""
Source detector module for classifying input URIs (local file paths or network URLs).

Analyzes the input string to detect the exact `SourceType` (PDF, DOCX, TXT, Markdown,
YouTube URL, or Website URL) and extracts preliminary structural metadata without
loading or processing the underlying content.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from src.models.schemas import SourceDetectionResult, SourceType


class SourceDetector:
    """Classifies file paths and URLs into strongly typed SourceDetectionResult objects."""

    # Set of domains identified as YouTube services
    YOUTUBE_DOMAINS = {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }

    # Mapping of file extensions to SourceType
    EXTENSION_MAP = {
        ".pdf": SourceType.PDF,
        ".docx": SourceType.DOCX,
        ".doc": SourceType.DOCX,
        ".txt": SourceType.TXT,
        ".md": SourceType.MARKDOWN,
        ".markdown": SourceType.MARKDOWN,
        ".mkd": SourceType.MARKDOWN,
    }

    @classmethod
    def detect(cls, input_uri: str) -> SourceDetectionResult:
        """Analyze the given input string and return a strongly typed detection result.

        Args:
            input_uri (str): Local file path or network URL.

        Returns:
            SourceDetectionResult: Strongly typed object indicating source type, whether
                it is a URL, and any extracted metadata (such as video ID or file extension).
        """
        if not input_uri or not input_uri.strip():
            return SourceDetectionResult(
                source_type=SourceType.UNKNOWN,
                input_uri=input_uri,
                is_url=False,
                metadata={"error": "Empty input URI"},
            )

        cleaned_uri = input_uri.strip()
        is_url, parsed_url = cls._is_network_url(cleaned_uri)

        if is_url and parsed_url:
            return cls._detect_url(cleaned_uri, parsed_url)
        else:
            return cls._detect_local_file(cleaned_uri)

    @classmethod
    def _is_network_url(cls, uri: str) -> Tuple[bool, Optional[Any]]:
        """Check if URI is an HTTP/HTTPS network URL."""
        try:
            parsed = urlparse(uri)
            if parsed.scheme in ("http", "https") and parsed.netloc:
                return True, parsed
        except Exception:
            pass
        return False, None

    @classmethod
    def _extract_youtube_video_id(cls, uri: str, parsed: Any) -> Optional[str]:
        """Extract YouTube video ID from various YouTube URL formats."""
        domain = parsed.netloc.lower()
        path = parsed.path
        query = parse_qs(parsed.query)

        # Standard: https://www.youtube.com/watch?v=VIDEO_ID
        if "v" in query and query["v"]:
            return query["v"][0]

        # Shortened: https://youtu.be/VIDEO_ID
        if "youtu.be" in domain:
            parts = [p for p in path.split("/") if p]
            if parts:
                return parts[0]

        # Embeds or Shorts: https://www.youtube.com/embed/VIDEO_ID or /shorts/VIDEO_ID
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("embed", "shorts", "v", "live"):
            return parts[1]

        return None

    @classmethod
    def _detect_url(cls, uri: str, parsed: Any) -> SourceDetectionResult:
        """Classify a network URL into YouTube, downloadable document, or general Website."""
        domain = parsed.netloc.lower()
        path = parsed.path.lower()
        metadata = {
            "scheme": parsed.scheme,
            "domain": domain,
            "path": parsed.path,
        }

        # 1. Check if it is a YouTube URL
        if any(domain == yt_domain or domain.endswith("." + yt_domain) for yt_domain in cls.YOUTUBE_DOMAINS):
            video_id = cls._extract_youtube_video_id(uri, parsed)
            if video_id:
                metadata["video_id"] = video_id
            return SourceDetectionResult(
                source_type=SourceType.YOUTUBE,
                input_uri=uri,
                is_url=True,
                metadata=metadata,
            )

        # 2. Check if the URL points directly to a supported document file extension
        ext = os.path.splitext(path)[1]
        if ext in cls.EXTENSION_MAP:
            detected_type = cls.EXTENSION_MAP[ext]
            metadata["extension"] = ext
            metadata["file_name"] = os.path.basename(path)
            return SourceDetectionResult(
                source_type=detected_type,
                input_uri=uri,
                is_url=True,
                metadata=metadata,
            )

        # 3. Default to Website URL
        return SourceDetectionResult(
            source_type=SourceType.WEBSITE,
            input_uri=uri,
            is_url=True,
            metadata=metadata,
        )

    @classmethod
    def _detect_local_file(cls, path_str: str) -> SourceDetectionResult:
        """Classify a local filesystem path based on its file extension."""
        path_obj = Path(path_str)
        ext = path_obj.suffix.lower()
        file_name = path_obj.name

        metadata = {
            "extension": ext,
            "file_name": file_name,
        }

        detected_type = cls.EXTENSION_MAP.get(ext, SourceType.UNKNOWN)

        return SourceDetectionResult(
            source_type=detected_type,
            input_uri=path_str,
            is_url=False,
            metadata=metadata,
        )

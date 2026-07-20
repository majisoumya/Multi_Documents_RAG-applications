"""
Unit tests for the SourceDetector module (`src/ingestion/source_detector.py`).

Verifies classification of local file paths and network URLs into exact
strongly typed `SourceDetectionResult` objects without loading file content.
"""

import pytest
from src.ingestion.source_detector import SourceDetector
from src.models.schemas import SourceType, SourceDetectionResult


def test_detect_local_pdf():
    result = SourceDetector.detect("C:/Users/docs/report.pdf")
    assert isinstance(result, SourceDetectionResult)
    assert result.source_type == SourceType.PDF
    assert result.is_url is False
    assert result.metadata["extension"] == ".pdf"
    assert result.metadata["file_name"] == "report.pdf"


def test_detect_local_docx():
    result = SourceDetector.detect("./documents/summary.docx")
    assert result.source_type == SourceType.DOCX
    assert result.is_url is False
    assert result.metadata["extension"] == ".docx"
    assert result.metadata["file_name"] == "summary.docx"


def test_detect_local_txt():
    result = SourceDetector.detect("notes.txt")
    assert result.source_type == SourceType.TXT
    assert result.is_url is False
    assert result.metadata["extension"] == ".txt"


def test_detect_local_markdown():
    for uri in ("README.md", "guide.markdown", "notes.mkd"):
        result = SourceDetector.detect(uri)
        assert result.source_type == SourceType.MARKDOWN
        assert result.is_url is False


def test_detect_local_unknown_extension():
    result = SourceDetector.detect("archive.zip")
    assert result.source_type == SourceType.UNKNOWN
    assert result.is_url is False
    assert result.metadata["extension"] == ".zip"


def test_detect_youtube_standard_url():
    result = SourceDetector.detect("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert result.source_type == SourceType.YOUTUBE
    assert result.is_url is True
    assert result.metadata["video_id"] == "dQw4w9WgXcQ"
    assert result.metadata["domain"] == "www.youtube.com"


def test_detect_youtube_shortened_url():
    result = SourceDetector.detect("https://youtu.be/dQw4w9WgXcQ?t=10s")
    assert result.source_type == SourceType.YOUTUBE
    assert result.is_url is True
    assert result.metadata["video_id"] == "dQw4w9WgXcQ"


def test_detect_youtube_shorts_url():
    result = SourceDetector.detect("https://www.youtube.com/shorts/abc123XYZ")
    assert result.source_type == SourceType.YOUTUBE
    assert result.is_url is True
    assert result.metadata["video_id"] == "abc123XYZ"


def test_detect_website_url():
    result = SourceDetector.detect("https://example.com/blog/article-title")
    assert result.source_type == SourceType.WEBSITE
    assert result.is_url is True
    assert result.metadata["domain"] == "example.com"
    assert result.metadata["path"] == "/blog/article-title"


def test_detect_document_over_url():
    # A PDF hosted at a web address should be detected as PDF with is_url=True
    result = SourceDetector.detect("https://arxiv.org/pdf/2401.12345.pdf")
    assert result.source_type == SourceType.PDF
    assert result.is_url is True
    assert result.metadata["extension"] == ".pdf"
    assert result.metadata["file_name"] == "2401.12345.pdf"


def test_detect_empty_or_invalid_uri():
    result = SourceDetector.detect("")
    assert result.source_type == SourceType.UNKNOWN
    assert result.is_url is False

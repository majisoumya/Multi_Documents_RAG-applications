"""
Unit tests for the YouTubeLoader component (`src/ingestion/loaders/youtube_loader.py`).

Verifies video ID extraction from various URL structures, timestamp preservation (`start_time`,
`end_time`), time-interval grouping, clickable timestamped `source_url` generation, and robust
handling of disabled/unavailable transcripts and network errors using `unittest.mock`.
"""

from unittest.mock import MagicMock, patch
import pytest
from langchain_core.documents import Document
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

from src.ingestion.loaders.youtube_loader import YouTubeLoader
from src.models.schemas import SourceType


@pytest.fixture
def sample_transcript_data() -> list[dict]:
    """Fixture returning sample raw transcript segments spanning across two 60s grouping windows."""
    return [
        {"text": "Welcome to deep learning.", "start": 0.0, "duration": 5.0},
        {"text": "In this video we study vector databases.", "start": 5.0, "duration": 10.0},
        {"text": "Embedding models convert text to high dimensional vectors.", "start": 20.0, "duration": 15.0},
        # Next item occurs after 60 seconds from block start (0.0s), triggering a new chunk group
        {"text": "Now let us examine reciprocal rank fusion.", "start": 65.0, "duration": 8.0},
        {"text": "Thank you for watching.", "start": 75.0, "duration": 4.0},
    ]


def test_youtube_loader_extract_video_id():
    assert YouTubeLoader.extract_video_id("https://www.youtube.com/watch?v=abc123XYZ00") == "abc123XYZ00"
    assert YouTubeLoader.extract_video_id("https://youtu.be/abc123XYZ00") == "abc123XYZ00"
    assert YouTubeLoader.extract_video_id("https://www.youtube.com/embed/abc123XYZ00") == "abc123XYZ00"
    assert YouTubeLoader.extract_video_id("https://www.youtube.com/shorts/abc123XYZ00") == "abc123XYZ00"
    assert YouTubeLoader.extract_video_id("https://m.youtube.com/watch?v=abc123XYZ00&feature=share") == "abc123XYZ00"


def test_youtube_loader_initialization_and_deterministic_id():
    loader1 = YouTubeLoader("https://www.youtube.com/watch?v=testVideoId")
    loader2 = YouTubeLoader("https://youtu.be/testVideoId")

    assert loader1.video_id == "testVideoId"
    assert loader1.document_id == loader2.document_id
    assert len(loader1.document_id) == 16


def test_youtube_loader_custom_document_id():
    loader = YouTubeLoader("https://youtu.be/testVideoId", document_id="custom-yt-id-999")
    assert loader.document_id == "custom-yt-id-999"


def test_youtube_loader_invalid_url():
    with pytest.raises(ValueError, match="Invalid YouTube URL or cannot extract video ID"):
        YouTubeLoader("https://example.com/not-a-youtube-video")


@patch("src.ingestion.loaders.youtube_loader.YouTubeTranscriptApi.fetch")
@patch.object(YouTubeLoader, "_fetch_video_title")
def test_youtube_loader_lazy_load_grouped_chunks(
    mock_title: MagicMock,
    mock_fetch: MagicMock,
    sample_transcript_data: list[dict],
):
    mock_title.return_value = "Vector Database Architecture Tutorial"
    mock_fetch.return_value = sample_transcript_data

    loader = YouTubeLoader("https://www.youtube.com/watch?v=dQw4w9WgXcQ", chunk_duration_seconds=60.0)
    docs = loader.load()

    assert len(docs) == 2

    # First grouped chunk (0.0s -> 35.0s)
    doc0 = docs[0]
    assert isinstance(doc0, Document)
    assert "Welcome to deep learning. In this video we study vector databases." in doc0.page_content
    assert doc0.metadata["source_type"] == SourceType.YOUTUBE.value
    assert doc0.metadata["video_id"] == "dQw4w9WgXcQ"
    assert doc0.metadata["title"] == "Vector Database Architecture Tutorial"
    assert doc0.metadata["source_name"] == "Vector Database Architecture Tutorial"
    assert doc0.metadata["start_time"] == 0.0
    assert doc0.metadata["end_time"] == 35.0
    assert doc0.metadata["source_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=0s"
    assert doc0.metadata["document_id"] == loader.document_id

    # Second grouped chunk (65.0s -> 79.0s)
    doc1 = docs[1]
    assert "Now let us examine reciprocal rank fusion. Thank you for watching." in doc1.page_content
    assert doc1.metadata["start_time"] == 65.0
    assert doc1.metadata["end_time"] == 79.0
    assert doc1.metadata["source_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=65s"


@patch("src.ingestion.loaders.youtube_loader.YouTubeTranscriptApi.fetch")
@patch.object(YouTubeLoader, "_fetch_video_title")
def test_youtube_loader_raw_segments_mode(
    mock_title: MagicMock,
    mock_fetch: MagicMock,
    sample_transcript_data: list[dict],
):
    mock_title.return_value = "Vector Database Architecture Tutorial"
    mock_fetch.return_value = sample_transcript_data

    loader = YouTubeLoader("https://www.youtube.com/watch?v=dQw4w9WgXcQ", chunk_duration_seconds=0.0)
    docs = loader.load()

    assert len(docs) == 5
    assert docs[0].page_content == "Welcome to deep learning."
    assert docs[0].metadata["start_time"] == 0.0
    assert docs[0].metadata["end_time"] == 5.0
    assert docs[0].metadata["source_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=0s"


@patch("src.ingestion.loaders.youtube_loader.YouTubeTranscriptApi.fetch")
@patch.object(YouTubeLoader, "_fetch_video_title")
def test_youtube_loader_transcripts_disabled(mock_title: MagicMock, mock_fetch: MagicMock):
    mock_title.return_value = "No Caps Video"
    mock_fetch.side_effect = TranscriptsDisabled("dQw4w9WgXcQ")

    loader = YouTubeLoader("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    with pytest.raises(RuntimeError, match="Transcripts are disabled for YouTube video"):
        loader.load()


@patch("src.ingestion.loaders.youtube_loader.YouTubeTranscriptApi.fetch")
@patch.object(YouTubeLoader, "_fetch_video_title")
def test_youtube_loader_no_transcript_found(mock_title: MagicMock, mock_fetch: MagicMock):
    mock_title.return_value = "Foreign Video"
    mock_fetch.side_effect = NoTranscriptFound("dQw4w9WgXcQ", ["en"], ())

    loader = YouTubeLoader("https://www.youtube.com/watch?v=dQw4w9WgXcQ", languages=["en"])
    with pytest.raises(RuntimeError, match="No transcript found in languages"):
        loader.load()


@patch("src.ingestion.loaders.youtube_loader.YouTubeTranscriptApi.fetch")
@patch.object(YouTubeLoader, "_fetch_video_title")
def test_youtube_loader_video_unavailable(mock_title: MagicMock, mock_fetch: MagicMock):
    mock_title.return_value = "Private Video"
    mock_fetch.side_effect = VideoUnavailable("dQw4w9WgXcQ")

    loader = YouTubeLoader("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    with pytest.raises(RuntimeError, match="YouTube video is unavailable or private"):
        loader.load()

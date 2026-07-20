"""
YouTube video transcript loader implementation using `youtube-transcript-api`.

Extracts video ID, fetches video title and closed-caption transcripts, groups segments
into time intervals while preserving `start_time` and `end_time` timestamps, and returns
standardized LangChain `Document` objects with clickable timestamped `source_url` links.
"""

import hashlib
from typing import Iterator, List, Optional
from urllib.parse import parse_qs, urlparse
import httpx
from langchain_core.documents import Document
from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

from src.ingestion.loaders.base import BaseLoader
from src.models.schemas import SourceType


class YouTubeLoader(BaseLoader):
    """Loads YouTube video transcripts into timestamp-grouped LangChain Document objects."""

    def __init__(
        self,
        url: str,
        document_id: Optional[str] = None,
        languages: Optional[List[str]] = None,
        chunk_duration_seconds: float = 60.0,
    ):
        """Initialize the YouTubeLoader.

        Args:
            url (str): YouTube video URL (`watch?v=`, `youtu.be/`, `/shorts/`, `/embed/`).
            document_id (Optional[str]): Unique identifier for the document. If not provided,
                a deterministic SHA-256 hash of the extracted `video_id` is computed.
            languages (Optional[List[str]]): Preferred transcript languages (`["en", "en-US"]`).
            chunk_duration_seconds (float): Time window in seconds for grouping short caption
                segments into coherent paragraphs (`60.0` default). If `<= 0`, yields per raw segment.

        Raises:
            ValueError: If the provided URL is malformed or no valid video ID can be extracted.
        """
        self.url = url.strip()
        self.languages = languages or ["en", "en-US", "en-GB"]
        self.chunk_duration_seconds = chunk_duration_seconds

        video_id = self.extract_video_id(self.url)
        if not video_id:
            raise ValueError(f"Invalid YouTube URL or cannot extract video ID: {url}")
        self.video_id = video_id

        self.document_id = document_id or self._generate_deterministic_id(self.video_id)

    @staticmethod
    def _generate_deterministic_id(video_id: str) -> str:
        """Generate a deterministic 16-character hex ID based on the video ID."""
        return hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def extract_video_id(url: str) -> Optional[str]:
        """Extract the 11-character YouTube video ID from various URL structures."""
        try:
            parsed = urlparse(url)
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
        except Exception:
            pass
        return None

    def _fetch_video_title(self) -> str:
        """Fetch the video title via public YouTube oEmbed endpoint (or fallback gracefully)."""
        oembed_url = f"https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v={self.video_id}&format=json"
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(oembed_url)
                if response.status_code == 200:
                    data = response.json()
                    title = data.get("title", "").strip()
                    if title:
                        return title
        except Exception:
            pass
        return f"YouTube Video {self.video_id}"

    def lazy_load(self) -> Iterator[Document]:
        """Retrieve transcript, group captions by time intervals, and yield LangChain Documents.

        Yields:
            Document: LangChain Document containing grouped transcript text and timestamps:
                (`video_id`, `title`, `start_time`, `end_time`, `source_url`, `source_type`).

        Raises:
            RuntimeError: If transcripts are disabled, unavailable, or network errors occur.
        """
        title = self._fetch_video_title()

        try:
            api = YouTubeTranscriptApi()
            fetched = api.fetch(self.video_id, languages=self.languages)
            raw_transcript = (
                fetched.to_raw_data() if hasattr(fetched, "to_raw_data") else list(fetched)
            )
        except TranscriptsDisabled as exc:
            raise RuntimeError(f"Transcripts are disabled for YouTube video: {self.video_id}") from exc
        except NoTranscriptFound as exc:
            raise RuntimeError(
                f"No transcript found in languages {self.languages} for video: {self.video_id}"
            ) from exc
        except VideoUnavailable as exc:
            raise RuntimeError(f"YouTube video is unavailable or private: {self.video_id}") from exc
        except Exception as exc:
            raise RuntimeError(
                f"Failed to retrieve transcript for YouTube video {self.video_id}: {exc}"
            ) from exc

        if not raw_transcript:
            return

        if self.chunk_duration_seconds <= 0:
            # Yield every raw segment individually
            for item in raw_transcript:
                text = item.get("text", "").strip().replace("\n", " ")
                if not text:
                    continue
                start = float(item.get("start", 0.0))
                duration = float(item.get("duration", 0.0))
                end = start + duration
                source_url = f"https://www.youtube.com/watch?v={self.video_id}&t={int(start)}s"

                metadata = {
                    "source_type": SourceType.YOUTUBE.value,
                    "source_name": title,
                    "title": title,
                    "video_id": self.video_id,
                    "start_time": round(start, 2),
                    "end_time": round(end, 2),
                    "source_url": source_url,
                    "document_id": self.document_id,
                }
                yield Document(page_content=text, metadata=metadata)
            return

        # Group short segments into blocks of up to `chunk_duration_seconds`
        current_block: List[dict] = []
        block_start = 0.0

        for item in raw_transcript:
            start = float(item.get("start", 0.0))
            if not current_block:
                block_start = start
                current_block.append(item)
            elif start - block_start < self.chunk_duration_seconds:
                current_block.append(item)
            else:
                yield self._build_grouped_document(current_block, title)
                current_block = [item]
                block_start = start

        if current_block:
            yield self._build_grouped_document(current_block, title)

    def _build_grouped_document(self, block: List[dict], title: str) -> Document:
        """Combine a list of raw transcript items into a single coherent Document object."""
        start_time = float(block[0].get("start", 0.0))
        last_item = block[-1]
        end_time = float(last_item.get("start", 0.0)) + float(last_item.get("duration", 0.0))

        texts = [item.get("text", "").strip().replace("\n", " ") for item in block if item.get("text", "").strip()]
        combined_text = " ".join(texts)

        source_url = f"https://www.youtube.com/watch?v={self.video_id}&t={int(start_time)}s"

        metadata = {
            "source_type": SourceType.YOUTUBE.value,
            "source_name": title,
            "title": title,
            "video_id": self.video_id,
            "start_time": round(start_time, 2),
            "end_time": round(end_time, 2),
            "source_url": source_url,
            "document_id": self.document_id,
        }

        return Document(page_content=combined_text, metadata=metadata)

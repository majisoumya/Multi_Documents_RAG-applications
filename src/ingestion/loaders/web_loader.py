"""
Web page document loader implementation using `httpx` and `BeautifulSoup4`.

Fetches web pages, extracts main textual content while stripping navigation menus,
scripts, styles, advertisements, footers, and boilerplate HTML, and returns standardized
LangChain `Document` objects with rich metadata (`source_type`, `title`, `url`, `document_id`).
"""

import hashlib
import re
from typing import Iterator, Optional
from urllib.parse import urlparse
from bs4 import BeautifulSoup
import httpx
from langchain_core.documents import Document

from src.ingestion.loaders.base import BaseLoader
from src.models.schemas import SourceType


class WebLoader(BaseLoader):
    """Loads and cleans web pages (`http`/`https`) into LangChain Document objects."""

    USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 RAGBot/1.0"
    )

    def __init__(
        self,
        url: str,
        document_id: Optional[str] = None,
        timeout: float = 10.0,
    ):
        """Initialize the WebLoader.

        Args:
            url (str): The HTTP or HTTPS URL to fetch and ingest.
            document_id (Optional[str]): Unique identifier for the document. If not provided,
                a deterministic SHA-256 hash of the normalized URL is computed.
            timeout (float): Request waiting timeout in seconds (`10.0` default).

        Raises:
            ValueError: If the provided URL is malformed or missing `http`/`https` scheme.
        """
        cleaned_url = url.strip()
        parsed = urlparse(cleaned_url)
        if not parsed.scheme in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid or malformed URL: {url}")

        self.url = cleaned_url
        self.timeout = timeout
        self.document_id = document_id or self._generate_deterministic_id(self.url)

    @staticmethod
    def _generate_deterministic_id(url: str) -> str:
        """Generate a deterministic 16-character hex ID based on the normalized URL."""
        url_bytes = url.lower().strip().encode("utf-8")
        return hashlib.sha256(url_bytes).hexdigest()[:16]

    def _fetch_page_html(self) -> str:
        """Fetch raw HTML content from the target URL using httpx.

        Returns:
            str: Raw HTML body string.

        Raises:
            TimeoutError: If the request exceeds the configured timeout duration.
            RuntimeError: If HTTP status errors (`4xx`, `5xx`) or connection errors occur.
        """
        headers = {"User-Agent": self.USER_AGENT}
        try:
            with httpx.Client(timeout=self.timeout, follow_redirects=True, headers=headers) as client:
                response = client.get(self.url)
                response.raise_for_status()
                return response.text
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"Timeout ({self.timeout}s) exceeded while fetching URL: {self.url}") from exc
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"HTTP error {exc.response.status_code} encountered while fetching URL: {self.url}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(f"Network request failed for URL {self.url}: {exc}") from exc

    def _clean_and_extract_content(self, html_content: str) -> tuple[str, str]:
        """Strip boilerplate HTML, navigation, scripts, styles, and ads, returning clean text and title.

        Args:
            html_content (str): Raw HTML document string.

        Returns:
            tuple[str, str]: A tuple of (`clean_text`, `title`).

        Raises:
            RuntimeError: If after cleaning, the extracted textual content is completely empty.
        """
        soup = BeautifulSoup(html_content, "html.parser")

        # 1. Extract title before stripping structural elements
        title_tag = soup.find("title")
        if title_tag and title_tag.get_text(strip=True):
            title = title_tag.get_text(strip=True)
        elif soup.find("h1") and soup.find("h1").get_text(strip=True):
            title = soup.find("h1").get_text(strip=True)
        else:
            title = self.url

        # 2. Decompose strictly non-content HTML tags
        unwanted_tags = [
            "script", "style", "nav", "footer", "header", "aside",
            "noscript", "iframe", "svg", "canvas", "form", "button"
        ]
        for tag in soup.find_all(unwanted_tags):
            tag.decompose()

        # 3. Decompose elements matching common advertisement, sidebar, menu, cookie patterns
        ad_pattern = re.compile(
            r"ad(-|_|s|$)|advert|banner|sidebar|cookie|popup|menu|nav|social|share|comment|sponsor",
            re.IGNORECASE
        )
        for elem in soup.find_all(attrs={"class": ad_pattern}):
            elem.decompose()
        for elem in soup.find_all(attrs={"id": ad_pattern}):
            elem.decompose()

        # 4. Target semantic main containers if present (`<article>`, `<main>`, `<div role="main">`)
        main_container = (
            soup.find("article")
            or soup.find("main")
            or soup.find(attrs={"role": "main"})
            or soup.body
            or soup
        )

        # 5. Extract text with line breaks between block elements
        raw_text = main_container.get_text(separator="\n", strip=True)

        # 6. Normalize whitespace and collapse excessive linebreaks
        clean_text = re.sub(r"\n{3,}", "\n\n", raw_text).strip()

        if not clean_text:
            raise RuntimeError(f"Extracted main content from URL {self.url} is empty.")

        return clean_text, title

    def lazy_load(self) -> Iterator[Document]:
        """Fetch URL, extract main text, and yield a LangChain Document with rich metadata.

        Yields:
            Document: LangChain Document containing `page_content` and `metadata`.

        Raises:
            ValueError: If the URL is invalid.
            TimeoutError: If fetching the URL times out.
            RuntimeError: If HTTP errors occur or extracted text is empty.
        """
        html_content = self._fetch_page_html()
        clean_text, title = self._clean_and_extract_content(html_content)

        metadata = {
            "source_type": SourceType.WEBSITE.value,
            "source_name": title,
            "title": title,
            "url": self.url,
            "document_id": self.document_id,
        }

        yield Document(
            page_content=clean_text,
            metadata=metadata,
        )

"""
Unit tests for the WebLoader component (`src/ingestion/loaders/web_loader.py`).

Verifies HTML fetching, boilerplate/ad stripping, title/URL metadata extraction,
and robust handling of invalid URLs, timeouts, HTTP errors, and empty pages using `unittest.mock`.
"""

from unittest.mock import MagicMock, patch
import httpx
import pytest
from langchain_core.documents import Document

from src.ingestion.loaders.web_loader import WebLoader
from src.models.schemas import SourceType


@pytest.fixture
def sample_raw_html() -> str:
    """Fixture returning sample HTML containing navigation, scripts, ads, and main content."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Tech Blog - Understanding Vector Retrieval</title>
        <script>console.log("Analytics tracker code");</script>
        <style>body { font-family: Arial; }</style>
    </head>
    <body>
        <nav class="main-nav">
            <ul><li>Home</li><li>About</li><li>Contact</li></ul>
        </nav>
        <header>Header content that should be stripped.</header>
        <div class="ad-banner" id="advert-top">Check out our special discount promo!</div>
        <aside class="sidebar">Related posts and social share links.</aside>
        
        <article>
            <h1>Understanding Vector Retrieval</h1>
            <p>Hybrid search combines dense vector embeddings with sparse BM25 keyword matching.</p>
            <p>Reciprocal Rank Fusion (RRF) merges the two rankings for optimal precision.</p>
        </article>
        
        <div class="cookie-popup">We use cookies to improve experience.</div>
        <footer>Copyright 2026 Tech Blog Inc. All rights reserved.</footer>
    </body>
    </html>
    """


def test_web_loader_initialization_and_deterministic_id():
    loader1 = WebLoader("https://example.com/article/1")
    loader2 = WebLoader("https://example.com/article/1")

    assert loader1.url == "https://example.com/article/1"
    assert loader1.document_id == loader2.document_id
    assert len(loader1.document_id) == 16


def test_web_loader_custom_document_id():
    loader = WebLoader("https://example.com/article/2", document_id="custom-web-id-555")
    assert loader.document_id == "custom-web-id-555"


def test_web_loader_invalid_url_scheme():
    with pytest.raises(ValueError, match="Invalid or malformed URL"):
        WebLoader("ftp://example.com/resource")

    with pytest.raises(ValueError, match="Invalid or malformed URL"):
        WebLoader("not_a_url")


def test_web_loader_clean_and_extract_content(sample_raw_html: str):
    loader = WebLoader("https://example.com/blog/vector-retrieval")
    clean_text, title = loader._clean_and_extract_content(sample_raw_html)

    assert title == "Tech Blog - Understanding Vector Retrieval"
    # Ensure core content is present
    assert "Hybrid search combines dense vector embeddings" in clean_text
    assert "Reciprocal Rank Fusion (RRF) merges" in clean_text
    # Ensure boilerplate, nav, scripts, styles, ads, and footer are stripped
    assert "Analytics tracker code" not in clean_text
    assert "font-family" not in clean_text
    assert "Home" not in clean_text
    assert "Header content that should be stripped" not in clean_text
    assert "Check out our special discount promo" not in clean_text
    assert "Related posts and social share links" not in clean_text
    assert "We use cookies" not in clean_text
    assert "Copyright 2026 Tech Blog Inc" not in clean_text


@patch.object(WebLoader, "_fetch_page_html")
def test_web_loader_lazy_load_success(mock_fetch: MagicMock, sample_raw_html: str):
    mock_fetch.return_value = sample_raw_html
    loader = WebLoader("https://example.com/blog/vector-retrieval")
    docs = loader.load()

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert "Hybrid search combines dense vector embeddings" in doc.page_content
    assert doc.metadata["source_type"] == SourceType.WEBSITE.value
    assert doc.metadata["title"] == "Tech Blog - Understanding Vector Retrieval"
    assert doc.metadata["source_name"] == "Tech Blog - Understanding Vector Retrieval"
    assert doc.metadata["url"] == "https://example.com/blog/vector-retrieval"
    assert doc.metadata["document_id"] == loader.document_id


@patch("httpx.Client.get")
def test_web_loader_timeout_handling(mock_get: MagicMock):
    mock_get.side_effect = httpx.TimeoutException("Connection timed out")
    loader = WebLoader("https://example.com/slow-page", timeout=2.0)

    with pytest.raises(TimeoutError, match="Timeout \\(2.0s\\) exceeded"):
        loader.load()


@patch("httpx.Client.get")
def test_web_loader_http_status_error_handling(mock_get: MagicMock):
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_get.side_effect = httpx.HTTPStatusError("404 Not Found", request=MagicMock(), response=mock_response)
    loader = WebLoader("https://example.com/non-existent-page")

    with pytest.raises(RuntimeError, match="HTTP error 404 encountered"):
        loader.load()


@patch.object(WebLoader, "_fetch_page_html")
def test_web_loader_empty_page_handling(mock_fetch: MagicMock):
    mock_fetch.return_value = "<html><head><title>Empty</title></head><body><script>var x = 1;</script></body></html>"
    loader = WebLoader("https://example.com/empty")

    with pytest.raises(RuntimeError, match="Extracted main content from URL https://example.com/empty is empty"):
        loader.load()

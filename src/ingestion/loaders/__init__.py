"""
Document and web content loader implementations.
"""

from src.ingestion.loaders.base import BaseLoader
from src.ingestion.loaders.pdf_loader import PDFLoader
from src.ingestion.loaders.docx_loader import DOCXLoader
from src.ingestion.loaders.web_loader import WebLoader
from src.ingestion.loaders.youtube_loader import YouTubeLoader
from src.ingestion.loaders.text_loader import TextLoader

__all__ = ["BaseLoader", "PDFLoader", "DOCXLoader", "WebLoader", "YouTubeLoader", "TextLoader"]

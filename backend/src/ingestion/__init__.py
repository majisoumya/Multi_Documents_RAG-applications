"""
Ingestion package for detecting, loading, cleaning, and chunking documents and web sources.
"""

from src.ingestion.chunkers.chunker import HierarchicalChunker
from src.ingestion.cleaners.text_cleaner import DocumentCleaner
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.source_detector import SourceDetector

__all__ = ["SourceDetector", "IngestionPipeline", "DocumentCleaner", "HierarchicalChunker"]

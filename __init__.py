"""
Hybrid RAG — Modular document QA with swappable components.

Two pipelines:
    IngestionPipeline: raw files → markdown → structural index → vector embeddings
    QueryPipeline:     question → retrieve docs → extract answers → synthesize

All components implement base protocols (base.py) and can be swapped independently.
"""

from .base import Document, QueryResult
from .ingestion import IngestionPipeline
from .query import QueryPipeline

__all__ = [
    "Document",
    "QueryResult",
    "IngestionPipeline",
    "QueryPipeline",
]

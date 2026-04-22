"""
Base protocols (interfaces) for all pipeline components.

Each component is independent and swappable. Implement these ABCs
to plug in a different converter, embedder, indexer, retriever, or extractor.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

# ── Data Models ──────────────────────────────────────────────


@dataclass
class Document:
    """A document in the corpus."""

    doc_id: str
    doc_name: str
    path: str
    description: str = ""
    sections_overview: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class QueryResult:
    """Result from the query pipeline."""

    answer: str
    data_points: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    raw_extractions: list[dict] = field(default_factory=list)


# ── Ingestion Pipeline Components ────────────────────────────


class BaseConverter(ABC):
    """Converts raw files (PDF, DOCX, etc.) into markdown."""

    @abstractmethod
    def convert(self, input_paths: list[str], output_dir: str) -> list[str]:
        """
        Convert input files to markdown.

        Args:
            input_paths: List of source file paths.
            output_dir: Directory to write output files.

        Returns:
            List of generated markdown file paths.
        """
        ...


class BaseIndexer(ABC):
    """Builds a structural index (tree, TOC, etc.) for a document."""

    @abstractmethod
    def index(self, file_path: str) -> Document:
        """Index a single file and return a Document."""
        ...

    @abstractmethod
    def index_corpus(self, corpus_dir: str, pattern: str = "*.md") -> list[Document]:
        """Index all files matching pattern in a directory."""
        ...

    @abstractmethod
    def get_document_structure(self, doc_id: str) -> str:
        """Return the document structure (e.g. tree JSON)."""
        ...

    @abstractmethod
    def get_page_content(self, doc_id: str, pages: str) -> str:
        """Return content for specific pages/lines."""
        ...


class BaseEmbedder(ABC):
    """Generates embeddings and stores them in a vector database."""

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding vector for a text."""
        ...

    @abstractmethod
    def store_documents(self, documents: list[Document]) -> None:
        """Embed and store document-level records."""
        ...

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search the vector store by query."""
        ...


# ── Query Pipeline Components ────────────────────────────────


class BaseRetriever(ABC):
    """Finds relevant documents from a corpus given a query."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        """Return top-k most relevant documents for the query."""
        ...


class BaseExtractor(ABC):
    """Extracts detailed answers from a single document."""

    @abstractmethod
    def extract(self, document: Document, question: str) -> str:
        """Extract an answer from a specific document."""
        ...


class BaseSynthesizer(ABC):
    """Combines extractions from multiple documents into a final answer."""

    @abstractmethod
    def synthesize(self, question: str, extractions: list[dict], structured: bool = True) -> QueryResult:
        """
        Synthesize extractions into a final answer.

        Args:
            question: The original question.
            extractions: List of {"doc": name, "answer": text} dicts.
            structured: Whether to extract structured DataPoints.

        Returns:
            A QueryResult with answer, data_points, sources.
        """
        ...

"""
Ingestion Pipeline: converts raw documents → indexes structure → embeds summaries.

Each step is an independent component that can be swapped out.
"""

import glob
import os

from .base import BaseConverter, BaseEmbedder, BaseIndexer, Document


class IngestionPipeline:
    """
    Pipeline: raw files → markdown → structural index → vector embeddings.

    Components (all swappable):
        converter: Converts PDFs to markdown (e.g. OpenDataLoaderConverter)
        indexer:   Builds tree structure per doc (e.g. PageIndexStructuralIndexer)
        embedder:  Embeds doc summaries into vector DB (e.g. OpenAILanceDBEmbedder)

    Usage:
        pipeline = IngestionPipeline(converter, indexer, embedder)

        # Full pipeline: PDF → MD → index → embed
        docs = pipeline.run(input_dir="/path/to/pdfs", output_dir="output/")

        # Or run steps independently:
        md_files = pipeline.convert(input_dir="/path/to/pdfs", output_dir="output/")
        docs = pipeline.index(corpus_dir="output/")
        pipeline.embed(docs)
    """

    def __init__(
        self,
        converter: BaseConverter,
        indexer: BaseIndexer,
        embedder: BaseEmbedder,
    ):
        self.converter = converter
        self.indexer = indexer
        self.embedder = embedder
        self.documents: list[Document] = []

    def convert(self, input_dir: str, output_dir: str = "output/") -> list[str]:
        """Step 1: Convert raw files to markdown."""
        if os.path.isdir(input_dir):
            input_paths = glob.glob(os.path.join(input_dir, "*.pdf"))
        else:
            input_paths = [input_dir]

        if not input_paths:
            print(f"No PDF files found in {input_dir}")
            return []

        return self.converter.convert(input_paths, output_dir)

    def index(self, corpus_dir: str, pattern: str = "*.md") -> list[Document]:
        """Step 2: Build structural index for each document."""
        self.documents = self.indexer.index_corpus(corpus_dir, pattern=pattern)
        return self.documents

    def embed(self, documents: list[Document] | None = None) -> None:
        """Step 3: Embed document summaries into vector store."""
        docs = documents or self.documents
        if not docs:
            raise ValueError("No documents to embed. Run index() first.")
        self.embedder.store_documents(docs)

    def run(self, input_dir: str, output_dir: str = "output/", pattern: str = "*.md") -> list[Document]:
        """
        Run the full ingestion pipeline: convert → index → embed.

        Args:
            input_dir: Directory with raw PDF files.
            output_dir: Directory for markdown output.
            pattern: Glob pattern for indexing (default: *.md).

        Returns:
            List of indexed Document objects.
        """
        print("=" * 60)
        print("INGESTION PIPELINE")
        print("=" * 60)

        # Step 1: Convert
        print("Step 1: Converting PDFs to Markdown...")
        self.convert(input_dir, output_dir)

        # Step 2: Index
        print("Step 2: Building structural indexes...")
        self.index(output_dir, pattern=pattern)

        # Step 3: Embed
        print("Step 3: Embedding document summaries...")
        self.embed()

        print(f"Ingestion complete: {len(self.documents)} documents ready for querying")
        return self.documents

    def index_and_embed(self, corpus_dir: str, pattern: str = "*.md") -> list[Document]:
        """
        Skip conversion — index existing markdown files and embed.
        Use this when you already have markdown files.
        """
        print("=" * 60)
        print("INGESTION PIPELINE (index + embed only)")
        print("=" * 60)

        print("Step 1: Building structural indexes...")
        self.index(corpus_dir, pattern=pattern)

        print("Step 2: Embedding document summaries...")
        self.embed()

        print(f"Ingestion complete: {len(self.documents)} documents ready")
        return self.documents

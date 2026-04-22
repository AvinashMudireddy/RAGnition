#!/usr/bin/env python3
"""
Usage:
    # 1. Full pipeline: Convert PDFs → Index → Embed
    python -m main ingest --input /path/to/pdfs --output output/

    # 2. Index existing markdown files (skip conversion)
    python -m main ingest --corpus output/

    # 3. Query (assumes corpus is already ingested)
    python -m main query --corpus output/ --question "What was headline earnings?"
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from components import (
    LLMSynthesizer,
    OpenAILanceDBEmbedder,
    OpenDataLoaderConverter,
    PageIndexAgentExtractor,
    PageIndexStructuralIndexer,
    VectorDocRetriever,
)
from ingestion import IngestionPipeline
from query import QueryPipeline


def build_ingestion_pipeline(args) -> IngestionPipeline:
    """Build the ingestion pipeline from CLI args."""
    converter = OpenDataLoaderConverter(hybrid_url=args.hybrid_url)
    indexer = PageIndexStructuralIndexer(workspace=args.workspace)
    embedder = OpenAILanceDBEmbedder(db_path=args.lancedb)
    return IngestionPipeline(converter, indexer, embedder)


def build_query_pipeline(args) -> QueryPipeline:
    """Build the query pipeline from CLI args."""
    indexer = PageIndexStructuralIndexer(workspace=args.workspace)
    embedder = OpenAILanceDBEmbedder(db_path=args.lancedb)
    retriever = VectorDocRetriever(embedder)
    extractor = PageIndexAgentExtractor(indexer, llm_model=args.model)
    synthesizer = LLMSynthesizer(llm_model=args.model)
    return QueryPipeline(retriever, extractor, synthesizer)


def cmd_ingest(args):
    """Run the ingestion pipeline."""
    pipeline = build_ingestion_pipeline(args)
    if args.input:
        pipeline.run(input_dir=args.input, output_dir=args.output)
    elif args.corpus:
        pipeline.index_and_embed(corpus_dir=args.corpus)
    else:
        print("Provide --input (PDFs) or --corpus (existing markdown)")


def cmd_query(args):
    """Run the query pipeline."""
    # Ensure corpus is indexed
    ingestion = build_ingestion_pipeline(args)
    ingestion.index_and_embed(corpus_dir=args.corpus)

    # Query
    pipeline = build_query_pipeline(args)
    pipeline.run(args.question, top_docs=args.top_docs, structured=not args.no_structured)


def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG Pipeline")
    sub = parser.add_subparsers(dest="command")

    # Shared args
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--workspace", default="pageindex_workspace", help="PageIndex workspace dir")
    shared.add_argument("--lancedb", default="lancedb_store", help="LanceDB storage dir")
    shared.add_argument("--hybrid-url", default="http://localhost:5002", help="Hybrid backend URL")

    # Ingest command
    p_ingest = sub.add_parser("ingest", parents=[shared], help="Run ingestion pipeline")
    p_ingest.add_argument("--input", help="PDF file or directory of PDFs")
    p_ingest.add_argument("--output", default="output/", help="Output directory for markdown")
    p_ingest.add_argument("--corpus", help="Existing markdown directory (skip conversion)")

    # Query command
    p_query = sub.add_parser("query", parents=[shared], help="Run query pipeline")
    p_query.add_argument("--corpus", required=True, help="Directory with .md files")
    p_query.add_argument("--question", required=True, help="Question to ask")
    p_query.add_argument("--model", default="gpt-5-mini", help="LLM model")
    p_query.add_argument("--top-docs", type=int, default=2, help="Docs to retrieve")
    p_query.add_argument("--no-structured", action="store_true", help="Skip structured output")

    args = parser.parse_args()
    if args.command == "ingest":
        cmd_ingest(args)
    elif args.command == "query":
        cmd_query(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

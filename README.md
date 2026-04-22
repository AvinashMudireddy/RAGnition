# Hybrid RAG Pipeline

A modular document QA system with **two independent pipelines** and **swappable components**.

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                  INGESTION PIPELINE                        │
│                                                            │
│  ┌────────────┐   ┌────────────────┐   ┌────────────────┐  │
│  │ Converter  │──▶│   Indexer       │──▶│   Embedder    │  │
│  │ (PDF→MD)   │   │ (Tree Index)   │   │ (Summaries→    │  │
│  │            │   │                │   │  VectorDB)     │  │
│  └────────────┘   └────────────────┘   └────────────────┘  │
│                                                            │
│   OpenDataLoader   PageIndex            OpenAI+LanceDB     │                   
└────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    QUERY PIPELINE                            │
│                                                              │
│  ┌────────────┐   ┌────────────────┐   ┌────────────────┐  │
│  │ Retriever  │──▶│  Extractor     │──▶│  Synthesizer   │  │
│  │ (Find docs)│   │ (Deep extract) │   │ (Combine +     │  │
│  │            │   │                │   │  structure)    │  │
│  └────────────┘   └────────────────┘   └────────────────┘  │
│   Swappable:       Swappable:           Swappable:          │
│   Vector search    PageIndex Agent      LLM synthesis       │
│   BM25             Chunk-based RAG      Map-reduce          │
│   Hybrid re-rank   Context stuffing     Custom format       │
└─────────────────────────────────────────────────────────────┘
```

## Setup

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="sk-..."
```

## Usage

### CLI

```bash
# Full ingestion: PDF → Markdown → Index → Embed
python -m main ingest --input /path/to/pdfs/ --output output/

# Index existing markdown (skip conversion)
python -m main ingest --corpus output/

# Query
python -m main query --corpus output/ --question "What was headline earnings?"
```


## Project Structure

```
Ragnition/
├── __init__.py              # Package exports
├── base.py                  # ABC protocols for all components
├── ingestion.py             # Ingestion pipeline orchestrator
├── query.py                 # Query pipeline orchestrator
├── main.py                  # CLI entry point
├── requirements.txt
├── README.md
│
├── components/              # Concrete implementations (all swappable)
│   ├── __init__.py
│   ├── converter.py         # OpenDataLoader: PDF → Markdown
│   ├── indexer.py           # PageIndex: tree structure builder
│   ├── embedder.py          # OpenAI + LanceDB: doc-level embeddings
│   ├── retriever.py         # Vector search: find relevant docs
│   ├── extractor.py         # PageIndex agent: deep extraction
│   └── synthesizer.py       # LLM: multi-doc synthesis + structured output
│
├── chunking.py              # Markdown chunking (standalone utility)
├── convert.py               # Legacy converter (standalone utility)
├── vector_store.py          # Legacy vector store (standalone utility)
├── indexer.py               # Legacy indexer (standalone utility)
└── pipeline.py              # Legacy pipeline (standalone utility)
```

## Component Interfaces

| Component | Base Class | Method | Purpose |
|-----------|-----------|--------|---------|
| Converter | `BaseConverter` | `convert()` | Raw files → Markdown |
| Indexer | `BaseIndexer` | `index_corpus()` | Build structural index |
| Embedder | `BaseEmbedder` | `store_documents()` | Embed summaries → VectorDB |
| Retriever | `BaseRetriever` | `retrieve()` | Find relevant docs |
| Extractor | `BaseExtractor` | `extract()` | Extract answer from one doc |
| Synthesizer | `BaseSynthesizer` | `synthesize()` | Combine + structure output |

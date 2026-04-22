# RAGnition — Architecture & Data Flow

## High-Level Overview

RAGnition is a **Hybrid RAG (Retrieval-Augmented Generation)** pipeline that combines **vector search** (LanceDB) with **structural document indexing** (PageIndex) to answer questions over a corpus of PDF documents. The system is split into two main pipelines:

1. **Ingestion Pipeline** — PDF → Markdown → Structural Index → Vector Embeddings
2. **Query Pipeline** — Question → Retrieve Docs → Extract Answers → Synthesize

```
┌─────────────────────────────────────────────────────────────────────┐
│                        INGESTION PIPELINE                          │
│                                                                     │
│   PDFs ──► Converter ──► Markdown ──► PageIndex ──► LanceDB        │
│            (OpenData     (.md +       (tree         (doc + section   │
│             Loader)       .json)       structure)    embeddings)     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         QUERY PIPELINE                              │
│                                                                     │
│   Question ──► VectorRetriever ──► AgentExtractor ──► Synthesizer   │
│                (LanceDB search)    (PageIndex +       (multi-doc    │
│                                     LLM agent)         merge)       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 1. Ingestion Pipeline

Entry point: `main.py → cmd_ingest()` → `IngestionPipeline.run()`

### Step 1: PDF → Markdown Conversion (`OpenDataLoaderConverter`)

**File:** `components/converter.py`

- Takes a directory of PDF files as input.
- Uses `opendataloader-pdf` with a hybrid (Docling) backend to convert each PDF into:
  - A **Markdown** file (`.md`) — the text representation of the document.
  - A **JSON** file (`.json`) — structured metadata from the conversion.
- **Skips** PDFs that already have a corresponding `.md` in the output directory (idempotent).
- Output is written to the `output/` directory.

```
pdfs/report.pdf  ──►  output/report.md + output/report.json
```

### Step 2: Structural Indexing with PageIndex (`PageIndexStructuralIndexer`)

**File:** `components/indexer.py`, `pageindex/client.py`, `pageindex/page_index.py`, `pageindex/page_index_md.py`

This is the core differentiator. Instead of naively chunking the markdown, PageIndex builds a **hierarchical tree structure** of the document using LLM calls:

1. **`PageIndexClient.index(file_path, mode="md")`** is called for each markdown file.
2. For markdown files, `md_to_tree()` parses headings and content into a nested tree.
3. The LLM is used to:
   - Detect and extract the Table of Contents (if present).
   - Assign section titles and map them to line numbers.
   - Generate **summaries** for each section/node in the tree.
   - Generate a **document-level description** (`doc_description`).
4. The resulting tree structure looks like:
   ```json
   {
     "doc_name": "Annual Report 2023",
     "doc_description": "Financial statements and ...",
     "structure": [
       {
         "title": "Financial Highlights",
         "line_num": 42,
         "summary": "Key financial metrics ...",
         "nodes": [ ... child sections ... ]
       }
     ]
   }
   ```
5. Everything is persisted in a **SQLite database** (`pageindex_workspace/pageindex.db`) via `SQLiteStore`:
   - `documents` table — catalog row with compressed structure tree (zstd).
   - `nodes` table — one row per section/node with text, indexed by `(doc_id, line_start, line_end)` for fast range lookups.
   - **Content-hash dedup**: re-indexing the same file (same SHA-256) is a no-op.

6. The indexer collects **section records** (title, summary, line_num, hierarchical path) from the tree and bundles them into a `Document` dataclass:
   ```python
   Document(
       doc_id="uuid",
       doc_name="report",
       path="/path/to/report.md",
       description="Full document description ...",
       sections_overview="Section1: summary\nSection2: summary\n...",
       metadata={
           "all_sections": ["Section > Subsection: summary", ...],
           "section_records": [{"title": ..., "summary": ..., "line_num": ..., "path_text": ...}],
           "section_count": 25
       }
   )
   ```

### Step 3: Embedding into LanceDB (`OpenAILanceDBEmbedder`)

**File:** `components/embedder.py`

Two levels of embeddings are stored in LanceDB:

#### a) Document-level embeddings → `corpus_docs` table
- For each `Document`, a single embedding is created from:
  ```
  Document: {doc_name}
  Description: {description}
  Sections:
  Section1 > Subsection: summary
  Section2: summary
  ...
  ```
- This gives a holistic representation of the entire document.
- Stored fields: `id`, `doc_name`, `doc_description`, `sections_overview`, `vector`.

#### b) Section-level embeddings → `corpus_sections` table
- For each section in every document, an individual embedding is created from:
  ```
  Document: {doc_name}
  Document description: {description}
  Section path: Financial Highlights > Revenue
  Section summary: Revenue grew 15% YoY...
  Anchor line: 42
  ```
- Each section gets a **deterministic ID** (SHA-1 of doc_id + title + summary + line_num + path_text) to enable dedup.
- Stored fields: `id`, `doc_id`, `doc_name`, `section_title`, `section_summary`, `section_path`, `line_num`, `candidate_range`, `depth`, `vector`.

#### Embedding Model
- Uses **OpenAI `text-embedding-3-small`** (1536 dimensions).
- Text is truncated to 8000 tokens (cl100k_base) before embedding.

#### LanceDB Storage
- LanceDB stores data in **Lance format** (columnar) under `lancedb_store/`.
- Each table is a directory containing `.lance` data files, transaction logs, and version manifests.
- Supports **vector similarity search** natively (cosine/L2 distance).
- Skips already-embedded documents/sections (checks existing IDs before inserting).

---

## 2. Query Pipeline

Entry point: `main.py → cmd_query()` → `QueryPipeline.run()`

### Step 1: Document Retrieval (`VectorDocRetriever`)

**File:** `components/retriever.py`

This is a **two-level retrieval** strategy:

1. **Doc-level search**: Embeds the user question with OpenAI, searches the `corpus_docs` LanceDB table to find the top-k most relevant documents by vector distance.

2. **Section-level pre-filter** (enabled by default): Also searches the `corpus_sections` table to find the most relevant sections. These are grouped by document and the top hits per doc are attached as **candidate ranges** (line numbers) to guide the extractor.

The result is a list of `Document` objects enriched with metadata:
```python
Document(
    doc_id="uuid",
    doc_name="report",
    metadata={
        "distance": 0.234,
        "candidate_sections": [
            {"section_path": "Financial Highlights > Revenue", "candidate_range": "42", "_distance": 0.15},
            ...
        ],
        "candidate_ranges": ["42", "87", "103"]
    }
)
```

### Step 2: Answer Extraction (`PageIndexAgentExtractor`)

**File:** `components/extractor.py`

This is where **PageIndex + LLM agent** work together. For each retrieved document:

1. The document's **full tree structure** is loaded from PageIndex and compacted into an indented outline (titles + summaries + line numbers only) — reduces tokens by ~60-70%.

2. The **candidate ranges** from the retriever are injected as "RETRIEVAL HINTS" in the agent's system prompt.

3. An **OpenAI Agents SDK agent** (`gpt-4.1-nano` by default) is created with:
   - The document structure pre-loaded in the prompt.
   - A single tool: `get_page_content(pages)` — fetches actual text for specific line ranges from PageIndex (via `SQLiteStore` or in-memory tree).
   - Max 2 turns to prevent excessive tool calls.

4. The agent's workflow:
   ```
   Agent receives question + document structure + candidate hints
     │
     ├── Inspects candidate ranges first (from retrieval hints)
     │   └── Calls get_page_content("42-45") to read actual text
     │
     ├── If hints don't answer, uses the structure outline to find other relevant sections
     │   └── Calls get_page_content("87-90")
     │
     └── Returns a StructuredResponse:
         {
           "answer": "Revenue was R12.5 billion, up 15% YoY (Financial Highlights, p.42)",
           "data_points": [
             {"metric": "Revenue", "value": "12.5", "unit": "R'bn", "reference": "Financial Highlights 2023"}
           ]
         }
   ```

5. **Parallel extraction**: When multiple documents are retrieved, extraction runs concurrently using `asyncio.gather()`.

6. **Agent caching**: Agents are cached per (doc_id + candidate_ranges) so repeated queries against the same doc reuse the agent instance.

### Step 3: Answer Synthesis (`LLMSynthesizer`)

**File:** `components/synthesizer.py`

Combines extractions from multiple documents into a final answer:

- **Fast path (single doc, structured)**: If only one document was queried and the extractor already returned a `StructuredResponse`, it's passed through directly — **no extra LLM call**.

- **Multi-doc combine**: If multiple documents were queried, a `gpt-5-mini` call merges the answers, citing which document each fact comes from.

- **Structured data extraction**: If the answer is free text, a final `responses.parse()` call extracts structured `DataPoint` objects:
  ```python
  DataPoint(metric="Revenue", value="12.5", unit="R'bn", reference="Financial Highlights 2023")
  ```

Output is a `QueryResult`:
```python
QueryResult(
    answer="Revenue was R12.5 billion ...",
    data_points=[{"metric": "Revenue", "value": "12.5", ...}],
    sources=["report_2023"],
    raw_extractions=[...]
)
```

---

## 3. PageIndex — Deep Dive

**Directory:** `pageindex/`

PageIndex is a structural indexing system that gives the LLM a "table of contents" view of documents, enabling targeted retrieval instead of brute-force chunking.

### Core Components

| File | Purpose |
|------|---------|
| `client.py` | `PageIndexClient` — main API for indexing and retrieval |
| `page_index.py` | LLM-powered PDF tree builder (TOC detection, section mapping) |
| `page_index_md.py` | Markdown → tree parser |
| `retrieve.py` | Tool functions: `get_document`, `get_document_structure`, `get_page_content` |
| `store.py` | `SQLiteStore` — SQLite persistence with zstd compression |
| `config.yaml` | Default model configuration |

### How PageIndex is used in Retrieval

1. **During indexing**: PageIndex builds a tree of sections with summaries and line numbers. These are stored in SQLite and also fed to LanceDB as section embeddings.

2. **During querying**: 
   - The retriever finds candidate documents + sections via LanceDB vector search.
   - The extractor loads the document's tree structure from PageIndex.
   - The extractor's LLM agent uses `get_page_content(pages)` to fetch specific line ranges from PageIndex's SQLite store — this is an **O(log N) indexed lookup**, not a full tree walk.

### SQLite Schema

```sql
documents (doc_id, type, path, doc_name, doc_description, page_count, 
           line_count, content_hash, compressed, structure_blob, indexed_at)

nodes (doc_id, node_id, parent_id, title, summary, line_start, line_end, text_blob)
  -- Indexed on (doc_id, line_start, line_end) for fast range queries
```

---

## 4. End-to-End Example

```bash
# 1. Ingest PDFs
python -m main ingest --input pdfs/ --output output/

# 2. Query
python -m main query --corpus output/ --question "What was headline earnings?"
```

### What happens behind the scenes:

```
[INGEST]
pdfs/report.pdf
  → OpenDataLoader converts to output/report.md + output/report.json
  → PageIndex builds tree structure (LLM-generated TOC, summaries, line numbers)
  → Structure saved to pageindex_workspace/pageindex.db (SQLite)
  → Doc embedding stored in lancedb_store/corpus_docs.lance
  → 25 section embeddings stored in lancedb_store/corpus_sections.lance

[QUERY] "What was headline earnings?"
  → Embed question with text-embedding-3-small
  → Search corpus_docs → top 2 docs by vector distance
  → Search corpus_sections → top section hits per doc (e.g. line 42, 87)
  → For each doc:
      → Load tree structure from PageIndex
      → LLM agent reads candidate lines via get_page_content("42,87")
      → Agent returns structured answer with data points
  → Synthesizer merges (or passes through) into final QueryResult
  → Output: answer + data points + sources
```

---

## 5. Component Swappability

All components implement abstract base classes defined in `base.py`:

| Interface | Current Implementation | Could be swapped for |
|-----------|----------------------|---------------------|
| `BaseConverter` | `OpenDataLoaderConverter` | Docling, Marker, Unstructured |
| `BaseIndexer` | `PageIndexStructuralIndexer` | Custom chunker, LlamaIndex |
| `BaseEmbedder` | `OpenAILanceDBEmbedder` | Cohere + Pinecone, local models |
| `BaseRetriever` | `VectorDocRetriever` | BM25, hybrid search, re-ranker |
| `BaseExtractor` | `PageIndexAgentExtractor` | Map-reduce, context stuffing |
| `BaseSynthesizer` | `LLMSynthesizer` | Custom formatting, citation engine |

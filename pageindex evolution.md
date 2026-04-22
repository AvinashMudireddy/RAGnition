# PageIndex Evolution: Why the Rewrite Was Necessary

## The Problem with original PageIndex

The original PageIndex was designed as a **single-user prototype** — it worked well for indexing a handful of documents and running one-off queries in a demo script. But as RAGnition grew into a production pipeline processing dozens of documents with multi-step agentic extraction, three fundamental bottlenecks emerged:

1. **Every restart re-indexed everything.** No deduplication meant the expensive LLM pipeline (TOC detection, section summarization, description generation) ran on every file, every time. At ~$0.02–0.10 per document in API costs and 10–30 seconds of wall time, this made iterative development and redeployment painfully slow and expensive.

2. **Retrieval didn't scale.** The agent's `get_page_content` tool walked the entire in-memory tree on every call. With the extractor agent making 2–4 tool calls per document across 2–3 retrieved documents per query, this meant 4–12 full tree traversals per user question — all O(N) in the number of nodes.

3. **Storage was fragile and bloated.** Each document lived in its own JSON file with the full structure tree + all page text inlined. A 50-page PDF produced a ~2 MB JSON file. With 100 documents, the workspace was 200 MB of uncompressed, un-indexed JSON. The `_meta.json` catalog had no transactional guarantees — a crash mid-write could corrupt it.

The current version solves all three problems while keeping the core indexing logic (`page_index.py`, `page_index_md.py`) completely unchanged.

---

## 1. SQLite Storage — Why JSON Files Don't Scale

### The original pageindex problem

Every document was stored as a standalone `{doc_id}.json` containing the full structure tree, all page/section text, and metadata. A separate `_meta.json` acted as the catalog.

```
workspace/
  _meta.json                                 ← single point of failure
  00efa315-2fc8-4e96-8f8e-c2b208353b17.json  ← ~2 MB per 50-page PDF
  a1b2c3d4-...json                           ← another ~2 MB
  ...                                        ← N files for N documents
```

**Why this breaks at scale:**
- **Startup cost grows linearly.** `_load_workspace()` reads `_meta.json`, but `_ensure_doc_loaded()` must open and parse each multi-MB JSON file on first access. With 100 docs, that's hundreds of megabytes of JSON parsing before the first query can run.
- **No concurrent safety.** Two processes indexing simultaneously can corrupt `_meta.json` (read-modify-write race condition). There's no locking mechanism.
- **No compression.** The structure tree JSON includes verbose keys, whitespace, and redundant text fields. A 50-page PDF's tree might be 500 KB of structure alone, stored as raw UTF-8.
- **Filesystem overhead.** Hundreds of small files create inode pressure, slow directory listings, and complicate backups/deployments.

### The current solution

Everything lives in a single `pageindex.db` SQLite file with two tables:

```sql
documents  — one row per indexed file (catalog + zstd-compressed structure tree)
nodes      — one row per content unit (section or page), indexed by line range
```

**Why SQLite solves this:**
- **Single-file deployment.** One `.db` file replaces N+1 JSON files. Easy to backup, copy, or ship.
- **WAL mode** (`PRAGMA journal_mode=WAL`) allows many concurrent readers and one writer without blocking — critical when the query pipeline reads structures while the ingestion pipeline writes new documents.
- **Atomic writes.** SQLite transactions ensure the catalog and node data are always consistent, even if the process crashes mid-index.
- **Zstd compression** on structure blobs and text blobs reduces storage by ~3–5×. A 500 KB structure tree compresses to ~100–150 KB.
- **Constant-time catalog load.** `_load_catalog()` runs a single `SELECT` that returns lightweight metadata rows — no JSON parsing, no file I/O per document.

---

## 2. Content-Hash Deduplication — Why Re-Indexing Unchanged Files Is Wasteful

### The original pageindex problem

Every call to `index()` generated a new UUID and ran the full LLM pipeline:

```
index("report.pdf")  →  LLM: detect TOC, map sections, generate summaries  →  ~15s + ~$0.05
index("report.pdf")  →  Same LLM calls again  →  another ~15s + ~$0.05
index("report.pdf")  →  And again...
```

In a production pipeline where `cmd_query()` calls `ingestion.index_and_embed()` before every query (to ensure the corpus is up to date), this meant **every single query paid the full indexing cost** even when nothing changed.

### The current solution

Before running any LLM calls, the current version computes a SHA-256 hash of the file bytes and checks it against a unique index in SQLite:

```python
content_hash = hash_file(file_path)        # ~10ms for a 5 MB PDF (streaming)
existing = self.store.get_doc_id_by_hash(content_hash)  # ~0.1ms (indexed lookup)
if existing:
    return existing  # Skip everything — 0 LLM calls, 0 cost
```

**Impact at scale:**
- A corpus of 100 documents where only 2 changed → 2 LLM indexing runs instead of 100.
- Saves ~$5 in API costs and ~25 minutes of wall time per re-index cycle.
- Makes `index_and_embed()` safe to call on every query without performance anxiety.

---

## 3. Indexed Node Lookups — Why O(N) Tree Walks Kill Agent Performance

### The original pageindex problem

When the extractor agent calls `get_page_content(pages="42-45")`, the original pageindex version walks the **entire** in-memory tree to find matching nodes:

```python
# original pageindex _get_md_page_content — O(N) recursive traversal
def _traverse(nodes):
    for node in nodes:
        ln = node.get("line_num")
        if ln and min_line <= ln <= max_line:
            results.append(...)
        if node.get("nodes"):
            _traverse(node["nodes"])  # recurse into every child
```

For a document with 200 sections, this walks all 200 nodes on every tool call. The agent typically makes 2–4 tool calls per document, across 2–3 documents per query. That's **800–2400 node traversals per user question** — and this doesn't even count the `_ensure_doc_loaded()` call that first parses the full JSON file from disk.

### The current solution

The `nodes` table has a B-tree index on `(doc_id, line_start, line_end)`:

```sql
CREATE INDEX idx_nodes_lines ON nodes(doc_id, line_start, line_end);
```

Now `get_page_content` is a single indexed SQL query:

```sql
SELECT line_start, text_blob FROM nodes
WHERE doc_id = ? AND line_start <= ? AND line_end >= ?
ORDER BY line_start
```

**This is O(log N)** — it binary-searches the index and returns only matching rows. For a 200-section document, this touches ~3 index pages instead of 200 nodes. The difference is negligible at 200 nodes but becomes critical as documents grow to 500+ sections or when handling many concurrent queries.

### Structure caching compounds the improvement

The agent also needs the document structure (the tree outline) in its system prompt. Original pageindex loaded and re-parsed the full JSON on every agent instantiation. The current version caches it:

```python
@lru_cache(maxsize=256)
def _cached_structure(db_path, doc_id):
    store = SQLiteStore(db_path)
    return json.dumps(store.get_structure(doc_id))
```

In a typical query against 2 documents, the structure is loaded once and reused across all agent turns — saving 2 JSON parses and 2 disk reads.

---

## 4. Memory Efficiency — Why Holding Everything In-Memory Doesn't Scale

### The original pageindex problem

The original pageindex client kept `self.documents` as a dict with **full document records** — including the entire structure tree and all page text. After `_save_doc()`, it dropped `structure` and `pages`, but `_ensure_doc_loaded()` would reload them into memory on first access and keep them there for the lifetime of the process.

With 100 documents averaging 2 MB each, the Python process could hold **200+ MB of parsed JSON dicts** in memory. This memory was never freed because the documents dict held references.

### The current solution

`self.documents` now holds only lightweight metadata (doc_id, name, description, type, hash). The heavy data lives in SQLite and is fetched on demand:

- **Structure tree:** loaded from SQLite, served from LRU cache (max 256 entries), automatically evicted when cache is full.
- **Page/section text:** fetched per-query from the indexed `nodes` table — never bulk-loaded into memory.
- **`_ensure_doc_loaded()`:** only hydrates `structure` temporarily for callers that need the in-memory tree (backward compat). It reads from compressed SQLite, not a multi-MB JSON file.

This means memory usage is roughly proportional to the **working set** (documents actively being queried), not the total corpus size.

---

## 5. Agent Integration — Why the Approach Didn't Fit the Pipeline

### The original pageindex approach

```
Agent receives question
  → calls get_document() to check metadata
  → calls get_document_structure() to browse the tree
  → calls get_page_content("42-45") to read specific pages
  → generates answer
```

This worked for interactive demos but had two problems in a pipeline context:
1. **3 tool calls minimum** per document = 3 LLM round-trips before any content was read.
2. **No guidance** — the agent explored the tree blindly, sometimes making 5–8 tool calls to find the right section.

### The current approach

The `PageIndexAgentExtractor` pre-loads the document structure into the agent's system prompt and passes candidate line ranges from the vector retrieval step:

```
Agent receives question + document structure (already in prompt) + retrieval hints
  → calls get_page_content("42,87") using hints  ← 1 tool call
  → generates StructuredResponse
```

**Impact:**
- **1 tool call instead of 3–5** — the agent no longer needs `get_document()` or `get_document_structure()` as tools.
- **Candidate hints from LanceDB** section search guide the agent to the right lines immediately, reducing wasted exploration.
- **Compact structure format** — the tree is rendered as an indented outline (titles + summaries + line numbers) instead of raw JSON, cutting prompt tokens by ~60–70%.
- **Max 2 turns** — hard limit prevents the agent from spiraling into excessive tool calls.

---

## 6. Scalability Profile: original pageindex vs Current

| Scenario | original pageindex | Current | Why It Matters |
|----------|--------|---------|----------------|
| **Index 100 docs, nothing changed** | ~25 min, ~$5 in LLM calls | ~1 second (hash checks only) | Re-indexing on every query is now free |
| **Startup with 100 docs** | Parse `_meta.json` + lazy-load multi-MB JSONs | One `SELECT` query, ~10ms | Fast cold starts for serverless/container deploys |
| **Agent queries 3 docs** | 9–15 tool calls (3–5 per doc), each with O(N) tree walk | 3 tool calls (1 per doc), each with O(log N) lookup | 3–5× fewer LLM round-trips, orders of magnitude less I/O |
| **Memory at 100 docs** | ~200 MB (all structures in memory) | ~5 MB (metadata only, structures cached on demand) | Can run on smaller instances |
| **Concurrent queries** | `_meta.json` write races, no locking | SQLite WAL mode, safe concurrent reads | Production-ready without external coordination |
| **Storage for 100 docs** | ~200 MB (raw JSON) | ~40–60 MB (zstd compressed SQLite) | 3–5× smaller, single file |
| **Crash during indexing** | `_meta.json` can be left inconsistent | SQLite transactions — all or nothing | No manual recovery needed |

---



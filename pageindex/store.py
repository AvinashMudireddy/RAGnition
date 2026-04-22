"""
SQLite-backed storage for PageIndex.

Schema:
    documents  — one row per indexed file (catalog + compressed structure tree)
    nodes      — one row per content unit (PDF page or MD tree node), indexed by line range

Design goals:
    • Content-hash dedup (re-indexing the same file is a no-op).
    • O(log N) range lookups for `get_page_content` instead of recursive tree walks.
    • Atomic, concurrent-safe writes (SQLite WAL).
    • Optional zstd compression (falls back to raw bytes if zstandard isn't installed).
    • Lightweight: a single .db file per workspace, no server.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

try:
    import zstandard as zstd

    _ZSTD = zstd.ZstdCompressor(level=6)
    _ZSTD_D = zstd.ZstdDecompressor()

    def _compress(b: bytes) -> bytes:
        return _ZSTD.compress(b)

    def _decompress(b: bytes) -> bytes:
        return _ZSTD_D.decompress(b)

    _COMPRESSED = True
except ImportError:  # pragma: no cover

    def _compress(b: bytes) -> bytes:
        return b

    def _decompress(b: bytes) -> bytes:
        return b

    _COMPRESSED = False


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    type            TEXT NOT NULL,
    path            TEXT,
    doc_name        TEXT,
    doc_description TEXT,
    page_count      INTEGER,
    line_count      INTEGER,
    content_hash    TEXT,
    compressed      INTEGER NOT NULL DEFAULT 0,
    structure_blob  BLOB,
    indexed_at      REAL
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_docs_hash
    ON documents(content_hash) WHERE content_hash IS NOT NULL;

CREATE TABLE IF NOT EXISTS nodes (
    doc_id      TEXT NOT NULL,
    node_id     TEXT NOT NULL,
    parent_id   TEXT,
    title       TEXT,
    summary     TEXT,
    line_start  INTEGER,
    line_end    INTEGER,
    text_blob   BLOB,
    PRIMARY KEY (doc_id, node_id)
);

CREATE INDEX IF NOT EXISTS idx_nodes_lines
    ON nodes(doc_id, line_start, line_end);
"""


def hash_file(path: str, chunk_size: int = 1 << 20) -> str:
    """Stream a SHA-256 of the file contents."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _strip_text(node_or_list: Any) -> Any:
    """Return a copy of the structure with 'text' fields removed (saves space + tokens)."""
    if isinstance(node_or_list, list):
        return [_strip_text(n) for n in node_or_list]
    if isinstance(node_or_list, dict):
        return {k: _strip_text(v) for k, v in node_or_list.items() if k != "text"}
    return node_or_list


def _flatten_md_nodes(structure: list[dict], parent_id: str | None = None) -> Iterable[dict]:
    """Yield one record per MD tree node carrying text + line_num."""
    for node in structure:
        ln = node.get("line_num")
        node_id = node.get("node_id") or f"n_{ln}"
        yield {
            "node_id": node_id,
            "parent_id": parent_id,
            "title": node.get("title", ""),
            "summary": node.get("summary") or node.get("prefix_summary") or "",
            "line_start": ln,
            "line_end": ln,  # MD nodes are addressed by their header line
            "text": node.get("text", "") or "",
        }
        if node.get("nodes"):
            yield from _flatten_md_nodes(node["nodes"], parent_id=node_id)


class SQLiteStore:
    """Thin wrapper around a single SQLite file. Safe for many readers, one writer."""

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        # WAL gives concurrent reads + a single writer without blocking.
        self._conn.executescript("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
        self._conn.executescript(SCHEMA)

    # ── Catalog ────────────────────────────────────────────────────────────

    def get_doc_id_by_hash(self, content_hash: str) -> str | None:
        row = self._conn.execute("SELECT doc_id FROM documents WHERE content_hash = ?", (content_hash,)).fetchone()
        return row["doc_id"] if row else None

    def list_documents(self) -> list[dict]:
        """Lightweight metadata for every doc — used to populate the in-memory catalog."""
        rows = self._conn.execute(
            """SELECT doc_id, type, path, doc_name, doc_description,
                      page_count, line_count, content_hash
               FROM documents"""
        ).fetchall()
        return [dict(r) for r in rows]

    def get_metadata(self, doc_id: str) -> dict | None:
        row = self._conn.execute(
            """SELECT doc_id, type, path, doc_name, doc_description,
                      page_count, line_count, content_hash, indexed_at
               FROM documents WHERE doc_id = ?""",
            (doc_id,),
        ).fetchone()
        return dict(row) if row else None

    # ── Writes ─────────────────────────────────────────────────────────────

    def upsert_document(
        self,
        doc_id: str,
        *,
        type: str,
        path: str,
        doc_name: str,
        doc_description: str,
        structure: list[dict],
        content_hash: str | None,
        page_count: int | None = None,
        line_count: int | None = None,
    ) -> None:
        # Strip text from the persisted tree — text lives in the nodes table.
        slim = json.dumps(_strip_text(structure), ensure_ascii=False).encode("utf-8")
        blob = _compress(slim)
        self._conn.execute(
            """INSERT OR REPLACE INTO documents
               (doc_id, type, path, doc_name, doc_description,
                page_count, line_count, content_hash, compressed,
                structure_blob, indexed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                doc_id,
                type,
                path,
                doc_name,
                doc_description,
                page_count,
                line_count,
                content_hash,
                int(_COMPRESSED),
                blob,
                time.time(),
            ),
        )

    def insert_md_nodes(self, doc_id: str, structure: list[dict]) -> None:
        """Persist one row per MD tree node (text keyed by line_num)."""
        rows = []
        for n in _flatten_md_nodes(structure):
            text_blob = _compress(n["text"].encode("utf-8")) if n["text"] else None
            rows.append(
                (
                    doc_id,
                    n["node_id"],
                    n["parent_id"],
                    n["title"],
                    n["summary"],
                    n["line_start"],
                    n["line_end"],
                    text_blob,
                )
            )
        if not rows:
            return
        with self._conn:
            self._conn.execute("DELETE FROM nodes WHERE doc_id = ?", (doc_id,))
            self._conn.executemany(
                """INSERT INTO nodes
                   (doc_id, node_id, parent_id, title, summary,
                    line_start, line_end, text_blob)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )

    def insert_pdf_pages(self, doc_id: str, pages: list[dict]) -> None:
        """Persist one row per PDF page. node_id = 'page_N', line_start = page number."""
        rows = []
        for p in pages:
            page_num = p["page"]
            content = p.get("content") or ""
            text_blob = _compress(content.encode("utf-8")) if content else None
            rows.append(
                (
                    doc_id,
                    f"page_{page_num}",
                    None,
                    f"Page {page_num}",
                    "",
                    page_num,
                    page_num,
                    text_blob,
                )
            )
        if not rows:
            return
        with self._conn:
            self._conn.execute("DELETE FROM nodes WHERE doc_id = ?", (doc_id,))
            self._conn.executemany(
                """INSERT INTO nodes
                   (doc_id, node_id, parent_id, title, summary,
                    line_start, line_end, text_blob)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )

    # ── Reads ──────────────────────────────────────────────────────────────

    def get_structure(self, doc_id: str) -> list[dict]:
        row = self._conn.execute(
            "SELECT structure_blob, compressed FROM documents WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        if not row or row["structure_blob"] is None:
            return []
        raw = _decompress(row["structure_blob"]) if row["compressed"] else row["structure_blob"]
        return json.loads(raw.decode("utf-8"))

    def get_content_by_lines(self, doc_id: str, line_nums: list[int]) -> list[dict]:
        """
        Return [{'page': line_num, 'content': text}, ...] for any node whose
        [line_start, line_end] overlaps the requested range. Index-backed.
        """
        if not line_nums:
            return []
        lo, hi = min(line_nums), max(line_nums)
        rows = self._conn.execute(
            """SELECT line_start, text_blob FROM nodes
               WHERE doc_id = ? AND line_start <= ? AND line_end >= ?
               ORDER BY line_start""",
            (doc_id, hi, lo),
        ).fetchall()
        out = []
        for r in rows:
            text = ""
            if r["text_blob"] is not None:
                text = _decompress(r["text_blob"]).decode("utf-8")
            out.append({"page": r["line_start"], "content": text})
        return out

    def get_pdf_pages(self, doc_id: str, page_nums: list[int]) -> list[dict]:
        """Random-access lookup for specific PDF pages."""
        if not page_nums:
            return []
        placeholders = ",".join("?" * len(page_nums))
        rows = self._conn.execute(
            f"""SELECT line_start AS page, text_blob FROM nodes
                WHERE doc_id = ? AND line_start IN ({placeholders})
                ORDER BY line_start""",
            (doc_id, *page_nums),
        ).fetchall()
        out = []
        for r in rows:
            text = ""
            if r["text_blob"] is not None:
                text = _decompress(r["text_blob"]).decode("utf-8")
            out.append({"page": r["page"], "content": text})
        return out

    def close(self) -> None:
        self._conn.close()


# ── Module-level structure cache ──────────────────────────────────────────
# Parsing the JSON tree is the most repeated cost during agent loops.
# Keyed by (db_path, doc_id) so multiple workspaces don't collide.


@lru_cache(maxsize=256)
def _cached_structure(db_path: str, doc_id: str) -> str:
    store = SQLiteStore(db_path)
    try:
        return json.dumps(store.get_structure(doc_id), ensure_ascii=False)
    finally:
        store.close()


def get_cached_structure_json(db_path: str, doc_id: str) -> str:
    return _cached_structure(db_path, doc_id)


def invalidate_structure_cache(db_path: str | None = None, doc_id: str | None = None) -> None:
    """Clear cache entries (call after re-indexing)."""
    _cached_structure.cache_clear()

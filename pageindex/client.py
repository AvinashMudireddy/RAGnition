import asyncio
import concurrent.futures
import json
import os
import uuid
from pathlib import Path

import PyPDF2

from .page_index import page_index
from .page_index_md import md_to_tree
from .retrieve import get_document, get_document_structure, get_page_content
from .store import (
    SQLiteStore,
    get_cached_structure_json,
    hash_file,
    invalidate_structure_cache,
)
from .utils import ConfigLoader

DB_FILENAME = "pageindex.db"
LEGACY_META = "_meta.json"


def _normalize_retrieve_model(model: str) -> str:
    """Preserve supported Agents SDK prefixes and route other provider paths via LiteLLM."""
    passthrough_prefixes = ("litellm/", "openai/")
    if not model or "/" not in model:
        return model
    if model.startswith(passthrough_prefixes):
        return model
    return f"litellm/{model}"


class PageIndexClient:
    """
    A client for indexing and retrieving document content.

    Storage: SQLite (one .db per workspace).
        • Catalog + compressed structure tree live on the documents row.
        • Per-section / per-page text lives in the nodes table, indexed by line range.
        • Re-indexing the same file (same SHA-256) is a no-op.

    The public API is unchanged; ``self.documents`` still exposes a dict of doc metadata.
    """

    def __init__(self, api_key: str = None, model: str = None, retrieve_model: str = None, workspace: str = None):
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
        elif not os.getenv("OPENAI_API_KEY") and os.getenv("CHATGPT_API_KEY"):
            os.environ["OPENAI_API_KEY"] = os.getenv("CHATGPT_API_KEY")
        self.workspace = Path(workspace).expanduser() if workspace else None
        overrides = {}
        if model:
            overrides["model"] = model
        if retrieve_model:
            overrides["retrieve_model"] = retrieve_model
        opt = ConfigLoader().load(overrides or None)
        self.model = opt.model
        self.retrieve_model = _normalize_retrieve_model(opt.retrieve_model or self.model)

        self.store: SQLiteStore | None = None
        self.db_path: str | None = None
        self.documents: dict = {}

        if self.workspace:
            self.workspace.mkdir(parents=True, exist_ok=True)
            self.db_path = str(self.workspace / DB_FILENAME)
            self.store = SQLiteStore(self.db_path)
            self._migrate_legacy_workspace_if_needed()
            self._load_catalog()

    # ── Indexing ──────────────────────────────────────────────────────────

    def index(self, file_path: str, mode: str = "auto") -> str:
        """Index a document. Returns a document_id. Idempotent on identical file content."""
        file_path = os.path.abspath(os.path.expanduser(file_path))
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        # Dedup: identical bytes → return existing doc_id without re-running the LLM.
        content_hash = hash_file(file_path)
        if self.store:
            existing = self.store.get_doc_id_by_hash(content_hash)
            if existing:
                print(f"Cached (hash hit): {os.path.basename(file_path)} → {existing}")
                return existing

        ext = os.path.splitext(file_path)[1].lower()
        is_pdf = ext == ".pdf"
        is_md = ext in [".md", ".markdown"]
        doc_id = str(uuid.uuid4())

        if mode == "pdf" or (mode == "auto" and is_pdf):
            print(f"Indexing PDF: {file_path}")
            result = page_index(
                doc=file_path,
                model=self.model,
                if_add_node_summary="yes",
                if_add_node_text="yes",
                if_add_node_id="yes",
                if_add_doc_description="yes",
            )
            pages = []
            with open(file_path, "rb") as f:
                pdf_reader = PyPDF2.PdfReader(f)
                for i, page in enumerate(pdf_reader.pages, 1):
                    pages.append({"page": i, "content": page.extract_text() or ""})

            doc_record = {
                "id": doc_id,
                "type": "pdf",
                "path": file_path,
                "doc_name": result.get("doc_name", ""),
                "doc_description": result.get("doc_description", ""),
                "page_count": len(pages),
                "structure": result["structure"],
                "pages": pages,
                "content_hash": content_hash,
            }
            if self.store:
                self.store.upsert_document(
                    doc_id,
                    type="pdf",
                    path=file_path,
                    doc_name=doc_record["doc_name"],
                    doc_description=doc_record["doc_description"],
                    structure=doc_record["structure"],
                    content_hash=content_hash,
                    page_count=len(pages),
                )
                self.store.insert_pdf_pages(doc_id, pages)
                invalidate_structure_cache()

        elif mode == "md" or (mode == "auto" and is_md):
            print(f"Indexing Markdown: {file_path}")
            coro = md_to_tree(
                md_path=file_path,
                if_thinning=False,
                if_add_node_summary="yes",
                summary_token_threshold=200,
                model=self.model,
                if_add_doc_description="yes",
                if_add_node_text="yes",
                if_add_node_id="yes",
            )
            try:
                asyncio.get_running_loop()
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    result = pool.submit(asyncio.run, coro).result()
            except RuntimeError:
                result = asyncio.run(coro)

            doc_record = {
                "id": doc_id,
                "type": "md",
                "path": file_path,
                "doc_name": result.get("doc_name", ""),
                "doc_description": result.get("doc_description", ""),
                "line_count": result.get("line_count", 0),
                "structure": result["structure"],
                "content_hash": content_hash,
            }
            if self.store:
                self.store.upsert_document(
                    doc_id,
                    type="md",
                    path=file_path,
                    doc_name=doc_record["doc_name"],
                    doc_description=doc_record["doc_description"],
                    structure=doc_record["structure"],
                    content_hash=content_hash,
                    line_count=doc_record["line_count"],
                )
                self.store.insert_md_nodes(doc_id, doc_record["structure"])
                invalidate_structure_cache()
        else:
            raise ValueError(f"Unsupported file format for: {file_path}")

        # Update in-memory catalog (lightweight when persisted).
        if self.store:
            light = {k: v for k, v in doc_record.items() if k not in ("structure", "pages")}
            self.documents[doc_id] = light
        else:
            self.documents[doc_id] = doc_record

        print(f"Indexing complete. Document ID: {doc_id}")
        return doc_id

    # ── Catalog & migration ───────────────────────────────────────────────

    def _load_catalog(self) -> None:
        """Hydrate self.documents with lightweight metadata for every stored doc."""
        if not self.store:
            return
        for row in self.store.list_documents():
            self.documents[row["doc_id"]] = {
                "id": row["doc_id"],
                "type": row["type"],
                "path": row["path"],
                "doc_name": row["doc_name"],
                "doc_description": row["doc_description"],
                "page_count": row["page_count"],
                "line_count": row["line_count"],
                "content_hash": row["content_hash"],
            }

    def _migrate_legacy_workspace_if_needed(self) -> None:
        """One-time migration: pull legacy {doc_id}.json files into the SQLite store."""
        if not self.workspace or not self.store:
            return
        # Skip if the SQLite catalog already has rows.
        if self.store.list_documents():
            return
        legacy_files = [p for p in self.workspace.glob("*.json") if p.name != LEGACY_META and p.is_file()]
        if not legacy_files:
            return

        print(f"Migrating {len(legacy_files)} legacy doc(s) into SQLite store…")
        migrated = 0
        for path in legacy_files:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    doc = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                print(f"  Skip corrupt legacy file {path.name}: {e}")
                continue
            doc_id = doc.get("id") or path.stem
            doc_type = doc.get("type", "")
            structure = doc.get("structure", []) or []
            doc_path = doc.get("path", "")
            content_hash = None
            if doc_path and os.path.exists(doc_path):
                try:
                    content_hash = hash_file(doc_path)
                except OSError:
                    pass
            self.store.upsert_document(
                doc_id,
                type=doc_type,
                path=doc_path,
                doc_name=doc.get("doc_name", ""),
                doc_description=doc.get("doc_description", ""),
                structure=structure,
                content_hash=content_hash,
                page_count=doc.get("page_count"),
                line_count=doc.get("line_count"),
            )
            if doc_type == "md":
                self.store.insert_md_nodes(doc_id, structure)
            elif doc_type == "pdf" and doc.get("pages"):
                self.store.insert_pdf_pages(doc_id, doc["pages"])
            migrated += 1
        print(f"Migration complete: {migrated} doc(s).")

    # ── Backward-compat shim ──────────────────────────────────────────────

    def _ensure_doc_loaded(self, doc_id: str) -> None:
        """
        Older callers (e.g. hybrid_rag's indexer) walk ``doc_info["structure"]`` to
        gather section summaries. Hydrate it on demand from the SQLite store.
        """
        doc = self.documents.get(doc_id)
        if not doc:
            return
        if doc.get("structure") is None and self.store:
            doc["structure"] = self.store.get_structure(doc_id)

    # ── Tool methods ──────────────────────────────────────────────────────

    def get_document(self, doc_id: str) -> str:
        return get_document(self.documents, doc_id)

    def get_document_structure(self, doc_id: str) -> str:
        if self.store:
            return get_cached_structure_json(self.db_path, doc_id)
        return get_document_structure(self.documents, doc_id)

    def get_page_content(self, doc_id: str, pages: str) -> str:
        if self.store:
            doc = self.documents.get(doc_id)
            doc_type = doc.get("type") if doc else None
            return get_page_content(
                self.documents,
                doc_id,
                pages,
                store=self.store,
                doc_type=doc_type,
            )
        return get_page_content(self.documents, doc_id, pages)

"""
Concrete embedder: OpenAI embeddings + LanceDB vector store.

Swap this out by implementing BaseEmbedder for a different embedding model or vector DB.
"""

import hashlib
import json
import time

import lancedb
import openai
import tiktoken

from ..base import BaseEmbedder, Document

MAX_EMBED_TOKENS = 8000
_enc = tiktoken.get_encoding("cl100k_base")


def _truncate(text: str, max_tokens: int = MAX_EMBED_TOKENS) -> str:
    tokens = _enc.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return _enc.decode(tokens[:max_tokens])


class OpenAILanceDBEmbedder(BaseEmbedder):
    """Embeds document summaries with OpenAI and stores in LanceDB."""

    def __init__(
        self,
        db_path: str = "lancedb_store",
        embedding_model: str = "text-embedding-3-small",
        table_name: str = "corpus_docs",
        section_table_name: str = "corpus_sections",
    ):
        self.client = openai.OpenAI()
        self.db = lancedb.connect(db_path)
        self.embedding_model = embedding_model
        self.table_name = table_name
        self.section_table_name = section_table_name
        self._table = None
        self._section_table = None

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding, truncating if needed."""
        text = _truncate(text)
        response = self.client.embeddings.create(input=text, model=self.embedding_model)
        return response.data[0].embedding

    def _get_existing_doc_ids(self) -> set[str]:
        """Return doc IDs already stored in the table, or empty set if table doesn't exist."""
        try:
            tbl = self.db.open_table(self.table_name)
            df = tbl.to_pandas()
            return set(df["id"].tolist())
        except Exception:
            return set()

    def _get_existing_section_ids(self) -> set[str]:
        """Return section IDs already stored in the section table, or empty set if it doesn't exist."""
        try:
            tbl = self.db.open_table(self.section_table_name)
            df = tbl.to_pandas()
            return set(df["id"].tolist())
        except Exception:
            return set()

    @staticmethod
    def _build_section_id(doc: Document, section: dict) -> str:
        """Create a deterministic ID for a document section."""
        unique_payload = {
            "doc_id": doc.doc_id,
            "title": section.get("title", ""),
            "summary": section.get("summary", ""),
            "line_num": section.get("line_num"),
            "path_text": section.get("path_text", ""),
        }
        encoded = json.dumps(unique_payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(encoded.encode("utf-8")).hexdigest()

    def _build_section_text(self, doc: Document, section: dict) -> str:
        """Build embedding text for a section candidate."""
        parts = [f"Document: {doc.doc_name}"]
        if doc.description:
            parts.append(f"Document description: {doc.description}")

        path_text = section.get("path_text") or ""
        title = section.get("title") or ""
        summary = section.get("summary") or ""
        line_num = section.get("line_num")

        if path_text:
            parts.append(f"Section path: {path_text}")
        elif title:
            parts.append(f"Section title: {title}")
        if summary:
            parts.append(f"Section summary: {summary}")
        if line_num is not None:
            parts.append(f"Anchor line: {line_num}")

        return "\n".join(parts)

    def store_documents(self, documents: list[Document]) -> None:
        """Embed document- and section-level summaries into LanceDB, skipping existing records."""
        t0 = time.time()
        existing_ids = self._get_existing_doc_ids()
        existing_section_ids = self._get_existing_section_ids()

        new_docs = [d for d in documents if d.doc_id not in existing_ids]
        skipped = len(documents) - len(new_docs)
        if skipped:
            print(f"Skipped {skipped} already-embedded doc(s)")

        # Build records for new docs
        new_records = []
        for doc in new_docs:
            all_sections = doc.metadata.get("all_sections", [])
            doc_text = f"Document: {doc.doc_name}\n\nDescription: {doc.description}\n\nSections:\n" + "\n".join(
                all_sections
            )
            embedding = self.embed_text(doc_text)
            new_records.append(
                {
                    "id": doc.doc_id,
                    "doc_name": doc.doc_name,
                    "doc_description": doc.description,
                    "sections_overview": doc.sections_overview,
                    "vector": embedding,
                }
            )

        # Build records for new sections from all indexed docs
        new_section_records = []
        for doc in documents:
            section_records = doc.metadata.get("section_records", [])
            for section in section_records:
                section_text = self._build_section_text(doc, section)
                if not section_text.strip():
                    continue

                section_id = self._build_section_id(doc, section)
                if section_id in existing_section_ids:
                    continue

                embedding = self.embed_text(section_text)
                new_section_records.append(
                    {
                        "id": section_id,
                        "doc_id": doc.doc_id,
                        "doc_name": doc.doc_name,
                        "section_title": section.get("title", ""),
                        "section_summary": section.get("summary", ""),
                        "section_path": section.get("path_text", ""),
                        "line_num": section.get("line_num") if section.get("line_num") is not None else -1,
                        "candidate_range": str(section.get("line_num")) if section.get("line_num") is not None else "",
                        "depth": section.get("depth", 0),
                        "vector": embedding,
                    }
                )

        if not new_records and existing_ids:
            self._table = self.db.open_table(self.table_name)

        if new_records and existing_ids:
            # Append new docs to existing table
            tbl = self.db.open_table(self.table_name)
            tbl.add(new_records)
            self._table = tbl
        elif new_records:
            # Create new table
            self._table = self.db.create_table(self.table_name, new_records, mode="overwrite")

        if not new_section_records and existing_section_ids:
            self._section_table = self.db.open_table(self.section_table_name)

        if new_section_records and existing_section_ids:
            section_tbl = self.db.open_table(self.section_table_name)
            section_tbl.add(new_section_records)
            self._section_table = section_tbl
        elif new_section_records:
            self._section_table = self.db.create_table(self.section_table_name, new_section_records, mode="overwrite")

        print(
            f"Embedded {len(new_records)} new doc(s) and {len(new_section_records)} new section(s) "
            f"in LanceDB in {time.time() - t0:.1f}s"
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Search for the most relevant documents by query."""
        tbl = self._table or self.db.open_table(self.table_name)
        q_emb = self.embed_text(query)
        results = tbl.search(q_emb).limit(top_k).to_pandas()
        return results[["id", "doc_name", "doc_description", "_distance"]].to_dict("records")

    def search_sections(self, query: str, top_k: int = 10) -> list[dict]:
        """Search the section-level vector index for likely candidate ranges."""
        tbl = self._section_table or self.db.open_table(self.section_table_name)
        q_emb = self.embed_text(query)
        results = tbl.search(q_emb).limit(top_k).to_pandas()
        columns = [
            "id",
            "doc_id",
            "doc_name",
            "section_title",
            "section_summary",
            "section_path",
            "line_num",
            "candidate_range",
            "depth",
            "_distance",
        ]
        return results[columns].to_dict("records")

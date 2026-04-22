"""
Concrete indexer: PageIndex tree structure builder.

Swap this out by implementing BaseIndexer for a different structural indexer.
"""

import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from pageindex import PageIndexClient

from ..base import BaseIndexer, Document


class PageIndexStructuralIndexer(BaseIndexer):
    """Builds hierarchical tree structures using PageIndex."""

    def __init__(self, workspace: str = "pageindex_workspace"):
        self.workspace = workspace
        self.pi_client = PageIndexClient(workspace=workspace)

    def index(self, file_path: str) -> Document:
        """Index a single markdown file."""
        file_path = os.path.abspath(file_path)
        basename = os.path.basename(file_path)
        # Strip .md/.markdown extension so doc_name matches PageIndex's LLM-generated name
        doc_name = basename
        for ext in (".md", ".markdown"):
            if doc_name.endswith(ext):
                doc_name = doc_name[: -len(ext)]
                break

        # Check cache — match by absolute path, then by filename of stored path,
        # then by PageIndex doc_name (LLM-generated, may differ from filename)
        existing = next(
            (did for did, d in self.pi_client.documents.items() if d.get("path") == file_path),
            None,
        )
        if existing is None:
            existing = next(
                (did for did, d in self.pi_client.documents.items() if os.path.basename(d.get("path", "")) == basename),
                None,
            )
        if existing is None:
            existing = next(
                (did for did, d in self.pi_client.documents.items() if d.get("doc_name") == doc_name),
                None,
            )
        if existing:
            doc_id = existing
            print(f"Cached: {doc_name}")
        else:
            doc_id = self.pi_client.index(file_path, mode="md")
            print(f"Indexed: {doc_name}")

        self.pi_client._ensure_doc_loaded(doc_id)
        doc_info = self.pi_client.documents[doc_id]

        # Collect section summaries and structured section metadata
        description = doc_info.get("doc_description", "")
        section_records = self._collect_section_records(doc_info.get("structure", []))
        sections = self._format_section_summaries(section_records)

        return Document(
            doc_id=doc_id,
            doc_name=doc_name,
            path=file_path,
            description=description,
            sections_overview="\n".join(sections[:20]),
            metadata={
                "all_sections": sections,
                "section_records": section_records,
                "section_count": len(section_records),
            },
        )

    def index_corpus(self, corpus_dir: str, pattern: str = "*.md") -> list[Document]:
        """Index all markdown files in a directory."""
        md_files = glob.glob(os.path.join(corpus_dir, pattern))
        print(f"Found {len(md_files)} files in {corpus_dir}")

        t0 = time.time()
        documents = [self.index(f) for f in md_files]
        print(f"PageIndex: {len(documents)} docs indexed in {time.time() - t0:.1f}s")
        return documents

    def get_document_structure(self, doc_id: str) -> str:
        """Return the tree structure JSON for a document."""
        self.pi_client._ensure_doc_loaded(doc_id)
        return self.pi_client.get_document_structure(doc_id)

    def get_page_content(self, doc_id: str, pages: str) -> str:
        """Return content for specific line ranges."""
        self.pi_client._ensure_doc_loaded(doc_id)
        return self.pi_client.get_page_content(doc_id, pages)

    def get_document_metadata(self, doc_id: str) -> str:
        """Return document metadata JSON."""
        return self.pi_client.get_document(doc_id)

    @staticmethod
    def _collect_section_records(nodes: list, parent_titles: list[str] | None = None) -> list[dict]:
        """Recursively collect structured section metadata from the tree."""
        parent_titles = parent_titles or []
        records = []
        for node in nodes:
            title = (node.get("title") or "").strip()
            summary = (node.get("summary") or node.get("prefix_summary") or "").strip()
            line_num = node.get("line_num")
            current_path = [*parent_titles, title] if title else [*parent_titles]

            if title or summary or line_num is not None:
                records.append(
                    {
                        "title": title,
                        "summary": summary,
                        "line_num": line_num,
                        "path": current_path,
                        "path_text": " > ".join(current_path),
                        "depth": len(current_path),
                    }
                )

            if node.get("nodes"):
                records.extend(PageIndexStructuralIndexer._collect_section_records(node["nodes"], current_path))
        return records

    @staticmethod
    def _format_section_summaries(section_records: list[dict]) -> list[str]:
        """Convert structured section records into embedding-friendly summary strings."""
        summaries = []
        for record in section_records:
            path_text = record.get("path_text") or record.get("title") or ""
            summary = record.get("summary") or ""
            if path_text and summary:
                summaries.append(f"{path_text}: {summary}")
            elif path_text:
                summaries.append(path_text)
            elif summary:
                summaries.append(summary)
        return summaries

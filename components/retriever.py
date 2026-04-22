"""
Concrete retriever: uses vector search on doc-level embeddings.

Swap this out by implementing BaseRetriever for a different retrieval strategy
(e.g. BM25, hybrid search, re-ranking).
"""

from ..base import BaseEmbedder, BaseRetriever, Document


class VectorDocRetriever(BaseRetriever):
    """Finds relevant documents using vector similarity on doc-level embeddings."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        use_section_prefilter: bool = True,
        section_hits_per_doc: int = 3,
        section_search_k: int | None = None,
    ):
        self.embedder = embedder
        self.use_section_prefilter = use_section_prefilter
        self.section_hits_per_doc = section_hits_per_doc
        self.section_search_k = section_search_k

    @staticmethod
    def _group_section_hits(
        section_hits: list[dict], top_doc_ids: set[str], per_doc_limit: int
    ) -> dict[str, list[dict]]:
        """Group section hits by doc_id and keep only the strongest candidates per doc."""
        grouped: dict[str, list[dict]] = {}
        for hit in section_hits:
            doc_id = hit.get("doc_id")
            if doc_id not in top_doc_ids:
                continue
            grouped.setdefault(doc_id, []).append(hit)

        for doc_id, hits in grouped.items():
            hits.sort(key=lambda item: item.get("_distance", float("inf")))
            grouped[doc_id] = hits[:per_doc_limit]
        return grouped

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        """Return top-k most relevant documents based on embedding similarity."""
        results = self.embedder.search(query, top_k=top_k)
        top_doc_ids = {r["id"] for r in results}

        section_hits_by_doc: dict[str, list[dict]] = {}
        if self.use_section_prefilter and hasattr(self.embedder, "search_sections") and top_doc_ids:
            section_search_k = self.section_search_k or max(top_k * self.section_hits_per_doc * 3, top_k)
            raw_section_hits = self.embedder.search_sections(query, top_k=section_search_k)
            section_hits_by_doc = self._group_section_hits(raw_section_hits, top_doc_ids, self.section_hits_per_doc)

        documents = []
        for r in results:
            section_hits = section_hits_by_doc.get(r["id"], [])
            candidate_ranges = [hit.get("candidate_range", "") for hit in section_hits if hit.get("candidate_range")]
            documents.append(
                Document(
                    doc_id=r["id"],
                    doc_name=r["doc_name"],
                    path="",
                    description=r.get("doc_description", ""),
                    metadata={
                        "distance": r["_distance"],
                        "candidate_sections": section_hits,
                        "candidate_ranges": candidate_ranges,
                    },
                )
            )

        print(f"Retrieved {len(documents)} docs:")
        for d in documents:
            range_suffix = ""
            if d.metadata.get("candidate_ranges"):
                range_suffix = f" | candidate ranges: {', '.join(d.metadata['candidate_ranges'])}"
            print(f"{d.doc_name} (distance: {d.metadata['distance']:.4f}){range_suffix}")

        return documents

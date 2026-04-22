"""
Concrete extractor: uses PageIndex agent to extract answers from a single document.

Swap this out by implementing BaseExtractor for a different extraction strategy
(e.g. chunk-based retrieval, map-reduce, direct context stuffing).

Optimizations:
- Pre-loads document structure into the prompt (saves 1 LLM round-trip)
- Uses gpt-4.1-nano by default for fast, non-reasoning inference.
  (Avoid gpt-5-nano here — it's a reasoning model and spends hidden CoT
   tokens, often making it 3-4× slower than 4.1-nano for tool-calling.)
- Supports parallel extraction across multiple documents
- Caches agent instances per document
- Limits agent max turns to prevent excessive tool calls
"""

import asyncio
import concurrent.futures
import hashlib
import json
import time

from agents import Agent, Runner, function_tool, set_tracing_disabled

from ..base import BaseExtractor, BaseIndexer, Document
from .synthesizer import StructuredResponse

set_tracing_disabled(True)


def _compact_structure(structure_json: str, max_summary_chars: int = 160) -> str:
    """
    Render the PageIndex tree as a compact indented outline instead of JSON.
    Drops everything except title + summary + line_num. Cuts tokens ~60-70%
    versus the raw JSON tree, which dramatically lowers prefill latency.
    """
    try:
        tree = json.loads(structure_json)
    except (TypeError, json.JSONDecodeError):
        return structure_json

    lines: list[str] = []

    def walk(nodes, depth=0):
        indent = "  " * depth
        for n in nodes:
            title = (n.get("title") or "").strip()
            ln = n.get("line_num") or n.get("line_start")
            summary = (n.get("summary") or n.get("prefix_summary") or "").strip()
            if len(summary) > max_summary_chars:
                summary = summary[: max_summary_chars - 1] + "…"
            head = f"{indent}- L{ln}" if ln else f"{indent}-"
            if title:
                head += f" {title}"
            if summary:
                head += f" — {summary}"
            lines.append(head)
            if n.get("nodes"):
                walk(n["nodes"], depth + 1)

    walk(tree)
    return "\n".join(lines)


class PageIndexAgentExtractor(BaseExtractor):
    """Uses an LLM agent with PageIndex tools to extract answers from a document."""

    def __init__(self, indexer: BaseIndexer, llm_model: str = "gpt-4.1-nano", max_turns: int = 2):
        self.indexer = indexer
        self.llm_model = llm_model
        self.max_turns = max_turns
        self._agent_cache: dict[str, Agent] = {}

    @staticmethod
    def _candidate_ranges(document: Document) -> list[str]:
        """Return candidate line ranges attached by retrieval."""
        return [value for value in document.metadata.get("candidate_ranges", []) if value]

    @staticmethod
    def _candidate_sections_text(document: Document) -> str:
        """Render section-level retrieval hits into a prompt hint block."""
        section_hits = document.metadata.get("candidate_sections", [])
        if not section_hits:
            return ""

        lines = []
        for hit in section_hits:
            path = hit.get("section_path") or hit.get("section_title") or "(untitled section)"
            candidate_range = hit.get("candidate_range") or "unknown"
            distance = hit.get("_distance")
            summary = hit.get("section_summary") or ""
            suffix = f" | distance={distance:.4f}" if isinstance(distance, (float, int)) else ""
            if summary:
                lines.append(f"- {path} @ {candidate_range}{suffix}: {summary}")
            else:
                lines.append(f"- {path} @ {candidate_range}{suffix}")
        return "\n".join(lines)

    def _agent_cache_key(self, document: Document) -> str:
        """Cache per document and candidate-range set so query hints stay aligned."""
        payload = {
            "doc_id": document.doc_id,
            "candidate_ranges": self._candidate_ranges(document),
            "candidate_sections": [
                {
                    "section_path": hit.get("section_path"),
                    "candidate_range": hit.get("candidate_range"),
                }
                for hit in document.metadata.get("candidate_sections", [])
            ],
        }
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(encoded.encode("utf-8")).hexdigest()

    def _get_agent(self, document: Document) -> Agent:
        """Get or create a cached agent for a document."""
        cache_key = self._agent_cache_key(document)
        if cache_key in self._agent_cache:
            return self._agent_cache[cache_key]

        did = document.doc_id
        doc_name = document.doc_name
        indexer = self.indexer

        # Pre-load structure into the prompt to skip a tool call.
        # We compact the JSON tree to an indented outline (titles + summaries +
        # line numbers only), which typically cuts the prompt by 60-70% — the
        # biggest single contributor to extraction latency.
        raw_structure = indexer.get_document_structure(did)
        structure = _compact_structure(raw_structure)
        candidate_ranges = self._candidate_ranges(document)
        candidate_sections_text = self._candidate_sections_text(document)
        candidate_guidance = ""
        if candidate_ranges:
            candidate_guidance = (
                "RETRIEVAL HINTS (highest-priority places to inspect first):\n"
                f"Preferred ranges: {', '.join(candidate_ranges)}\n"
            )
            if candidate_sections_text:
                candidate_guidance += f"Top section hits:\n{candidate_sections_text}\n"

        @function_tool
        def get_page_content(pages: str) -> str:
            """Get text content of specific line ranges. Use tight ranges: e.g. '5-7', '3,8', '12'."""
            return indexer.get_page_content(did, pages)

        agent = Agent(
            name="DocumentExtractor",
            instructions=f"""You are a financial analyst. You are searching document: {doc_name}.

DOCUMENT STRUCTURE (already loaded — do NOT call get_document_structure):
{structure}

{candidate_guidance}

TOOL USE:
- Start with the retrieval hint ranges above when they exist.
- Use the structure above to identify relevant sections and line ranges.
- Call get_page_content(pages="...") with tight line ranges to fetch content.
- Expand beyond the hint ranges only if they do not answer the question.
- Do NOT call get_document_structure() — it's already provided above.

FINAL OUTPUT:
Return a JSON object matching the StructuredResponse schema with:
  - answer: a concise prose answer based only on tool output, citing the section.
  - data_points: list of {{metric, value, unit (R'm, %, cents, times, etc.), reference (section/year)}}.
If no relevant data was found, return an empty data_points list and say so in answer.""",
            tools=[get_page_content],
            model=self.llm_model,
            output_type=StructuredResponse,
        )

        self._agent_cache[cache_key] = agent
        return agent

    def extract(self, document: Document, question: str):
        """Run an agent that navigates the document structure to find the answer.

        Returns a StructuredResponse (answer + data_points). The synthesizer
        will short-circuit and skip its own LLM parse call.
        """
        print(f"Extracting from: {document.doc_name}")
        t0 = time.time()

        agent = self._get_agent(document)

        async def _run():
            r = await Runner.run(agent, question, max_turns=self.max_turns)
            return r.final_output

        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                out = pool.submit(asyncio.run, _run()).result()
        except RuntimeError:
            out = asyncio.run(_run())
        print(f"extract took {time.time() - t0:.2f}s")
        return out

    async def _extract_async(self, document: Document, question: str) -> dict:
        """Async extraction for parallel use."""
        agent = self._get_agent(document)
        r = await Runner.run(agent, question, max_turns=self.max_turns)
        return {"doc": document.doc_name, "answer": r.final_output}

    def extract_parallel(self, documents: list[Document], question: str) -> list[dict]:
        """Extract from multiple documents in parallel."""
        print(f"Parallel extraction from {len(documents)} docs...")

        async def _run_all():
            tasks = [self._extract_async(doc, question) for doc in documents]
            return await asyncio.gather(*tasks)

        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                return pool.submit(asyncio.run, _run_all()).result()
        except RuntimeError:
            return asyncio.run(_run_all())

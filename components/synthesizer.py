"""
Concrete synthesizer: combines multi-doc extractions into a final structured answer.

Swap this out by implementing BaseSynthesizer for a different output format
or synthesis strategy.
"""

import openai
from pydantic import BaseModel

from ..base import BaseSynthesizer, QueryResult


class DataPoint(BaseModel):
    metric: str
    value: str
    unit: str
    reference: str


class StructuredResponse(BaseModel):
    answer: str
    data_points: list[DataPoint]


class LLMSynthesizer(BaseSynthesizer):
    """Synthesizes multi-doc answers and optionally extracts structured data points."""

    def __init__(self, llm_model: str = "gpt-5-mini"):
        self.llm_model = llm_model
        self.client = openai.OpenAI()

    def synthesize(self, question: str, extractions: list[dict], structured: bool = True) -> QueryResult:
        """
        Combine extractions from multiple documents into a final answer.

        Fast paths:
            • If a single extraction already returned a ``StructuredResponse``,
              we return it directly — saves one full LLM round-trip (~5s).
            • If only one extraction is present (any type), we skip the
              multi-doc combine step.

        Args:
            question: Original question.
            extractions: List of {"doc": name, "answer": text|StructuredResponse}.
            structured: If True, ensure DataPoints are populated.
        """
        sources = [e["doc"] for e in extractions]

        # ── Fast path: single extraction already structured ───────────────
        if len(extractions) == 1 and isinstance(extractions[0]["answer"], StructuredResponse):
            sr: StructuredResponse = extractions[0]["answer"]
            return QueryResult(
                answer=sr.answer,
                data_points=[dp.model_dump() for dp in sr.data_points],
                sources=sources,
                raw_extractions=extractions,
            )

        # Normalise extractions to text for the combine prompt.
        def _as_text(a):
            if isinstance(a, StructuredResponse):
                dps = "\n".join(f"- {dp.metric}: {dp.value} {dp.unit} (ref: {dp.reference})" for dp in a.data_points)
                return a.answer + (f"\n\nData points:\n{dps}" if dps else "")
            return a

        # ── Single doc, free-text extraction ──────────────────────────────
        if len(extractions) == 1:
            raw_answer = _as_text(extractions[0]["answer"])
        else:
            combined = "\n\n".join(f"[From {e['doc']}]:\n{_as_text(e['answer'])}" for e in extractions)
            resp = self.client.responses.create(
                model=self.llm_model,
                instructions="Synthesize answers from multiple documents into one coherent response. Cite which document each fact comes from.",
                input=f"Question: {question}\n\nAnswers:\n{combined}",
            )
            raw_answer = resp.output_text

        if not structured:
            return QueryResult(answer=raw_answer, sources=sources, raw_extractions=extractions)

        # ── Fallback: text → DataPoints (the slow path we now usually skip) ──
        resp = self.client.responses.parse(
            model=self.llm_model,
            instructions="""Extract data points from the answer.
Each data point has: metric name, value, unit (R'm, %, cents, times), and reference (section/year/document).
Also provide a clean summary answer.""",
            input=f"Question: {question}\n\nAnswer to parse:\n{raw_answer}",
            text_format=StructuredResponse,
        )
        parsed = resp.output_parsed

        return QueryResult(
            answer=parsed.answer,
            data_points=[dp.model_dump() for dp in parsed.data_points],
            sources=sources,
            raw_extractions=extractions,
        )

"""
Query Pipeline: retrieves relevant docs → extracts answers → synthesizes result.

Each step is an independent component that can be swapped out.
"""

import time

from .base import BaseExtractor, BaseRetriever, BaseSynthesizer, QueryResult


class QueryPipeline:
    """
    Pipeline: question → retrieve docs → extract per-doc answers → synthesize.

    Components (all swappable):
        retriever:   Finds relevant docs from corpus (e.g. VectorDocRetriever)
        extractor:   Extracts answers from a single doc (e.g. PageIndexAgentExtractor)
        synthesizer: Combines multi-doc answers (e.g. LLMSynthesizer)

    Usage:
        pipeline = QueryPipeline(retriever, extractor, synthesizer)
        result = pipeline.run("What was headline earnings?")
        print(result.answer)
        for dp in result.data_points:
            print(dp)
    """

    def __init__(
        self,
        retriever: BaseRetriever,
        extractor: BaseExtractor,
        synthesizer: BaseSynthesizer,
    ):
        self.retriever = retriever
        self.extractor = extractor
        self.synthesizer = synthesizer

    def retrieve(self, question: str, top_k: int = 3):
        """Step 1: Find relevant documents."""
        return self.retriever.retrieve(question, top_k=top_k)

    def extract(self, documents, question: str) -> list[dict]:
        """Step 2: Extract answers from each document (parallel if supported)."""
        if hasattr(self.extractor, "extract_parallel") and len(documents) > 1:
            return self.extractor.extract_parallel(documents, question)
        extractions = []
        for doc in documents:
            answer = self.extractor.extract(doc, question)
            extractions.append({"doc": doc.doc_name, "answer": answer})
        return extractions

    def synthesize(self, question: str, extractions: list[dict], structured: bool = True) -> QueryResult:
        """Step 3: Synthesize extractions into a final answer."""
        return self.synthesizer.synthesize(question, extractions, structured=structured)

    def run(self, question: str, top_docs: int = 2, structured: bool = True) -> QueryResult:
        """
        Run the full query pipeline: retrieve → extract → synthesize.

        Args:
            question: User's question.
            top_docs: Number of documents to retrieve.
            structured: Whether to extract structured DataPoints.

        Returns:
            QueryResult with answer, data_points, sources.
        """
        print("=" * 60)
        print("QUERY PIPELINE")
        print(f"Question: {question}")
        print("=" * 60)
        t_total = time.time()

        # Step 1: Retrieve
        print("Step 1: Finding relevant documents...")
        t = time.time()
        documents = self.retrieve(question, top_k=top_docs)
        print(f"retrieve took {time.time() - t:.2f}s")

        # Step 2: Extract
        print("Step 2: Extracting answers from documents...")
        t = time.time()
        extractions = self.extract(documents, question)
        print(f"extract total {time.time() - t:.2f}s")

        # Step 3: Synthesize
        print("Step 3: Synthesizing final answer...")
        t = time.time()
        result = self.synthesize(question, extractions, structured=structured)
        print(f"synthesize took {time.time() - t:.2f}s")

        print("\n" + "=" * 60)
        print(f"ANSWER  (total {time.time() - t_total:.2f}s):")
        print("=" * 60)
        print(result.answer)

        if result.data_points:
            print("Data Points:")
            for dp in result.data_points:
                print(f"{dp['metric']}: {dp['value']} {dp['unit']} (ref: {dp['reference']})")

        print(f"\n📎 Sources: {', '.join(result.sources)}")

        return result

"""Evidence gating and user-facing answer construction."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from time import perf_counter
import re

from src.generation import MAX_GENERATED_POINTS, ModelConfig, ModelError, Point, generate
from src.retrieval import (
    ABSOLUTE_DENSE_FLOOR, MIN_EVIDENCE_TERMS, Chunk, Hit, SearchIndex, clean, concepts_for, token_counts,
)

BROAD_TERMS = frozenset("""
task stream query warehouse pipeline sql slow run problem issue mistake status job table file
start time data result statement number found see look check troubleshoot wait stopped work
""".split())
MAX_QUESTION = 1000
MULTI_QUESTION = re.compile(r"\?\s+|\s+(?:and|then)\s+(?=(?:how|where|why|what|which|when|can|does|is|do|should)\b)", re.I)


@dataclass(frozen=True)
class Answer:
    question: str
    status: str
    mode: str
    retrieval: str
    orchestration: str
    model: str | None
    message: str
    sources: tuple[Chunk, ...]
    points: tuple[Point, ...]
    candidates: tuple[Hit, ...]
    elapsed_ms: float

    def as_dict(self) -> dict:
        data = asdict(self)
        for row in data["candidates"]:
            row["concepts"] = sorted(row["concepts"])
            row["terms"] = sorted(row["terms"])
        return data


def evidence_terms(hit: Hit) -> frozenset[str]:
    return hit.terms - BROAD_TERMS


def is_supported(hit: Hit, method: str) -> bool:
    enough_words = len(evidence_terms(hit)) >= MIN_EVIDENCE_TERMS
    if method == "keyword":
        return enough_words
    return hit.dense >= ABSOLUTE_DENSE_FLOOR and (enough_words or bool(hit.concepts))


def choose_context(index: SearchIndex, question: str, method: str, hits: list[Hit]) -> list[Chunk]:
    parts = [part for part in MULTI_QUESTION.split(question) if token_counts(part)]
    if len(parts) > 1:
        selected = {}
        for part in parts:
            options = index.search(part, method)
            best = next((hit.chunk for hit in options if is_supported(hit, method)), None)
            if best is None:
                return []
            selected[best.id] = best
        return list(selected.values())

    supported = [hit for hit in hits if is_supported(hit, method)]
    if not supported:
        return []
    primary = supported[0]
    context = [primary.chunk]
    for alternative in supported[1:]:
        novel_concepts = alternative.concepts - primary.concepts
        novel_terms = evidence_terms(alternative) - evidence_terms(primary)
        if novel_concepts and novel_terms and alternative.score >= primary.score * 0.69:
            context.append(alternative.chunk)
            break
    return context


class Assistant:
    def __init__(self, index: SearchIndex, model: ModelConfig | None = None, backend: str = "auto"):
        self.index = index
        self.model = model
        self.orchestration = "stdlib"
        self.chain = None
        if backend not in ("auto", "langchain", "stdlib"):
            raise ValueError("The backend must be auto, langchain, or stdlib.")
        if backend == "stdlib" and model:
            raise ValueError("Local model mode requires the LangChain backend.")
        if backend != "stdlib":
            try:
                from langchain_core.runnables import RunnableLambda
            except ModuleNotFoundError as error:
                if error.name != "langchain_core" or backend == "langchain" or model:
                    raise
            else:
                retrieve = RunnableLambda(self._retrieve, name="retrieve_snowflake_notes")
                compose = RunnableLambda(self._compose, name="compose_grounded_answer")
                self.chain = retrieve | compose
                self.orchestration = "langchain"

    def _retrieve(self, request: dict) -> dict:
        question, method = request["question"], request["method"]
        hits = self.index.search(question, method)
        context = choose_context(self.index, question, method, hits)
        return {**request, "hits": hits, "context": context}

    def _compose(self, request: dict) -> Answer:
        question, method = request["question"], request["method"]
        hits, context = request["hits"], request["context"]
        status = "answered"
        mode = "extractive"
        points: list[Point] = []
        sources: list[Chunk] = []
        message = "Retrieved guidance from the indexed source notes."
        model_name = self.model.model if self.model else None

        if not context:
            question_terms = token_counts(question).keys()
            has_broad_topic = bool(question_terms & {"task", "stream", "query", "warehouse", "copy"})
            if has_broad_topic and not concepts_for(question) and len(question_terms - BROAD_TERMS) <= 2:
                status = "clarify"
                message = ("What symptom are you seeing? Share the relevant Snowflake object type "
                           "and the error, wait metric, or run state.")
            else:
                status = "insufficient_evidence"
                message = "The indexed Snowflake notes do not contain enough evidence to answer this question."
        elif self.model and len(context) <= MAX_GENERATED_POINTS:
            try:
                points = generate(self.model, question, context)
            except ModelError as error:
                mode = "extractive_fallback"
                message = f"{error} Showing retrieved notes."
            else:
                mode = "local_model"
                if points:
                    source_ids = {point.source for point in points}
                    sources = [chunk for chunk in context if chunk.id in source_ids]
                    message = "Generated locally and checked against the cited passages."
                else:
                    status = "insufficient_evidence"
                    message = "The local model found insufficient evidence in the retrieved notes."

        if status == "answered" and mode != "local_model":
            sources = context
            points = [Point(chunk.text, chunk.id, chunk.text) for chunk in sources]
        elapsed_ms = (perf_counter() - request["started"]) * 1000
        return Answer(question, status, mode, method, self.orchestration, model_name, message,
                      tuple(sources), tuple(points), tuple(hits), elapsed_ms)

    def answer(self, question: str, method: str = "hybrid") -> Answer:
        started = perf_counter()
        question = clean(question)
        if not question or len(question) > MAX_QUESTION:
            raise ValueError(f"Question length must be between 1 and {MAX_QUESTION} characters.")
        request = {"question": question, "method": method, "started": started}
        if self.chain:
            from langsmith import tracing_context

            with tracing_context(enabled=False):
                return self.chain.invoke(request)
        return self._compose(self._retrieve(request))

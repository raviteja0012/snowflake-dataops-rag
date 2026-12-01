"""Versioned source notes, SQLite persistence, and hybrid retrieval."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b, sha256
import json
from math import log, sqrt
from pathlib import Path
import re
import sqlite3
import struct
import unicodedata
from urllib.parse import urlparse

INDEX_FORMAT = "3"
DIMENSIONS = 512
VECTOR = struct.Struct(f"<{DIMENSIONS}f")
CHUNK_WORDS = 100
TOP_K = 4
ABSOLUTE_DENSE_FLOOR = 0.18
MIN_EVIDENCE_TERMS = 2

STOP = frozenset("""
a about after already also am an and another any are as at back be been before
being by can could did do does doing during each for from get give had has have
help how i if in into is it its just last me my need next now of often on only
or our out please really should so some than that the their then there these
they this those to too trying up use used using very want was we were what when
where which while who why will with would you your snowflake
""".split())

# Add stable features for Snowflake operations vocabulary without an external model.
PHRASES = {
    "task-state": (
        "task history", "task_history", "task did not run", "didn't fire", "did not fire",
        "job never ran", "task didn't run", "suspended", "missed schedule", "didn't kick off",
    ),
    "task-trigger": ("triggered task", "event-triggered", "watches a stream", "new changes arrive"),
    "task-skip": ("skipped", "when condition", "guard expression", "condition evaluates to false"),
    "stream-offset": (
        "offset", "bookmark", "checkpoint", "consume", "consumes", "consumption",
        "change records", "delta", "committed dml", "dml transaction",
    ),
    "stream-stale": ("stale", "staleness", "stale_after", "retention", "expired changes"),
    "stream-view": ("stream on a view", "view stream", "false positive", "stream_has_data"),
    "staged-file": ("staged file", "staged csv", "file format", "conversion", "parsing"),
    "load-validation": (
        "validation mode", "validation_mode", "return_all_errors", "dry run", "preflight",
        "without loading", "before inserting",
    ),
    "previous-copy": ("previous copy", "prior copy", "past copy", "copy job", "job_id"),
    "load-history": ("copy_history", "copy history", "load history", "load activity", "snowpipe"),
    "query-queue": (
        "queue", "queued", "provision", "provisioning", "provisioned", "overload",
        "overloaded", "concurrency wait", "waiting for compute",
    ),
    "query-history": ("query_history", "query history", "statement history", "recent statement", "recent statements"),
    "history-fresh": ("result_limit", "just finished", "recent sql statement", "recent statements"),
    "history-account": ("account_usage", "account usage", "45 minutes", "reporting lag", "view lag"),
    "query-spill": ("spill", "spills", "spilled", "spillage", "memory pressure", "out of memory"),
    "warehouse-cost": ("auto_suspend", "auto-suspend", "auto suspend", "minimum billing", "60 seconds", "billed"),
}
NORMALIZE = {
    "tasks": "task", "streams": "stream", "warehouses": "warehouse", "queries": "query",
    "statements": "statement", "schedules": "schedule", "resumed": "resume", "resumes": "resume",
    "rows": "row", "files": "file", "errors": "error", "changes": "change",
    "commits": "commit", "committed": "commit", "loads": "load", "loaded": "load",
    "advances": "advance", "execution": "run", "runs": "run", "skips": "skipped",
    "milliseconds": "millisecond", "positions": "position", "waited": "wait",
}
PHRASE_PATTERNS = {
    concept: re.compile(r"(?<![a-z0-9])(?:" + "|".join(map(re.escape, forms)) + r")(?![a-z0-9])")
    for concept, forms in PHRASES.items()
}
TERM = re.compile(r"[a-z0-9]+(?:[_$][a-z0-9]+)*")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


@dataclass(frozen=True)
class Chunk:
    id: str
    topic: str
    title: str
    url: str
    text: str

    @property
    def searchable(self) -> str:
        return f"{self.title} {self.text}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    keyword: float
    dense: float
    concepts: frozenset[str]
    terms: frozenset[str]


def clean(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def token_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for token in TERM.findall(text.casefold()):
        parts = (token, *re.split(r"[_$]", token)) if "_" in token or "$" in token else (token,)
        for part in parts:
            if part and part not in STOP:
                counts[NORMALIZE.get(part, part)] += 1
    return counts


def concepts_for(text: str) -> frozenset[str]:
    lowered = text.casefold()
    return frozenset(name for name, pattern in PHRASE_PATTERNS.items() if pattern.search(lowered))


@lru_cache(maxsize=8192)
def feature_position(feature: str) -> tuple[int, int]:
    digest = blake2b(feature.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest[:2], "little") % DIMENSIONS, 1 if digest[2] & 1 else -1


def embedding(text: str) -> tuple[float, ...]:
    """Project lexical and concept features into a unit-length local vector."""
    vector = [0.0] * DIMENSIONS
    features = {word: 1 + log(count) for word, count in token_counts(text).items()}
    features.update({f"topic:{concept}": 2.2 for concept in concepts_for(text)})
    for name, weight in sorted(features.items()):
        position, sign = feature_position(name)
        vector[position] += sign * weight
    length = sqrt(sum(value * value for value in vector))
    return tuple(value / length for value in vector) if length else tuple(vector)


def parse_corpus(raw: bytes) -> tuple[dict, list[Chunk]]:
    corpus = json.loads(raw)
    chunks = []
    section_ids = set()
    for section in corpus["sections"]:
        source = urlparse(section["url"])
        if source.scheme != "https" or source.netloc != "docs.snowflake.com":
            raise ValueError(f"Invalid Snowflake source URL for {section['id']}")
        if not re.fullmatch(r"[a-z0-9-]+", section["id"]) or section["id"] in section_ids:
            raise ValueError(f"Invalid or duplicate section ID: {section['id']}")
        section_ids.add(section["id"])
        text = clean(" ".join(section["paragraphs"]))
        if not text:
            raise ValueError(f"Empty section: {section['id']}")
        blocks = []
        current: list[str] = []
        for sentence in SENTENCE_BREAK.split(text):
            words = sentence.split()
            if current and len(current) + len(words) > CHUNK_WORDS:
                blocks.append(" ".join(current))
                current = []
            if len(words) > CHUNK_WORDS:
                blocks.extend(
                    " ".join(words[start:start + CHUNK_WORDS])
                    for start in range(0, len(words), CHUNK_WORDS)
                )
            else:
                current.extend(words)
        if current:
            blocks.append(" ".join(current))
        chunks.extend(
            Chunk(f"{section['id']}-{part}", section["topic"], section["title"], section["url"], block)
            for part, block in enumerate(blocks, 1)
        )
    if not chunks:
        raise ValueError("The corpus must contain at least one indexed chunk.")
    return {"version": corpus["version"], "reviewed_on": corpus["reviewed_on"]}, chunks


class SearchIndex:
    def __init__(self, rows: list, metadata: dict):
        self.metadata = metadata
        self.chunks = {row[0]: Chunk(*row[:5]) for row in rows}
        self.vectors = {row[0]: VECTOR.unpack(row[5]) for row in rows}
        self.terms = {key: token_counts(chunk.searchable) for key, chunk in self.chunks.items()}
        self.concepts = {key: concepts_for(chunk.searchable) for key, chunk in self.chunks.items()}
        self.lengths = {key: sum(terms.values()) for key, terms in self.terms.items()}
        self.mean_length = sum(self.lengths.values()) / len(self.lengths)
        self.document_frequency: Counter[str] = Counter()
        for terms in self.terms.values():
            self.document_frequency.update(terms.keys())

    @classmethod
    def open(cls, corpus: Path, db: Path) -> SearchIndex:
        """Rebuild stale content in one transaction, then load a matching snapshot."""
        raw = corpus.read_bytes()
        fingerprint = sha256(raw + INDEX_FORMAT.encode()).hexdigest()
        db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(db, timeout=10)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS index_meta
                   (singleton INTEGER PRIMARY KEY CHECK (singleton = 1), fingerprint TEXT, metadata TEXT)"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chunks
                   (id TEXT PRIMARY KEY, topic TEXT, title TEXT, url TEXT, text TEXT, vector BLOB)"""
            )
            existing = connection.execute(
                "SELECT fingerprint, metadata FROM index_meta WHERE singleton = 1"
            ).fetchone()
            if existing is None or existing[0] != fingerprint:
                metadata, chunks = parse_corpus(raw)
                metadata["fingerprint"] = fingerprint
                connection.execute("DELETE FROM chunks")
                connection.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                    ((chunk.id, chunk.topic, chunk.title, chunk.url, chunk.text,
                      VECTOR.pack(*embedding(chunk.searchable))) for chunk in chunks),
                )
                connection.execute(
                    "INSERT OR REPLACE INTO index_meta VALUES (1, ?, ?)",
                    (fingerprint, json.dumps(metadata)),
                )
            else:
                metadata = json.loads(existing[1])
            rows = connection.execute(
                "SELECT id, topic, title, url, text, vector FROM chunks ORDER BY id"
            ).fetchall()
        return cls(rows, metadata)

    def keyword_score(self, match: frozenset[str], key: str) -> float:
        """BM25 with k1=1.2 and b=0.75."""
        score = 0.0
        for term in sorted(match):
            frequency = self.terms[key][term]
            document_frequency = self.document_frequency[term]
            idf = log(1 + (len(self.chunks) - document_frequency + 0.5) / (document_frequency + 0.5))
            penalty = 1.2 * (0.25 + 0.75 * self.lengths[key] / self.mean_length)
            score += idf * frequency * 2.2 / (frequency + penalty)
        return score

    def search(self, question: str, mode: str = "hybrid", limit: int = TOP_K) -> list[Hit]:
        if mode not in ("keyword", "hybrid"):
            raise ValueError(f"Unknown retrieval mode: {mode}")
        query_terms = token_counts(question)
        query_vector = embedding(question) if mode == "hybrid" else ()
        query_concepts = concepts_for(question)
        scores = []
        for key, chunk in self.chunks.items():
            matches = frozenset(query_terms.keys() & self.terms[key].keys())
            keyword = self.keyword_score(matches, key)
            dense = sum(a * b for a, b in zip(query_vector, self.vectors[key]))
            shared_concepts = query_concepts & self.concepts[key]
            if keyword or (dense >= ABSOLUTE_DENSE_FLOOR and shared_concepts):
                scores.append(Hit(chunk, 0.0, keyword, dense, shared_concepts, matches))
        if mode == "keyword":
            return sorted(scores, key=lambda hit: (-hit.keyword, hit.chunk.id))[:limit]

        keyword_rank = self.ranks(scores, lambda hit: hit.keyword, minimum=0.0)
        dense_rank = self.ranks(scores, lambda hit: hit.dense, minimum=ABSOLUTE_DENSE_FLOOR)
        fused = []
        for hit in scores:
            key = hit.chunk.id
            score = keyword_rank.get(key, 0.0) + dense_rank.get(key, 0.0)
            # A small concept bonus breaks ties in favor of domain-language variants.
            score += min(len(hit.concepts), 2) * 0.02
            fused.append(Hit(hit.chunk, score, hit.keyword, hit.dense, hit.concepts, hit.terms))
        return sorted(fused, key=lambda hit: (-hit.score, hit.chunk.id))[:limit]

    @staticmethod
    def ranks(hits, metric, minimum: float) -> dict[str, float]:
        candidates = sorted((hit for hit in hits if metric(hit) > minimum),
                            key=lambda hit: (-metric(hit), hit.chunk.id))
        return {hit.chunk.id: 1 / (8 + rank) for rank, hit in enumerate(candidates, 1)}

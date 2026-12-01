from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app import CORPUS, ROOT
from src.answer import Assistant
from src.generation import ModelError, verify_points
from src.retrieval import SearchIndex, parse_corpus
from src.web import page


class AssistantTests(unittest.TestCase):
    def setUp(self):
        cache = ROOT / ".rag"
        cache.mkdir(exist_ok=True)
        self.scratch = TemporaryDirectory(dir=cache, prefix="test-")
        self.addCleanup(self.scratch.cleanup)
        self.db = Path(self.scratch.name) / "index.sqlite3"
        self.index = SearchIndex.open(CORPUS, self.db)
        self.assistant = Assistant(self.index, backend="auto")

    def test_reopen_existing_index(self):
        self.assertEqual(self.index.chunks, SearchIndex.open(CORPUS, self.db).chunks)

    def test_versioned_rebuild(self):
        corpus_path = Path(self.scratch.name) / "corpus.json"
        raw = json.loads(CORPUS.read_text(encoding="utf-8"))
        raw["version"] = "test-rebuild"
        raw["sections"] = raw["sections"][:1]
        corpus_path.write_text(json.dumps(raw), encoding="utf-8")
        rebuilt = SearchIndex.open(corpus_path, self.db)
        self.assertEqual(rebuilt.metadata["version"], "test-rebuild")
        self.assertEqual(len(rebuilt.chunks), 1)
        self.assertEqual(rebuilt.chunks, SearchIndex.open(corpus_path, self.db).chunks)

    def test_long_sections_are_split(self):
        raw = {"version": "test", "reviewed_on": "2026-11-30", "sections": [{
            "id": "long", "topic": "Test", "title": "Long source",
            "url": "https://docs.snowflake.com/en/",
            "paragraphs": [" ".join(["word"] * 220)],
        }]}
        _, chunks = parse_corpus(json.dumps(raw).encode())
        self.assertEqual([len(chunk.text.split()) for chunk in chunks], [100, 100, 20])

    def test_cited_answer_survives_json_round_trip(self):
        result = self.assistant.answer("Can a SELECT consume a Snowflake stream and move its offset?")
        encoded = json.loads(json.dumps(result.as_dict()))
        self.assertEqual(encoded["status"], "answered")
        self.assertEqual(encoded["sources"][0]["id"], "stream-offset-1")

    def test_ambiguous_and_unsupported_questions(self):
        self.assertEqual(self.assistant.answer("Why is the warehouse slow?").status, "clarify")
        self.assertEqual(self.assistant.answer("How do I bake sourdough bread?").status, "insufficient_evidence")

    def test_unrelated_clause_is_not_silently_ignored(self):
        queries = (
            "How long does warehouse provisioning take? What is my invoice balance?",
            "How can I validate a staged CSV without loading it? Where can I see Snowpipe load activity? "
            "Why does SELECT from a stream not advance its offset? How do I bake sourdough?",
        )
        for question in queries:
            with self.subTest(question=question):
                result = self.assistant.answer(question)
                self.assertEqual(result.status, "insufficient_evidence")
                self.assertFalse(result.points)

    def test_model_rejects_invalid_citation_and_changed_claim(self):
        source = self.index.chunks["warehouse-billing-1"]
        quote = "Warehouse compute is billed per second after a 60-second minimum when compute starts."
        for reference, claim in (("missing", quote), (source.id, quote.replace("60", "30"))):
            with self.subTest(reference=reference, claim=claim):
                output = json.dumps({"points": [{"source": reference, "quote": quote, "claim": claim}]})
                with self.assertRaises(ModelError):
                    verify_points(output, [source])
        stream = self.index.chunks["stream-offset-1"]
        reversed_claim = json.dumps({"points": [{
            "source": stream.id,
            "quote": "A plain SELECT can inspect a stream without advancing its offset.",
            "claim": "A plain SELECT advances the stream offset.",
        }]})
        with self.assertRaises(ModelError):
            verify_points(reversed_claim, [stream])

    def test_model_accepts_supported_paraphrase(self):
        source = self.index.chunks["stream-offset-1"]
        output = json.dumps({"points": [{
            "source": source.id,
            "quote": "A plain SELECT can inspect a stream without advancing its offset.",
            "claim": "A plain SELECT does not advance the stream offset.",
        }]})
        self.assertEqual(verify_points(output, [source])[0].source, source.id)

    def test_browser_escapes_question_text(self):
        rendered = page(self.assistant, question="<script>alert(1)</script>").decode()
        self.assertIn("&lt;script&gt;", rendered)
        self.assertNotIn("<script>", rendered)

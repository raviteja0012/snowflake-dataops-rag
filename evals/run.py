"""Run a labeled benchmark against the two retrieval methods."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import median

from app import CORPUS, INDEX, load_model_settings
from src.answer import Assistant
from src.generation import ModelConfig
from src.retrieval import SearchIndex

HERE = Path(__file__).resolve().parent


def score_case(assistant: Assistant, case: dict, method: str) -> dict:
    result = assistant.answer(case["question"], method)
    expected = set(case["sources"])
    actual = {source.id for source in result.sources}
    ranked = [hit.chunk.id for hit in result.candidates]
    answer_text = " ".join(point.text.casefold() for point in result.points)
    facts_met = [
        any(alternative.casefold() in answer_text for alternative in options)
        for options in case["facts"]
    ]
    expected_status = case.get("status", "answered")
    source_by_id = {source.id: source for source in result.sources}
    traceable = all(
        point.source in source_by_id and point.quote in source_by_id[point.source].text
        for point in result.points
    )
    passed = result.status == expected_status and expected <= actual and all(facts_met) and traceable
    return {
        "id": case["id"], "type": case["type"], "split": case["split"], "question": case["question"],
        "expected_status": expected_status, "status": result.status, "mode": result.mode,
        "expected_sources": sorted(expected), "returned_sources": sorted(actual),
        "top4": ranked, "all_required_retrieved_at_4": expected <= set(ranked) if expected else None,
        "facts_met": facts_met, "pass": passed, "elapsed_ms": round(result.elapsed_ms, 4),
        "points_count": len(result.points), "traceable_points": sum(
            point.source in source_by_id and point.quote in source_by_id[point.source].text
            for point in result.points
        ),
        "points": [{"text": point.text, "source": point.source, "quote": point.quote} for point in result.points],
    }


def fraction(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator, "denominator": denominator,
        "percent": round(100 * numerator / denominator, 2) if denominator else None,
    }


def summarize(rows: list[dict]) -> dict:
    retrieval = [row["all_required_retrieved_at_4"] for row in rows
                 if row["all_required_retrieved_at_4"] is not None]
    abstentions = [row for row in rows if row["expected_status"] != "answered"]
    latencies = sorted(row["elapsed_ms"] for row in rows)
    p95_index = max(0, (95 * len(latencies) + 99) // 100 - 1)
    return {
        "case_pass": fraction(sum(row["pass"] for row in rows), len(rows)),
        "all_required_retrieved_at_4": fraction(sum(retrieval), len(retrieval)),
        "correct_abstention_or_clarification": fraction(
            sum(row["status"] == row["expected_status"] for row in abstentions), len(abstentions)),
        "quote_traceability": fraction(sum(row["traceable_points"] for row in rows),
                                       sum(row["points_count"] for row in rows)),
        "p50_ms": round(median(latencies), 4),
        "p95_ms": latencies[p95_index],
        "max_ms": latencies[-1],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "langchain", "stdlib"), default="auto")
    parser.add_argument("--with-model", action="store_true")
    parser.add_argument("--split", choices=("all", "calibration", "holdout"), default="all")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.split != "all":
        cases = [case for case in cases if case["split"] == args.split]
    model = None
    if args.with_model:
        load_model_settings()
        model = ModelConfig.from_environment()
        if model is None:
            parser.error("--with-model requires DATAOPS_RAG_MODEL")
    index = SearchIndex.open(CORPUS, INDEX)
    assistant = Assistant(index, model, backend=args.backend)
    warmup = assistant.answer("Why is my warehouse slow?")
    report = {"run_at_utc": datetime.now(timezone.utc).isoformat(),
              "corpus": index.metadata["version"], "orchestration": assistant.orchestration,
              "model": model.model if model else None, "split": args.split,
              "untimed_process_warmup_ms": round(warmup.elapsed_ms, 4),
              "methods": {}}
    for method in ("keyword", "hybrid"):
        rows = [score_case(assistant, case, method) for case in cases]
        report["methods"][method] = {"summary": summarize(rows), "cases": rows}
        print(f"{method} {json.dumps(report['methods'][method]['summary'])}")
        for row in rows:
            if not row["pass"]:
                print(f"  {row['id']} {row['status']}, expected {row['expected_status']}, "
                      f"sources {row['returned_sources']}, expected {row['expected_sources']}, "
                      f"facts {row['facts_met']}")
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

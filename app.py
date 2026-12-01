"""Run the Snowflake DataOps Knowledge Assistant."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from src.answer import Assistant
from src.generation import ModelConfig
from src.retrieval import SearchIndex

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "data" / "corpus.json"
INDEX = ROOT / ".rag" / "index.sqlite3"
MODEL_VARS = {"DATAOPS_RAG_MODEL", "DATAOPS_RAG_PROTOCOL", "DATAOPS_RAG_PORT", "DATAOPS_RAG_MODEL_TIMEOUT"}


def load_model_settings() -> None:
    settings = ROOT / ".env"
    if not settings.is_file():
        return
    for line in settings.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip() in MODEL_VARS:
            os.environ.setdefault(name.strip(), value.strip())


def configure_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--backend", choices=("auto", "langchain", "stdlib"), default="auto")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Build or verify the versioned SQLite index.")
    ask = commands.add_parser("ask", help="Answer one question from the terminal.")
    ask.add_argument("question")
    ask.add_argument("--retrieval", choices=("hybrid", "keyword"), default="hybrid")
    ask.add_argument("--json", action="store_true")
    serve = commands.add_parser("serve", help="Serve the browser interface on loopback.")
    serve.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def main() -> int:
    args = configure_arguments()
    try:
        index = SearchIndex.open(args.corpus, args.index)
        if args.command == "index":
            print(f"Indexed {len(index.chunks)} chunks, corpus {index.metadata['version']}: {args.index}")
            return 0
        load_model_settings()
        assistant = Assistant(index, ModelConfig.from_environment(), backend=args.backend)
        if args.command == "serve":
            from src.web import serve
            serve(assistant, args.port)
        else:
            result = assistant.answer(args.question, args.retrieval)
            if args.json:
                print(json.dumps(result.as_dict(), indent=2))
            else:
                print(result.message)
                for point in result.points:
                    print(f"\n[{point.source}] {point.text}")
                for source in result.sources:
                    print(f"  [{source.id}] {source.url}")
                print(f"\n{result.orchestration} · {result.mode} · {result.retrieval} · {result.elapsed_ms:.1f} ms")
    except ModuleNotFoundError as error:
        if error.name != "langchain_core":
            raise
        print("Install the LangChain dependency with python -m pip install -r requirements.txt.", file=sys.stderr)
        return 2
    except (OSError, ValueError) as error:
        print(f"Unable to run the assistant: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Snowflake DataOps Knowledge Assistant

Snowflake data engineers can ask troubleshooting questions about task runs, streams, file loads, or warehouse performance through a local browser or terminal, using a curated corpus of official Snowflake references and aiming for 95% source-grounded answers with end-to-end response time below 10 seconds.

The application returns a cited diagnostic step, requests a clearer symptom, or reports insufficient evidence. It does not connect to a Snowflake account.

## Run it locally

Use Python 3.10 or later. The verified version was 3.12.14.

```shell
python -m pip install -r requirements.txt
python app.py --backend langchain index
python app.py --backend langchain serve
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). Choose an example or enter a question, then open the cited Snowflake sources or expand retrieval details. Stop the server with Ctrl+C.

```shell
python app.py --backend langchain ask "Why does a SELECT from my stream leave its offset unchanged?"
python app.py --backend langchain ask "How long can I look back in the COPY_HISTORY table function? How do I dry run a staged file before inserting rows?"
python app.py --backend langchain ask "Why is my warehouse slow?"
python -m unittest discover -s tests -v
python -m evals.run --backend langchain
```

If the package index is unavailable, `python app.py --backend stdlib serve` runs the same retrieval and extractive answer logic using the standard library.

## How it works

1. **Source ingest.** [The versioned corpus](data/corpus.json) contains original, attributed operational notes for 14 sections of Snowflake's public documentation, reviewed November 30, 2026. Ingest normalizes Unicode and whitespace, then groups complete sentences into chunks of at most 100 words. Each chunk carries a stable section ID, canonical source URL, title, and topic.
2. **Persistent index.** SQLite stores the chunks and normalized 512-dimensional vectors. The vectorizer uses deterministic signed feature hashing over lexical and Snowflake operations concept features. It requires no API or pretrained embedding weights. The index is rebuilt in a transaction when the content fingerprint or index format changes.
3. **Retrieval.** BM25 provides the baseline. Hybrid search combines BM25 and cosine ranks using reciprocal rank fusion and a small shared-concept bonus. The assistant first retrieves up to four candidates. Multiple questions are retrieved clause by clause. An evidence gate filters candidates and detects underspecified or unsupported requests.
4. **Answer composition.** A LangChain LCEL sequence wraps retrieval and composition. The default mode shows passages from the selected notes with citations. An optional local chat model drafts a concise answer with a supporting quote for each point. The app checks citation IDs and quote text, then applies lexical-overlap, numeric, and basic negation checks before displaying generated points. It shows retrieved notes when a response fails validation or requires more sources than the model's three-point format supports.

To refresh the corpus, review current Snowflake source pages, update the original notes and `reviewed_on` and `version` in `data/corpus.json`, then rerun the index command and benchmark. Restart a running web process to load the refreshed snapshot. The original Snowflake pages remain Snowflake's copyrighted documentation and are linked from each note.

## Optional local model

Start an installed Ollama model or an OpenAI-compatible local model server. Copy `.env.example` to `.env` and enter the loaded model name. Set `DATAOPS_RAG_PROTOCOL=openai` for an OpenAI-compatible endpoint. The app connects only to `127.0.0.1` and uses the selected port. Generated, extractive, and fallback responses are labeled in the UI.

```shell
python app.py --backend langchain ask "How can I validate a staged CSV without loading it?"
python -m evals.run --backend langchain --with-model --output evals/local-model-results.json
```

The submitted benchmark ran in extractive mode with real LangChain orchestration. The optional model adapter and citation checks were tested at the code level. An actual model was unavailable in that environment, so its answer quality and latency remain unmeasured.

## Evaluation and limitations

[Benchmark cases](evals/cases.json) cover 10 direct, four multi-source, two ambiguous, and three out-of-scope questions. [Results](evals/results.json) include the returned passages, sources retrieved in the top four, case rubric, and timing per response. The [design and demo guide](docs/design-and-demo.md) records the iterations, measured outcomes, and walkthrough.

Quote traceability checks whether a point's evidence appears in the cited indexed note. It cannot establish independent factual entailment for generated prose. The curated corpus is deliberately small, the fixed vectorizer depends on language coverage, and the local benchmark cannot predict larger-corpus or model-backed performance. No employer records, account credentials, or course handouts are part of the repository.

# Design and demo notes

## Problem and scope

A Snowflake on-call engineer investigating a missed job or slow load needs to locate the relevant history and understand the first check. This application narrows that search to cited guidance on tasks, streams, file ingestion, query history, and warehouse behavior. It is read-only guidance, with no account connection and no live execution.

The design uses original operational notes that point to official public Snowflake documentation as of November 30, 2026. The index and its fingerprint are persisted locally. Curation is manual so each short note can retain a verifiable citation and stay independent of the source site's page layout.

## Architecture

```mermaid
flowchart TB
  notes["Versioned source notes"] --> ingest["Normalize, chunk, and embed"]
  ingest --> index["SQLite index"]
  question["Browser or terminal question"] --> retrieve["BM25 and cosine retrieval"]
  index --> retrieve
  retrieve --> gate{"Evidence sufficient?"}
  gate -->|Yes| compose["Cited extract or local model"]
  gate -->|No| clarify["Clarify or abstain"]
```

The browser and command line invoke the same LangChain chain. Source URLs are bound to the selected chunks, and the model is optional. Questions are processed locally and are excluded from LangSmith tracing.

## Actual AI-assisted implementation

The coding request directed the implementation to use “Python ingestion/cleaning/versioned corpus, chunking, embedding, persistent index, dense+keyword hybrid retrieval, grounded cited answers and insufficient-evidence fallback.” A later requirement added real LangChain orchestration and a working UI. The implementation used Codex to draft the code, run a benchmark, inspect errors, and revise the retrieval logic. The actual application-generation prompt is in [src/generation.py](../src/generation.py).

| Iteration | Observation | Change |
|---|---|---|
| Keyword baseline | Early rubric runs could retrieve the right chunk in the top four yet return another task note or fail to select both required sources. | Added concept-enhanced dense vectors, rank fusion, and independent retrieval for question clauses. |
| Hybrid calibration | Eight of nine cases passed. “Information Schema” matched both query history and file load history. | Reduced reliance on the shared phrase and added the “recent statement” distinction to the existing query history concept and source note. |
| First full benchmark | Hybrid passed 18 of 19 and keyword passed 15 of 19. The hybrid miss was a holdout question phrased “waited to provision.” | Added provisioning verb variants and reran the same cases as regression tests. The rerun is not a fresh holdout. |

The next meaningful validation is a blinded question set written by someone who did not build the corpus. Testing a genuine local model separately would quantify answer synthesis and performance after the retrieval checks.

## Evaluation rubric

A case passes when it returns the expected status and required source IDs, contains all required fact groups, and makes its evidence traceable. Case scores are automated phrase checks and can penalize valid paraphrases. The top-four metric requires all expected sources, including both sources in multi-source cases. Traceability checks that the quoted support exists in the cited note. P95 is the nearest-rank estimate for warmed questions and excludes index creation, server setup, and network time. Raw outputs and latencies are in [evals/results.json](../evals/results.json).

| Measured result | Keyword BM25 | Hybrid |
|---|---:|---:|
| Full case pass | 15/19 | 19/19 |
| All expected sources among the top four | 14/14 | 14/14 |
| Correct clarification or abstention | 5/5 | 5/5 |
| Returned passages traceable to cited notes | 13/13 | 18/18 |
| Warm p50 | 0.31 ms | 1.03 ms |
| Warm p95 | 0.57 ms | 3.25 ms |

The rerun used Python 3.12.14 and LangChain Core 1.7.6 in extractive mode. Nine unit tests also passed. The unchanged top-four counts show that the improvement came from selecting more useful context and handling multi-part asks.

## Walkthrough under five minutes

| Time | Show |
|---|---|
| 0:00–0:35 | Introduce the on-call troubleshooting user, four coverage areas, and the choice to use curated official sources. |
| 0:35–1:15 | Show the source-note JSON and run `python app.py --backend langchain index`. Point to the source URL and stable chunk ID. |
| 1:15–2:10 | Ask “Why does a SELECT from my stream leave its offset unchanged?” Show the cited DML commit guidance and open the official link. |
| 2:10–3:00 | Ask “How long can I look back in the COPY_HISTORY table function? How do I dry run a staged file before inserting rows?” Show both cited notes. |
| 3:00–3:35 | Ask “Why is my warehouse slow?” Show the clarifying question. |
| 3:35–4:30 | Show the actual Codex change that disambiguated Information Schema query history from file load history, then show the recorded benchmark and disclose that it measured extractive mode. |

---
title: Research Paper Assistant
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.9.1
app_file: gradio_app.py
pinned: false
---

# The Relay

A cited question-answering pipeline over three arXiv papers, built to be measured under load:
UNDERSTAND → RETRIEVE (local tool) → DECIDE (branch / widen-and-retry loop / degrade) → DRAFT (streamed model call) → CHECK (verify, regenerate once, or refuse).
Real model calls go to Groq's free tier over raw HTTP. Load beyond the free tier goes to a stand-in server calibrated from real measurements.

Every tunable is in `config.toml`. Any value can also be overridden for one run with `--set section.key=value`.

## Setup (Windows, Python 3.11)

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env        # then put your key in .env (never committed, never printed)
```

## Upload-and-chat interface

Start the Streamlit app with `streamlit run app.py`. The chat is ready to use with the
three included research papers. Optionally add one or more text-based PDFs (50 MB
combined limit) from the sidebar; they are searched alongside the included papers.
The app builds a session-specific FAISS index and keeps recent turns in Streamlit
session state so follow-up questions can use conversational context. Source references
include the document name and PDF page. Scanned PDFs need OCR before upload. The app
asks you to confirm API usage before sending questions to Groq; set `GROQ_API_KEY` in
`.env`. Uploaded document indexes and chat history are session-local and are not
persisted across a new session. Chat request text is not written to the benchmark trace.

## Run order (one command per step)

| # | Step | Command | Uses real budget? |
|---|---|---|---|
| 1 | Fetch exact paper versions, record sha256 | `python fetch_papers.py` | no |
| 2 | Inspect extraction quality | `python index.py --inspect` | no |
| 3 | Build BM25 + FAISS dense indexes (all chunk sizes in config) | `python index.py --build` | no |
| 4 | Retrieval latency per setting | `python retrieve.py --bench` | no |
| 5 | Which models your key can use | `python probe_groq.py models` | no chat tokens |
| 6 | One request: headers, usage, reasoning? | `python probe_groq.py smoke` | 1 req |
| 7 | Latency distribution (3 prompt sizes) | `python probe_groq.py latency --n 8` | ~24 req, ~27K tok |
| 8 | Concurrency ramp 1/2/4/8 | `python probe_groq.py ramp --per-level 6` | ~24 req, ~5K tok |
| 9 | Reach the per-minute limit once, time recovery | `python probe_groq.py limit` | ~50 req, ~1K tok |
| 10 | Fit the stand-in to step 7 | `python calibrate.py fit` | no |
| 11 | Real vs stand-in comparison table | `python calibrate.py compare` | no |
| 12 | Load scenarios (stand-in) | `python run.py --scenario steady` (also `burst`, `sustained_overload`, `limit_halved`, `daily_exhausted`) | no |
| 13 | Retry storm: naive policy, same load | `python run.py --scenario limit_halved --label limit_halved_naive --set retry.mode=\"naive\"` | no |
| 14 | Small real load run | `python run.py --scenario real_steady --source real` | ~13 req |
| 15 | Quality eval, all retrieval settings | `python run.py --eval --source real` then `python grade.py <run_id>` for each | 20 req per setting |
| 16 | Quality cost of degrading under pressure | `python run.py --eval --source real --settings c400_p16_k4_rerank --set pressure.force=\"close\"` | 20 req |
| 17 | Every table, from the raw files | `python analyze.py` | no |
| 18 | Slowest request, split into waiting / working / retrying | `python analyze.py --slow 1 --scenario sustained_overload` | no |
| 19 | Recompute and cross-check | `python analyze.py --verify` | no |
| 20 | Unit tests | `python -m pytest -q tests` | no |
| 21 | Submission check | `python check_submission.py` | no |

Every real run prints its estimated requests and tokens and waits for you to type `yes`.
The daily counter in `data/daily_budget.json` is shared by every script and synced from Groq's `x-ratelimit-remaining-requests` header.
Use `python run.py --archive` to start from an empty `results.csv`. It moves the old files to `runs/archive/`.

The dense indexes use FAISS `IndexFlatIP` over L2-normalized embeddings, giving exact cosine-similarity search. Existing indexes can be upgraded without re-embedding or changing `results.csv` by running `python index.py --build-faiss`.

### Budget plan (estimates from config; free tier is about 1,000 requests and 200,000 tokens per day per model)

Each answer costs about 2,000 tokens (4 passages × 400 tokens + prompt + up to 300 output).
The quality eval is the expensive part: 4 settings × 20 questions is about 160K tokens, roughly 80% of a day.
Suggested split:

- **Day 1:** probe (steps 5–9) plus eval for 2 settings.
- **Day 2:** eval for 2 settings, the degraded eval, and `real_steady`.

Groq's limits are per model, so the fallback model has its own quota. That is documented provider behaviour, not a second account. Decide whether you want to rely on it; see DECISIONS.md.

## Conventions in results.csv (one row per request, generated by code only)

| Column | Meaning |
|---|---|
| request_id | `<scenario>-<source>-<UTC run time>-<n>`, unique |
| scenario | load scenario, `eval`, `real_baseline` (probe), or `ask` |
| source | `real` or `stand-in` |
| start_time | ISO 8601 UTC with milliseconds; the moment the request arrived |
| first_token_ms | arrival → first visible token the user receives, **including** queueing, rate-limiter waits, retrieval and checks. Filled only when status=ok. In `hold` mode the first token is released after the check passes. In `stream` mode it is the first streamed draft token. A refusal's first token is the refusal text. |
| total_ms | arrival → reply complete; for failures, arrival → the moment it failed, was shed, or the user gave up |
| status | `ok` (answered or correctly refused) · `rate_limited` (shed by our queue, refused by our limiter because the wait would outlast the user, provider 429 after retries, or the instant daily-budget reply) · `timeout` (user gave up = patience deadline passed, or a model call timed out) · `error` (5xx/network after retries, tool failed twice) |
| retries | model-call retries summed over all steps |
| tokens_in / tokens_out | summed over every model call, including failed attempts. From the provider's `usage` field when present; otherwise a tiktoken estimate, flagged per request in trace.jsonl |
| retrieval_setting | e.g. `c400_p16_k4_rerank`; `@close` marks a forced degraded run; `none` for probe rows |
| answer_grade | eval rows only, confirmed by hand in grade.py |

Durations are measured with `time.perf_counter()`. On Windows, asyncio's clock (`time.monotonic`) ticks only every 15.6 ms (`time.get_clock_info("monotonic")`), so it is used for deadlines only.

`trace.jsonl` holds, per request, every event with a millisecond offset: queue enter/leave, limiter waits, retrieval tool start/end, each model attempt with headers and Retry-After, retries and backoffs, degrade decisions, first token, give-up. It also has queue-length samples every 250 ms.

## The stand-in (`standin_server.py`)

- **Endpoint:** OpenAI-compatible `/openai/v1/chat/completions` with SSE streaming and usage in the final chunk.
- **Latency:** first-token time is lognormal plus a heavy tail, fitted from the real probe. Output speed is lognormal. It slows down with in-flight load and has a slow-but-successful mode.
- **Faults:** 5xx errors, dropped connections, malformed chunks, and hangs.
- **Limits:** per-minute and per-day limits per model, with Groq-style 429 bodies, `retry-after` and `x-ratelimit-*` headers.
- **Runtime control:** limits can be changed while it runs (`/admin/limits`, `/admin/daily`).
- **Calibration guard:** it refuses to start without `data/standin_params.json` unless you pass `--allow-uncalibrated`, which is for smoke tests only. This keeps placeholder numbers out of results.

Where it is least like Groq (to confirm or correct with your measurements):

1. **Answer content:** it echoes passage S1 with a citation. Stand-in runs measure timing and limits, never quality.
2. **Provider-side behaviour:** there is no provider queue and no shared-tenant noise. Its latency is a stationary fitted distribution, while Groq's varies with time of day and other customers.
3. **Token accounting is a guess:** it reserves `prompt + max_tokens` at admission and does not count 429'd requests against any limit. Whether Groq does either is not documented; the probe's headers show it.
4. **Limit changes:** they happen only when I tell it to, and in one step.
5. **Tokenizer:** it counts tokens with tiktoken o200k, so token counts differ slightly from Groq's for qwen.

## Layout

`config.toml` holds every tunable. The modules are:

| File | What it does |
|---|---|
| `config.py` | Loader and `--set` overrides |
| `fetch_papers.py` | Downloads the papers at exact versions and records sha256 |
| `index.py` | Extraction, sections, token chunking, BM25 and FAISS indexes |
| `retrieve.py` | BM25, FAISS dense search, hybrid, cross-encoder re-rank |
| `llm.py` | Raw httpx streaming client |
| `limiter.py` | Buckets, queue, daily budget, retry, gateway |
| `pipeline.py` | The five steps and the replies |
| `standin_server.py` | The stand-in service |
| `loadgen.py` | Open-loop arrivals |
| `run.py` | CLI entry point |
| `probe_groq.py` | Real-service measurements |
| `calibrate.py` | Fits the stand-in to the probe data |
| `grade.py` | Semi-automatic grading |
| `analyze.py` | Every table |
| `check_submission.py` | Final validation |

Prompts live in `prompts/`. Draft questions are in `questions.json`. Raw outputs go to `runs/`.

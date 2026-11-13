# Submission checklist

Status as of 2026-11-11. Tick an item only after it has been done with real data.

## Built (code runs; verified on the stand-in in smoke tests)
- [x] Pipeline with 5 steps, 1 tool call (local retrieval with its own timeout and fault injection), branches and loops (widen-and-retry, regenerate-once, refuse, degrade, fallback) — `pipeline.py`
- [x] Library fetched at exact versions with sha256 and arXiv stamp check — `fetch_papers.py`, `data/papers/manifest.json`
- [x] Citations: paper + section + page, only for passages the answer cites; refusals show none
- [x] Raw httpx streaming client: headers, Retry-After, error bodies, TTFT (first-any and first-visible), usage — `llm.py`
- [x] Stand-in: slow, fail, 429 + headers, slower under load, streams, runtime limits, calibration guard — `standin_server.py`
- [x] Load shapes: steady, burst, sustained_overload, limit_halved, daily_exhausted, plus real_steady — `config.toml [scenarios]`
- [x] Hand-written limiter: token buckets, in-flight semaphore, bounded queue, shedding, daily budget on disk, retry with full jitter, Retry-After, retry budget, deadline, naive preset
- [x] Instant daily-budget reply with cited excerpts and zero tokens
- [x] results.csv with exact columns and a single locked writer; trace.jsonl with events and queue samples
- [x] analyze.py: Tables 1, 2a, 2b, 3, surprises, `--slow`, `--verify`
- [x] Unit tests (38): chunker, token bucket, retry policy, CSV schema, percentile math, heuristic check
- [x] check_submission.py

## To do with your key and your judgement
- [ ] Put your key in `.env`; run `python probe_groq.py models` and fix model ids in config if needed
- [ ] Probe: smoke, latency, ramp, limit (README steps 6–9); review the Table 1 draft from `analyze.py`
- [ ] `python calibrate.py fit` and `compare`; write down where the stand-in differs
- [ ] Review, edit and own `questions.json` (at least 15; drafts were checked against the extracted text)
- [ ] Make the PENDING decisions in DECISIONS.md (one-line config edits)
- [ ] Run the 5 stand-in scenarios plus the naive-retry comparison, with enough N for p95/p99 (the analyzer warns when N < 100)
- [ ] `real_steady` on the real service (small, budgeted)
- [ ] Eval at least 3 settings on the real service, then grade each run by hand (`grade.py`)
- [ ] Degraded eval (`--set pressure.force="close"`) to measure what degrading costs
- [ ] Verify three ways the library misleads a naive retriever, with failing example questions
- [ ] `python analyze.py` then `python analyze.py --verify`
- [ ] Fill in WRITEUP.md (max 2 pages) in your own words, including Vaani feedback and the assistant section with your real chat history
- [ ] Re-check prices on https://groq.com/pricing (currently from a third-party mirror)
- [ ] `python check_submission.py` passes; delete `.env` from the folder you send

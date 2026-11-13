# DECISIONS

Running log: date, decision, alternatives, and the measurement behind it. Entries marked **PENDING** use the current default in `config.toml`. Each needs your call; every one is a one-line edit.

## Measured so far (2026-11-11, this machine, no Groq key used yet)

| What | Number | How to reproduce |
|---|---|---|
| Papers fetched at exact versions | 1706.03762v7, 2410.00037v1, 2507.07955v2; the arXiv stamp on page 1 is checked | `python fetch_papers.py` → `data/papers/manifest.json` |
| Chunks (exclude references) | 260 at 400 tokens / 50 overlap; 157 at 800 / 100 (tiktoken o200k_base) | `python index.py --build` → `data/index/*/meta.json` |
| all-MiniLM-L6-v2 truncation | max_seq_length = 256 word pieces. 79.2% of 400-token chunks are truncated and 30.4% of their word pieces are invisible to the dense retriever; 56.0% are invisible at 800 tokens | same `meta.json` |
| Search latency, p50 / p95 (N=20 queries) | BM25 12.2 / 24.1 ms · hybrid 11.8 / 13.5 ms · hybrid + cross-encoder re-rank (16 → 4) **1037.1 / 1129.2 ms** · 800-token hybrid 12.3 / 16.4 ms | `python retrieve.py --bench` |
| Windows clock resolution | `time.monotonic` 15.625 ms; `time.perf_counter` 0.1 µs. All durations now use perf_counter. | `python -c "import time; print(time.get_clock_info('monotonic'))"` |

Extraction findings (from `python index.py --inspect` and grepping the chunks):

- **Run-together headings:** numbers and titles sit on separate PDF lines ("3.2.1" / "Scaled Dot-Product Attention"). Fixed by merging lines at the same y and requiring bold.
- **Split decimals:** the Attention paper's math font breaks decimals ("0 . 1", "2 . 3 · 10 19"). Fixed for decimals in `_clean`. Superscripts are still lost: "10 19" means 10^19.
- **Underscores:** "warmup _ steps" was split; fixed.
- **Table in the wrong section:** Attention Table 2 (BLEU numbers) lands in the chunk labelled Sec 5.4 "Regularization", because the table sits next to that text on the page.
- **Running header:** Moshi's title line repeats on every page. It's removed by a filter for lines that repeat in the margin.
- **Appendix headings:** Moshi's appendix headings read "Appendix D. …". Without a rule for them, appendices A–E would be labelled References and dropped.
- **Literal special token:** the Dynamic Chunking paper contains the string `<|endoftext|>`, which crashed tiktoken until it was encoded as plain text.

Bugs found by running it (fixed, with before/after on the uncalibrated stand-in; these are smoke numbers, not results):

- **Overload collapse:** in the first 60 s overload smoke test, 4 of 76 requests succeeded. Cause: on timeout the retrieval slot was released while the CPU thread kept running, so abandoned re-rank jobs piled up on the CPU. After holding the slot until the thread ends and counting retrieval backlog as pressure, the same run gave 59 of 76.
- **Retry count lost:** `CallFailed` dropped its retry count, so naive-policy runs showed 0.00 retries per request despite 84 provider 429s. Fixed: the same run now shows 4.67.
- **Inconsistent fallback:** the fallback model was tried after a provider 429 but not after our own limiter refused. Fixed so both paths behave the same.
- **Tokenizer load inside a timed request:** tiktoken's tokenizer loaded inside the first request (~300 ms counted as request time). Now warmed at startup.

## PENDING decisions (options · trade-off · recommendation · goal given up)

### D1. What "fast" means, and the patience deadline

- **Options:**
  - (a) Time to first visible token (TTFT).
  - (b) Total time.
  - (c) Both, with separate deadlines.
- **Current:** (c). Users give up at `patience.first_token_ms = 6000` with no first token, or at `total_ms = 25000`.
- **Recommendation:** for a voice product, TTFT is what the person feels. Set the first-token patience from your probe: roughly 3–4 × real TTFT p95 plus retrieval p95.
- **Gives up:** with check-before-stream (D3), the first-token time includes the whole draft. Long answers make "fast" harder.

### D2. Queue discipline, max length, who is shed first

- **Options:**
  - `fifo` (oldest first: fair, but under overload you serve people who are about to leave).
  - `lifo` (newest first: better goodput under overload, starves the oldest).
  - `cheapest` (shortest estimated tokens first).
- **Current:** fifo, `queue_max = 20`, `reject_new` when full, and `shed_hopeless = true`. That drops a queued request when the learned time to first token says the user will leave before it could start.
- **Recommendation:** fifo plus hopeless-shedding. Compare against `lifo` on `sustained_overload` before you decide.
- **Gives up:** nobody turned away. Shed requests get an instant "overloaded" reply (status `rate_limited`).

### D3. Stream before check, or check before stream

- **Options:**
  - `hold`: the check runs before the user sees anything (safe, slower first token).
  - `stream`: tokens go out immediately, and a failed check appends a visible retraction plus "The papers don't say."
- **Current:** `hold`.
- **Recommendation:** hold. The brief says never send a wrong or embarrassing answer to stay fast, and a retraction after streaming is exactly that.
- **Gives up:** speed. Measure the first-token difference with `--set pipeline.stream_mode="stream"` on the same eval.

### D4. Which model for which step

Facts, read 2026-11-11:

- **Free self-serve chat models:** the docs list `openai/gpt-oss-20b`, `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`. A third-party pricing tracker reports the Llama models became Enterprise-only on 2026-08-26.
- **Limits:** each of those three is listed at 30 RPM, 1K RPD, 8K TPM and 200K TPD. The page says these are the Developer-plan base limits; the Free tab did not render. Confirm with `probe_groq.py smoke` headers.
- **Reasoning:** gpt-oss always reasons (lowest effort is `low`). qwen3.8-27b supports `reasoning_effort: "none"`.

Options and recommendation:

- **Current:**
  - Draft: qwen3.8-27b with `reasoning_effort = "none"`. It's non-reasoning, so no hidden tokens are burned and the first token isn't delayed by reasoning.
  - Fallback draft: gpt-oss-20b (low).
  - Understand and check: local rules or heuristics (0 tokens).
- **Alternatives:**
  - gpt-oss-20b for everything: about 10× cheaper on paid prices, but reasoning tokens count against the 8K TPM, and first-visible-token time is later. `probe_groq.py smoke` reports both first-any and first-visible.
  - A model-based check step: doubles the number of requests per answer.
- **Recommendation:** keep understand and check local. With 8K tokens per minute and about 2K tokens per answer, every extra model call per request roughly halves throughput.
- **Gives up:** cost (qwen's paid price is higher) and some check quality (the heuristic can't catch a wrong claim that cites a valid passage and contains no numbers).
- **Note:** qwen3.8-27b is a preview model ("may be discontinued at short notice").

### D5. Retry limits, jitter, retry budget

- **Current:**
  - Attempt limit: `max_attempts = 3`, with full jitter on a 250 ms base doubling to a 4 s cap.
  - Retry-After: always honoured, and a 429 pauses all senders to that model.
  - Budget: retries may be at most 20% of first attempts (+5).
  - Never retried: daily limits, 4xx errors, or anything past the user's deadline.
- **Naive preset** (`retry.mode = "naive"`, one switch):
  - 6 attempts, a fixed 100 ms backoff, Retry-After ignored, no cooldown.
  - No client-side limiter.
  - A 1.2 s first-token timeout, so slow-but-successful calls get retried.
- **Smoke evidence** (uncalibrated stand-in, free-tier limits halved mid-run, 15 requests):
  - Naive: 94 provider calls (84 of them 429s) for 10 answers.
  - Final: 9 calls for 8 answers.
  - Re-run on the calibrated stand-in for the real numbers.
- **Gives up:** with the final policy, a few requests are dropped fast that a hammering client would eventually squeeze through.

### D6. What degrades first when the limit is close

The order is fixed in `[pressure]`:

1. **Close** (bucket under 25%, or backlog of 5 or more): drop the re-rank and use k=3. This saves about 1 s of CPU per request and about 400 prompt tokens.
2. **Critical** (under 10%, or 12 or more): k=2, `max_tokens = 200`, and the fallback model. Any model-based check is skipped, the heuristic check still runs, and the reply is marked `heuristic_only`.

- **Recommendation:** measure the quality cost with step 16 of the README before trusting this order.
- **Gives up:** quality, for the requests served while under pressure.

### D7. Daily budget policy

- **Current:**
  - Stop accepting new work below 5% of the day (`daily_reserve_frac`).
  - Then use the fallback model if it has budget.
  - Otherwise send the instant daily reply: no tokens, plainly says the limit is reached, gives the reset time if the provider told us or says it's unknown, and shows the 2 best passages as cited excerpts without a generated answer.
- **No "ask later" queue:** there is no "leave your question for later" feature, so the reply doesn't mention one.
- **Options:**
  - Reserve the last X% for high-value requests (needs a priority signal we don't have).
  - Stop at 0% (risks failing halfway through multi-call requests).
- **Gives up:** nobody turned away.

### D8. Retrieval setting

- **Current:** `c400_p16_k4_rerank`, your stated preference.
- **Measured so far:**
  - Re-ranking costs about 1.0 s p50 on this CPU, all of it before the first token.
  - Dense retrieval sees only the first 256 word pieces of each chunk. The cross-encoder runs at max_length 512.
- **Decide from Table 3:** if re-rank's correct-and-cited % isn't clearly higher than `c400_k4_hybrid`, the extra second of TTFT is hard to justify for voice.

### D9. Stand-in limit scale

- **Current:** `limit_scale = 10`. The stand-in enforces 10× the measured free-tier limits, a paid-plan-like regime, so load runs reach p95/p99 sample sizes in minutes.
- **Alternative:** scale 1 (true free tier). Runs would take hours to reach N=100.
- **Note:** scenario rates in config are absolute. Set them relative to the capacity you measure.

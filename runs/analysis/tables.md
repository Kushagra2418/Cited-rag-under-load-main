## Table 1: Limits found in the real service
| Limit | Value found | How found | Confidence |
|---|---|---|---|
| Requests per minute | 30 | 429 body during burst probe | high |
| Tokens per minute | 8000 | x-ratelimit-limit-tokens header on every response | high |
| Requests per day | 1000 | x-ratelimit-limit-requests header (Groq: this header is RPD) | high |
| Tokens per day | 200000 (docs) | docs only; not in headers, not reached on purpose | low |
| Requests in flight at once | no in-flight limit seen; 1 in flight: TTFT p50 221 ms, 0/6 failed; 2 in flight: TTFT p50 206 ms, 2/6 failed; 4 in flight: TTFT p50 374 ms, 0/6 failed; 8 in flight: TTFT p50 794 ms, 0/6 failed | concurrency ramp probe | medium |
| What it returns when a limit is hit | HTTP 429, retry-after=2.0s, body: {"error":{"message":"Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_REDACTED` service tier `on_demand` on requests per minute (RPM): Limit 30, Used 30, Requested 1. Please try again in 2s. Need more tokens? Upgrade to  | limit probe | high |
| Time until it recovers | 2.09 s after first 429 | tiny requests after Retry-After | medium |

## Table 2a: Latency per load scenario
| Scenario | Real or stand-in | Requests sent | Duration (s) | Offered rate (per min) | First token p50 / p95 / p99 (ms) | Total time p50 / p95 / p99 (ms) |
|---|---|---|---|---|---|---|
| real_baseline | real | 94 | 24921.1 | 0.2 | 275 / 825 / 1338 (N=80) (p99≈max) | 328 / 922 / 1453 (N=80) (p99≈max) |
| steady | stand-in | 121 | 358.5 | 20.4 | 2524 / 5344 / 5680 (N=104) | 2524 / 5344 / 5680 (N=104) |
| burst | stand-in | 108 | 238.3 | 27.5 | 2748 / 5326 / 5507 (N=73) (p99≈max) | 2748 / 5326 / 5507 (N=73) (p99≈max) |
| sustained_overload | stand-in | 327 | 304.3 | 65.8 | 4542 / 5800 / 5975 (N=129) | 4542 / 5800 / 5975 (N=129) |
| limit_halved | stand-in | 121 | 358.5 | 20.4 | 2413 / 5320 / 5771 (N=105) | 2414 / 5320 / 5771 (N=105) |
| daily_exhausted | stand-in | 86 | 227.2 | 22.7 | 3900 / 4522 / 4556 (N=4) (p99≈max) | 3900 / 4522 / 4556 (N=4) (p99≈max) |
| steady_hybrid | stand-in | 121 | 356.2 | 20.4 | not measured | not measured |
| limit_halved_naive | stand-in | 121 | 357.4 | 20.4 | 1625 / 3530 / 5188 (N=121) | 1625 / 3530 / 5188 (N=121) |

## Table 2b: Outcomes per load scenario
| Scenario | Succeeded % | Rate-limited % | Timed out or given up % | Retries per request | Peak queue length | Tokens per answer | Cost per 1,000 answers |
|---|---|---|---|---|---|---|---|
| real_baseline | 85.1 | 11.7 | 3.2 | 0.00 | not measured | 461 (430 in / 32 out) | $0 free tier; paid-equiv $0.49 |
| steady | 86.0 | 0.0 | 14.0 | 0.03 | 0 | 1634 (1569 in / 65 out) | $0 free tier; paid-equiv $1.51 |
| burst | 67.6 | 11.1 | 21.3 | 0.03 | 17 | 1620 (1552 in / 68 out) | $0 free tier; paid-equiv $1.51 |
| sustained_overload | 39.4 | 11.6 | 48.9 | 0.01 | 8 | 1510 (1444 in / 66 out) | $0 free tier; paid-equiv $1.42 |
| limit_halved | 86.8 | 0.0 | 13.2 | 0.03 | 0 | 1649 (1584 in / 65 out) | $0 free tier; paid-equiv $1.53 |
| daily_exhausted | 4.7 | 93.0 | 2.3 | 0.00 | 0 | 1873 (1799 in / 74 out) | $0 free tier; paid-equiv $1.73 |
| steady_hybrid | 0.0 | 0.0 | 0.0 | 0.00 | 0 | not measured | not measured | <!-- error 100.0% -->
| limit_halved_naive | 100.0 | 0.0 | 0.0 | 0.12 | 0 | 1749 (1681 in / 68 out) | $0 free tier; paid-equiv $1.62 |

Prices: qwen/qwen3.8-27b $0.8/M in, $4.0/M out, read 2026-11-11 from https://www.usagepricing.com/blueprint/activity/groq-2026-08-26-llama-enterprise-only. Percentiles over status=ok rows. Succeeded/rate-limited/timed-out do not sum to 100% when status=error rows exist (shown as an HTML comment).

## Table 3: Retrieval settings
| Setting (piece size, pieces fetched, re-rank) | Questions asked | Correct and cited % | Wrong % | Correctly refused % | Tokens per answer | First token p50 / p95 (ms) | Total time p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| c400_k4_bm25 | 20 | 50.0 | 15.0 | 25.0 | 2186 | 569 / 1571 (N=20) | 569 / 1571 (N=20) |
| c400_k4_hybrid | 20 | 50.0 | 25.0 | 25.0 | 2019 | 485 / 828 (N=20) | 485 / 828 (N=20) |
| c400_p16_k4_rerank | 20 | 60.0 | 10.0 | 25.0 | 1735 | 1402 / 2874 (N=20) | 1402 / 2874 (N=20) |
| c400_p16_k4_rerank@close | 20 | 45.0 | 30.0 | 25.0 | 1662 | 452 / 2703 (N=20) | 452 / 2703 (N=20) |

<!-- surprises -->

## Numbers we could not have guessed (candidates, flagged automatically)
- limit_halved_naive/stand-in: first-token p99 is 3.2x the median (5188 vs 1625 ms, N=121)
- limit_halved_naive/stand-in: requests that retried took median 3034 ms vs 1539 ms without (N=15/106)
- real_baseline/real: first-token p99 is 4.9x the median (1338 vs 275 ms, N=80)
- tokens per answer ranges 1662-2186 across settings (c400_p16_k4_rerank@close vs c400_k4_bm25): 1.32x
- median share of time-to-first-token spent in the retrieval tool: 75.7% (N=616)

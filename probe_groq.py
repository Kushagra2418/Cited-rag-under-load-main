"""Measure the real Groq service, within budget. Every command prints its cost and asks first.

  python probe_groq.py models                 # list models your key can use (no chat tokens)
  python probe_groq.py smoke                  # 1 request: headers, usage location, reasoning tokens?
  python probe_groq.py latency --n 8          # sequential requests at 3 prompt sizes
  python probe_groq.py ramp --per-level 6     # 1, 2, 4, 8 in flight
  python probe_groq.py limit                  # reach the per-minute request limit once, time recovery
  python probe_groq.py limit --kind tokens    # reach the per-minute token limit once

Raw output -> runs/real_probe/<cmd>-<time>.jsonl ; rows -> results.csv (scenario=real_baseline).
"""
import argparse
import asyncio
import json
import time
from datetime import datetime, timezone

import config
from limiter import DailyBudget
from llm import LLMClient, estimate_tokens
from logger import Writer, iso_ms

OUT = config.ROOT / "runs" / "real_probe"


def filler(n_tokens):
    """Prompt padding taken from the papers' own text, so the content is realistic."""
    chunks = json.loads((config.ROOT / "data" / "index" / "c400_o50" / "chunks.json").read_text(encoding="utf-8"))
    text, i = "", 0
    while estimate_tokens(text) < n_tokens:
        text += chunks[i % len(chunks)]["text"] + "\n"
        i += 1
    return text


def messages(n_tokens):
    pad = filler(n_tokens) if n_tokens > 60 else ""
    return [{"role": "user", "content": (f"Context:\n{pad}\n\n" if pad else "") +
             "In two sentences, what is the Transformer model?"}]


class Probe:
    def __init__(self, cfg, cmd):
        self.cfg = cfg
        self.model = cfg["models"]["draft"]
        self.client = LLMClient(cfg, "real")
        self.daily = DailyBudget(cfg, "real", cfg["limits"]["real"], persist=True)
        self.writer = Writer(cfg)
        OUT.mkdir(parents=True, exist_ok=True)
        self.stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.raw = open(OUT / f"{cmd}-{self.stamp}.jsonl", "w", encoding="utf-8")
        self.n = 0
        self.cmd = cmd

    async def one(self, msgs, max_tokens, tag, **extra):
        wall = datetime.now(timezone.utc)
        res = await self.client.chat(self.model, msgs, max_tokens, 0.0)
        self.n += 1
        if res.http_status is not None and res.status != "rate_limited":
            self.daily.record(self.model, 1, res.tokens_in + res.tokens_out)
        rec = {"tag": tag, "cmd": self.cmd, "start_utc": iso_ms(wall), "model": self.model, "status": res.status,
               "kind": res.kind, "http": res.http_status, "ttft_any_ms": res.ms(res.t_first_any),
               "ttft_ms": res.ms(res.t_first_visible), "total_ms": res.ms(res.t_end),
               "tokens_in": res.tokens_in, "tokens_out": res.tokens_out, "usage_estimated": res.usage_estimated,
               "reasoning_chars": res.reasoning_chars, "headers": res.headers, "retry_after_s": res.retry_after_s,
               "limit_scope": res.limit_scope, "error_body": res.error_body, "text": res.text[:200], **extra}
        self.raw.write(json.dumps(rec) + "\n")
        self.raw.flush()
        status = res.status
        self.writer.row(request_id=f"real_baseline-{self.cmd}-{self.stamp}-{self.n:04d}", scenario="real_baseline",
                        source="real", start_time=iso_ms(wall),
                        first_token_ms=rec["ttft_ms"] if status == "ok" else None,
                        total_ms=rec["total_ms"], status=status, retries=0, tokens_in=res.tokens_in,
                        tokens_out=res.tokens_out, retrieval_setting="none", answer_grade="")
        print(f"  {tag:<14} {status:<12} http={res.http_status} ttft={rec['ttft_ms']} total={rec['total_ms']} "
              f"tok={res.tokens_in}+{res.tokens_out}{' (est)' if res.usage_estimated else ''} "
              f"rem_req={res.headers.get('x-ratelimit-remaining-requests')} rem_tok={res.headers.get('x-ratelimit-remaining-tokens')}"
              + (f" retry_after={res.retry_after_s}" if res.retry_after_s is not None else ""))
        return res

    async def close(self):
        self.raw.close()
        await self.client.close()


def confirm(cfg, requests, tokens, what):
    lim = cfg["limits"]["real"]
    print(f"\nPROBE {what}: about {requests} requests ({100 * requests / lim['rpd']:.1f}% of daily) and "
          f"{tokens:,} tokens ({100 * tokens / lim['tpd']:.1f}% of daily).")
    if input("Type 'yes' to run: ").strip().lower() != "yes":
        raise SystemExit("cancelled")


async def cmd_models(cfg):
    c = LLMClient(cfg, "real")
    code, body = await c.list_models()
    await c.close()
    if code != 200:
        print(code, body)
        return
    ids = sorted(m["id"] for m in body["data"])
    print("\n".join(ids))
    (OUT / "models.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "models.json").write_text(json.dumps(body, indent=1), encoding="utf-8")
    for key in ("draft", "draft_fallback", "small"):
        m = cfg["models"][key]
        print(f"config models.{key} = {m}: {'available' if m in ids else 'NOT AVAILABLE for this key - edit config.toml'}")


async def cmd_smoke(cfg):
    confirm(cfg, 1, 200, "smoke")
    p = Probe(cfg, "smoke")
    res = await p.one(messages(20), 60, "smoke")
    print(json.dumps({"headers": res.headers, "usage_estimated": res.usage_estimated,
                      "reasoning_chars": res.reasoning_chars, "first_any_ms": res.ms(res.t_first_any),
                      "first_visible_ms": res.ms(res.t_first_visible), "error": res.error_body}, indent=1))
    if res.usage_estimated:
        print("NOTE: no usage in the stream. Try --set real.send_stream_options=true/false and check Groq docs.")
    if res.reasoning_chars:
        print("NOTE: this model streamed reasoning before the answer; first_any != first_visible.")
    await p.close()


async def cmd_latency(cfg, n, sizes, max_tokens):
    est = sum(n * (s + max_tokens + 40) for s in sizes)
    confirm(cfg, n * len(sizes), est, f"latency n={n} sizes={sizes}")
    p = Probe(cfg, "latency")
    # Pace to stay under the token-per-minute limit: the probe measures latency, not limits.
    tpm = cfg["limits"]["real"]["tpm"] * 0.8
    for size in sizes:
        msgs = messages(size)
        for i in range(n):
            t = time.monotonic()
            await p.one(msgs, max_tokens, f"size{size}", prompt_size=size)
            gap = (size + max_tokens) / tpm * 60 - (time.monotonic() - t)
            if gap > 0:
                await asyncio.sleep(gap)
    await p.close()


async def cmd_ramp(cfg, per_level, levels):
    confirm(cfg, per_level * len(levels), per_level * len(levels) * 200, f"ramp levels={levels}")
    p = Probe(cfg, "ramp")
    for lvl in levels:
        print(f"-- {lvl} in flight")
        sem = asyncio.Semaphore(lvl)

        async def go(i):
            async with sem:
                await p.one(messages(20), 80, f"conc{lvl}", concurrency=lvl)
        await asyncio.gather(*(go(i) for i in range(per_level)))
        await asyncio.sleep(65)                      # let the minute window clear between levels
    await p.close()


async def cmd_limit(cfg, kind, max_requests):
    big = 2500 if kind == "tokens" else 10
    n = max_requests if kind == "requests" else max(4, cfg["limits"]["real"]["tpm"] // big + 2)
    confirm(cfg, n + 6, n * (big + 20), f"limit kind={kind}")
    p = Probe(cfg, "limit")
    msgs = messages(big)
    first_429 = None
    t0 = time.monotonic()
    sem = asyncio.Semaphore(10)

    async def go(i):
        nonlocal first_429
        async with sem:
            if first_429 is not None:
                return
            res = await p.one(msgs, 1 if kind == "requests" else 10, f"burst{i}",
                              t_since_start_s=round(time.monotonic() - t0, 2))
            if res.status == "rate_limited" and first_429 is None:
                first_429 = (time.monotonic(), res)
    await asyncio.gather(*(go(i) for i in range(n)))
    if first_429 is None:
        print(f"no 429 after {n} requests in {time.monotonic() - t0:.1f}s")
        await p.close()
        return
    t429, res = first_429
    print(f"\n429 after {time.monotonic() - t0:.1f}s: retry-after={res.retry_after_s} scope={res.limit_scope}\n"
          f"body: {res.error_body}\nheaders: {json.dumps(res.headers)}")
    # Recovery: honour Retry-After, then probe with one tiny request until it succeeds.
    for attempt in range(6):
        await asyncio.sleep(max(1.0, res.retry_after_s or 2.0))
        res = await p.one(messages(10), 1, f"recover{attempt}", since_429_s=round(time.monotonic() - t429, 2))
        if res.status == "ok":
            print(f"recovered {time.monotonic() - t429:.1f}s after the first 429")
            break
    await p.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["models", "smoke", "latency", "ramp", "limit"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--sizes", default="100,800,2000")
    ap.add_argument("--max-tokens", type=int, default=150)
    ap.add_argument("--per-level", type=int, default=6)
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--kind", choices=["requests", "tokens"], default="requests")
    ap.add_argument("--max-requests", type=int, default=45)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.set)
    if a.cmd == "models":
        coro = cmd_models(cfg)
    elif a.cmd == "smoke":
        coro = cmd_smoke(cfg)
    elif a.cmd == "latency":
        coro = cmd_latency(cfg, a.n, [int(x) for x in a.sizes.split(",")], a.max_tokens)
    elif a.cmd == "ramp":
        coro = cmd_ramp(cfg, a.per_level, [int(x) for x in a.levels.split(",")])
    else:
        coro = cmd_limit(cfg, a.kind, a.max_requests)
    asyncio.run(coro)


if __name__ == "__main__":
    main()

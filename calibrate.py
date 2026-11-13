"""Fit the stand-in's latency model to real probe data, and compare the two.

  python calibrate.py fit        # runs/real_probe/latency-*.jsonl -> data/standin_params.json
  python calibrate.py compare    # same prompts against the stand-in (faults off), print real vs stand-in

Model: TTFT ~ lognormal fitted on the body (<= p90 of real samples) plus a tail: with probability
p_tail a call is tail_factor times slower. Output speed (tokens/s after the first token) ~ lognormal.
"""
import argparse
import asyncio
import glob
import json
import math
import statistics

import numpy as np

import config
from llm import LLMClient

PARAMS = None


def load_real():
    rows = []
    for f in sorted(glob.glob(str(config.ROOT / "runs" / "real_probe" / "latency-*.jsonl"))):
        rows += [json.loads(l) for l in open(f, encoding="utf-8")]
    return [r for r in rows if r["status"] == "ok" and r["ttft_ms"] is not None]


def pct(xs):
    a = np.asarray(xs, dtype=float)
    return {p: round(float(np.percentile(a, p, method="linear")), 1) for p in (50, 95, 99)} if len(a) else {}


def fit(rows):
    ttft = np.array([r["ttft_ms"] for r in rows], dtype=float)
    body = ttft[ttft <= np.percentile(ttft, 90)]
    mu, sigma = float(np.mean(np.log(body))), float(np.std(np.log(body)) or 0.05)
    cutoff = math.exp(mu + 2.326 * sigma)                     # body's own p99
    tail = ttft[ttft > cutoff]
    tps = [(r["tokens_out"] - 1) / ((r["total_ms"] - r["ttft_ms"]) / 1000)
           for r in rows if r["tokens_out"] > 5 and r["total_ms"] > r["ttft_ms"]]
    outs = [r["tokens_out"] for r in rows if r["tokens_out"] > 0]
    return {"ttft_median_ms": round(math.exp(mu), 1), "ttft_sigma": round(sigma, 3),
            "p_tail": round(len(tail) / len(ttft), 3),
            "tail_factor": round(float(np.median(tail)) / math.exp(mu), 2) if len(tail) else 1.0,
            "tps_median": round(statistics.median(tps), 1) if tps else 300.0,
            "tps_sigma": round(float(np.std(np.log(tps))), 3) if len(tps) > 1 else 0.3,
            "out_tokens_median": round(statistics.median(outs), 1) if outs else 120,
            "out_tokens_sigma": round(float(np.std(np.log(outs))), 3) if len(outs) > 1 else 0.3,
            "n_samples": int(len(ttft)), "source_files": "runs/real_probe/latency-*.jsonl",
            "note": "TTFT measured from this machine, so network RTT to Groq is inside the fitted TTFT."}


async def standin_samples(cfg, rows):
    """Replay the real probe's prompt sizes against the stand-in, sequentially, like the probe."""
    from probe_groq import messages
    client = LLMClient(cfg, "standin")
    out = []
    for r in rows:
        res = await client.chat(cfg["models"]["draft"], messages(r.get("prompt_size", 100)), 150, 0.0)
        if res.status == "ok":
            out.append({"ttft_ms": res.ms(res.t_first_visible), "total_ms": res.ms(res.t_end), "size": r.get("prompt_size")})
    await client.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "compare"])
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.set)
    rows = load_real()
    if not rows:
        raise SystemExit("no real latency samples: run `python probe_groq.py latency` first")
    if a.cmd == "fit":
        params = fit(rows)
        path = config.path(cfg["standin"]["params_file"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(params, indent=1), encoding="utf-8")
        print(json.dumps(params, indent=1))
        print(f"-> {path}")
        return
    from run import ensure_standin
    proc = ensure_standin(cfg, ["--no-faults"])
    try:
        sim = asyncio.run(standin_samples(cfg, rows))
    finally:
        if proc is not None:
            proc.terminate()
    print(f"\nReal vs stand-in (sequential, faults off). Percentiles: numpy linear. N real={len(rows)}, N stand-in={len(sim)}")
    print("| Metric | Real p50 / p95 / p99 (ms) | Stand-in p50 / p95 / p99 (ms) |\n|---|---|---|")
    for key, name in (("ttft_ms", "Time to first token"), ("total_ms", "Total time")):
        r, s = pct([x[key] for x in rows]), pct([x[key] for x in sim])
        print(f"| {name} | {r[50]} / {r[95]} / {r[99]} | {s[50]} / {s[95]} / {s[99]} |")
    if len(rows) < 100:
        print(f"\nWARNING: N={len(rows)} < 100, so p99 is essentially the maximum sample.")


if __name__ == "__main__":
    main()

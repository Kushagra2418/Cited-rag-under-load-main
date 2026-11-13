"""Compute every table from the raw files. Nothing here is typed in by hand.

  python analyze.py                 # Tables 1, 2a, 2b, 3 + surprising numbers -> runs/analysis/tables.md
  python analyze.py --slow 1        # waiting / working / retrying split of the slowest request
  python analyze.py --slow 3 --scenario sustained_overload
  python analyze.py --verify        # re-read results.csv fresh, recompute, compare with tables.md and run_log

Percentiles: numpy.percentile(method="linear") over the rows stated (N is printed in every cell).
first_token_ms and total time percentiles use status=ok rows only; failures are counted in Table 2b.
"""
import argparse
import glob
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

import config
from logger import COLUMNS

NOT = "not measured"
LOAD_EXCLUDE = {"eval", "ask"}


def load(path):
    df = pd.read_csv(path, dtype={"answer_grade": str, "retrieval_setting": str})
    df["answer_grade"] = df["answer_grade"].fillna("")
    df["start"] = pd.to_datetime(df["start_time"], utc=True, format="%Y-%m-%dT%H:%M:%S.%fZ")
    df["run_id"] = df["request_id"].str.rsplit("-", n=1).str[0]
    return df


def pcts(series, ps):
    a = series.dropna().to_numpy(dtype=float)
    if len(a) == 0:
        return NOT
    vals = " / ".join(f"{np.percentile(a, p, method='linear'):.0f}" for p in ps)
    warn = " (p99≈max)" if 99 in ps and len(a) < 100 else ""
    return f"{vals} (N={len(a)}){warn}"


def pct_of(n, d):
    return f"{100 * n / d:.1f}" if d else NOT


def prices(cfg):
    m = cfg["models"]["draft"]
    p = cfg["pricing"]["models"].get(m)
    return (m, p["input"], p["output"]) if p else (m, None, None)


def queue_peaks(trace_path):
    peaks = defaultdict(int)
    try:
        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                if '"queue_sample"' in line:
                    r = json.loads(line)
                    peaks[r["run_id"]] = max(peaks[r["run_id"]], r["queued"])
    except FileNotFoundError:
        pass
    return peaks


# ------------------------------------------------------------------ tables

def table2(df, cfg, trace_path):
    load_df = df[~df["scenario"].isin(LOAD_EXCLUDE)]
    peaks = queue_peaks(trace_path)
    model, pin, pout = prices(cfg)
    a = ["| Scenario | Real or stand-in | Requests sent | Duration (s) | Offered rate (per min) | "
         "First token p50 / p95 / p99 (ms) | Total time p50 / p95 / p99 (ms) |", "|---|---|---|---|---|---|---|"]
    b = ["| Scenario | Succeeded % | Rate-limited % | Timed out or given up % | Retries per request | "
         "Peak queue length | Tokens per answer | Cost per 1,000 answers |", "|---|---|---|---|---|---|---|---|"]
    for (scen, src), g in load_df.groupby(["scenario", "source"], sort=False):
        n = len(g)
        end = (g["start"] + pd.to_timedelta(g["total_ms"], unit="ms")).max()
        duration = (end - g["start"].min()).total_seconds()
        span = (g["start"].max() - g["start"].min()).total_seconds()
        rate = f"{n / span * 60:.1f}" if span > 0 else NOT
        ok = g[g["status"] == "ok"]
        a.append(f"| {scen} | {src} | {n} | {duration:.1f} | {rate} | {pcts(ok['first_token_ms'], (50, 95, 99))} | "
                 f"{pcts(ok['total_ms'], (50, 95, 99))} |")
        counts = g["status"].value_counts()
        tpa = NOT
        cost = NOT
        if len(ok):
            tin, tout = ok["tokens_in"].mean(), ok["tokens_out"].mean()
            tpa = f"{tin + tout:.0f} ({tin:.0f} in / {tout:.0f} out)"
            if pin is not None:
                # Everything spent (including failed attempts and refusals) divided by answers delivered.
                spend = (g["tokens_in"].sum() * pin + g["tokens_out"].sum() * pout) / 1e6
                cost = f"$0 free tier; paid-equiv ${1000 * spend / len(ok):.2f}"
        run_ids = g["run_id"].unique()
        peak = max((peaks[r] for r in run_ids if r in peaks), default=None)
        peak_s = str(peak) if peak is not None else NOT
        err = counts.get("error", 0)
        b.append(f"| {scen} | {pct_of(counts.get('ok', 0), n)} | {pct_of(counts.get('rate_limited', 0), n)} | "
                 f"{pct_of(counts.get('timeout', 0), n)} | {g['retries'].mean():.2f} | {peak_s} | {tpa} | {cost} |"
                 + (f" <!-- error {pct_of(err, n)}% -->" if err else ""))
    note = (f"Prices: {model} ${pin}/M in, ${pout}/M out, read {cfg['pricing']['date_read']} from {cfg['pricing']['source']}. "
            "Percentiles over status=ok rows. Succeeded/rate-limited/timed-out do not sum to 100% when status=error rows exist (shown as an HTML comment).")
    return "\n".join(a), "\n".join(b), note


def table3(df):
    ev = df[df["scenario"] == "eval"]
    rows = ["| Setting (piece size, pieces fetched, re-rank) | Questions asked | Correct and cited % | Wrong % | "
            "Correctly refused % | Tokens per answer | First token p50 / p95 (ms) | Total time p50 / p95 (ms) |",
            "|---|---|---|---|---|---|---|---|"]
    for setting, g in ev.groupby("retrieval_setting", sort=False):
        n = len(g)
        ok = g[g["status"] == "ok"]
        gc = g["answer_grade"].value_counts()
        tpa = f"{(ok['tokens_in'] + ok['tokens_out']).mean():.0f}" if len(ok) else NOT
        rows.append(f"| {setting} | {n} | {pct_of(gc.get('correct', 0), n)} | {pct_of(gc.get('wrong', 0), n)} | "
                    f"{pct_of(gc.get('refused_correctly', 0), n)} | {tpa} | {pcts(ok['first_token_ms'], (50, 95))} | "
                    f"{pcts(ok['total_ms'], (50, 95))} |")
    return "\n".join(rows) if len(rows) > 2 else NOT


def table1(cfg):
    files = glob.glob(str(config.ROOT / "runs" / "real_probe" / "*.jsonl"))
    recs = [json.loads(l) for f in files for l in open(f, encoding="utf-8")]
    docs = cfg["limits"]["real"]
    if not recs:
        return NOT
    hdr = [r["headers"] for r in recs if r.get("headers")]
    lim_req = {h.get("x-ratelimit-limit-requests") for h in hdr} - {None}
    lim_tok = {h.get("x-ratelimit-limit-tokens") for h in hdr} - {None}
    r429 = [r for r in recs if r["status"] == "rate_limited"]

    def body_limit(pattern):
        for r in r429:
            m = re.search(pattern + r"[^:]*:\s*Limit\s*(\d[\d,]*\d|\d)", r.get("error_body") or "", re.I)
            if m:
                return m.group(1)
        return None

    rpm = body_limit(r"requests per minute")
    tpm_body = body_limit(r"tokens per minute")
    tpd = body_limit(r"tokens per day")
    ramp = defaultdict(list)
    for r in recs:
        if r.get("cmd") == "ramp":
            ramp[r.get("concurrency")].append(r)
    ramp_txt = "; ".join(f"{c} in flight: TTFT p50 {np.median([x['ttft_ms'] for x in rs if x['ttft_ms']]):.0f} ms, "
                         f"{sum(x['status'] != 'ok' for x in rs)}/{len(rs)} failed"
                         for c, rs in sorted(ramp.items()) if any(x["ttft_ms"] for x in rs))
    rec = [r for r in recs if str(r.get("tag", "")).startswith("recover") and r["status"] == "ok"]
    first_429 = r429[0] if r429 else None
    rows = ["| Limit | Value found | How found | Confidence |", "|---|---|---|---|",
            f"| Requests per minute | {rpm or str(docs['rpm']) + ' (docs)'} | "
            f"{'429 body during burst probe' if rpm else 'docs rate-limits page; not in headers'} | {'high' if rpm else 'medium'} |",
            f"| Tokens per minute | {', '.join(sorted(lim_tok)) or tpm_body or NOT} | x-ratelimit-limit-tokens header on every response | {'high' if lim_tok else 'low'} |",
            f"| Requests per day | {', '.join(sorted(lim_req)) or NOT} | x-ratelimit-limit-requests header (Groq: this header is RPD) | {'high' if lim_req else 'low'} |",
            f"| Tokens per day | {tpd or str(docs['tpd']) + ' (docs)'} | {'429 body' if tpd else 'docs only; not in headers, not reached on purpose'} | {'high' if tpd else 'low'} |",
            f"| Requests in flight at once | {('no in-flight limit seen; ' + ramp_txt) if ramp_txt else NOT} | concurrency ramp probe | {'medium' if ramp_txt else 'low'} |",
            f"| What it returns when a limit is hit | "
            f"{('HTTP 429, retry-after=' + str(first_429['retry_after_s']) + 's, body: ' + (first_429['error_body'] or '')[:240].replace('|', '/')) if first_429 else NOT} | "
            f"limit probe | {'high' if first_429 else 'low'} |",
            f"| Time until it recovers | {str(min(r['since_429_s'] for r in rec)) + ' s after first 429' if rec else NOT} | "
            f"tiny requests after Retry-After | {'medium' if rec else 'low'} |"]
    return "\n".join(rows)


def surprises(df):
    out = []
    for (scen, src), g in df[~df["scenario"].isin(LOAD_EXCLUDE)].groupby(["scenario", "source"]):
        ok = g[g["status"] == "ok"]["first_token_ms"].dropna()
        if len(ok) >= 20:
            p50, p99 = np.percentile(ok, 50), np.percentile(ok, 99)
            if p50 > 0 and p99 / p50 >= 3:
                out.append(f"{scen}/{src}: first-token p99 is {p99 / p50:.1f}x the median ({p99:.0f} vs {p50:.0f} ms, N={len(ok)})")
        r = g["retries"]
        if r.sum() > 0:
            with_r = g[(g["retries"] > 0) & (g["status"] == "ok")]["total_ms"]
            without = g[(g["retries"] == 0) & (g["status"] == "ok")]["total_ms"]
            if len(with_r) >= 5 and len(without) >= 5:
                out.append(f"{scen}/{src}: requests that retried took median {with_r.median():.0f} ms vs {without.median():.0f} ms without "
                           f"(N={len(with_r)}/{len(without)})")
    ev = df[(df["scenario"] == "eval") & (df["status"] == "ok")]
    if ev["retrieval_setting"].nunique() > 1:
        tpa = (ev["tokens_in"] + ev["tokens_out"]).groupby(ev["retrieval_setting"]).mean()
        out.append(f"tokens per answer ranges {tpa.min():.0f}-{tpa.max():.0f} across settings "
                   f"({tpa.idxmin()} vs {tpa.idxmax()}): {tpa.max() / tpa.min():.2f}x")
    return out


def retrieval_share(trace_path, scenario=None):
    """Median share of the time-to-first-token spent in the retrieval tool (from trace.jsonl)."""
    shares = []
    try:
        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                if '"type": "request"' not in line:
                    continue
                r = json.loads(line)
                if scenario and r["scenario"] != scenario:
                    continue
                ft = next((e["t_ms"] for e in r["events"] if e["ev"] == "first_token"), None)
                tool = sum(e["ms"] for e in r["events"] if e["ev"] == "tool_end" and e.get("ms"))
                if ft and r["status"] == "ok":
                    shares.append(tool / ft)
    except FileNotFoundError:
        return None
    return (float(np.median(shares)), len(shares)) if shares else None


# ------------------------------------------------------------------ slow request explorer

def split_request(r):
    """Split one request's latency into waiting / working / retrying, before/after first token."""
    ev = r["events"]
    end = ev[-1]["t_ms"]
    ft = next((e["t_ms"] for e in ev if e["ev"] == "first_token"), None)
    intervals = []                                          # (kind, start_ms, end_ms, label)
    t_enq = next((e["t_ms"] for e in ev if e["ev"] == "enqueued"), None)
    for e in ev:
        if e["ev"] == "dequeued" and t_enq is not None:
            intervals.append(("waiting", t_enq, e["t_ms"], "admission queue"))
        if e["ev"] == "limiter_wait_end":
            start = next(x["t_ms"] for x in reversed(ev[:ev.index(e)]) if x["ev"] == "limiter_wait_start")
            intervals.append(("waiting", start, e["t_ms"], f"rate limiter ({e.get('step')})"))
        if e["ev"] == "slot_wait":
            intervals.append(("waiting", e["t_ms"] - e["ms"], e["t_ms"], "in-flight slot"))
        if e["ev"] == "call_end" and e["status"] != "ok":
            intervals.append(("retrying", e["t0"], e["t1"], f"failed attempt {e['attempt']} {e['kind'] or e['status']}"))
        if e["ev"] == "backoff_end":
            start = next(x for x in reversed(ev[:ev.index(e)]) if x["ev"] == "retry")
            intervals.append(("retrying", start["t_ms"], e["t_ms"], f"backoff {start['backoff_ms']} ms"))
    gaps = {"waiting": 0.0, "retrying": 0.0}
    split = {k: {"before": 0.0, "after": 0.0} for k in ("waiting", "working", "retrying")}
    for kind, a, b, _ in intervals:
        dur = max(0.0, b - a)
        gaps[kind] += dur
        if ft is None or b <= ft:
            split[kind]["before"] += dur
        elif a >= ft:
            split[kind]["after"] += dur
        else:
            split[kind]["before"] += ft - a
            split[kind]["after"] += b - ft
    work_before = (ft if ft is not None else end) - split["waiting"]["before"] - split["retrying"]["before"]
    work_after = (end - ft if ft is not None else 0) - split["waiting"]["after"] - split["retrying"]["after"]
    split["working"] = {"before": max(0, work_before), "after": max(0, work_after)}
    return end, ft, split, intervals


def slow(df, trace_path, nth, scenario):
    sel = df if scenario is None else df[df["scenario"] == scenario]
    sel = sel.sort_values("total_ms", ascending=False)
    if nth > len(sel):
        raise SystemExit("not that many requests")
    row = sel.iloc[nth - 1]
    rid = row["request_id"]
    rec = None
    with open(trace_path, encoding="utf-8") as f:
        for line in f:
            if rid in line and '"type": "request"' in line:
                rec = json.loads(line)
    if rec is None:
        raise SystemExit(f"{rid} not in {trace_path}")
    end, ft, split, intervals = split_request(rec)
    print(f"#{nth} slowest{' in ' + scenario if scenario else ''}: {rid}\n  status={row['status']} total_ms={row['total_ms']} "
          f"first_token_ms={row['first_token_ms']} retries={row['retries']} tokens={row['tokens_in']}+{row['tokens_out']}")
    print(f"  degraded={rec['degraded']} check={rec['check']} model={rec['model']}")
    print("\n  | Part | Before first token (ms) | After first token (ms) | Total (ms) |\n  |---|---|---|---|")
    for k in ("waiting", "working", "retrying"):
        s = split[k]
        print(f"  | {k} | {s['before']:.0f} | {s['after']:.0f} | {s['before'] + s['after']:.0f} |")
    print(f"\n  first token at {ft} ms, end at {end} ms. Intervals found in trace.jsonl:")
    for kind, a, b, label in intervals:
        print(f"    {kind:<9} {a:>8.0f} -> {b:>8.0f} ms  {label}")
    print("\n  Event timeline:")
    for e in rec["events"]:
        extra = {k: v for k, v in e.items() if k not in ("t_ms", "ev", "headers", "hits")}
        print(f"    {e['t_ms']:>9} ms  {e['ev']:<18} {json.dumps(extra, default=str)[:150]}")


# ------------------------------------------------------------------ main / verify

def render(df, cfg, trace_path):
    t2a, t2b, note = table2(df, cfg, trace_path)
    parts = ["## Table 1: Limits found in the real service\n", table1(cfg),
             "\n\n## Table 2a: Latency per load scenario\n", t2a,
             "\n\n## Table 2b: Outcomes per load scenario\n", t2b, f"\n\n{note}",
             "\n\n## Table 3: Retrieval settings\n", table3(df)]
    return "".join(parts)


def verify(cfg, results_path, trace_path, tables_path):
    df = pd.read_csv(results_path)
    assert list(df.columns) == COLUMNS, f"columns {list(df.columns)}"
    fresh = render(load(results_path), cfg, trace_path)
    saved = tables_path.read_text(encoding="utf-8").split("\n<!-- surprises -->")[0].strip()
    assert fresh.strip() == saved, "tables.md differs from a fresh recomputation: re-run analyze.py"
    print("OK tables.md == fresh recomputation from results.csv")
    run_log = config.path(cfg["run"]["run_log"])
    if run_log.exists():
        df["run_id"] = df["request_id"].str.rsplit("-", n=1).str[0]
        counts = df["run_id"].value_counts()
        bad = 0
        for line in open(run_log, encoding="utf-8"):
            r = json.loads(line)
            if r.get("results_csv", "results.csv") != results_path.name:
                continue
            got = int(counts.get(r["run_id"], 0))
            mark = "OK " if got == r["requests_sent"] else "BAD"
            bad += got != r["requests_sent"]
            print(f"{mark} {r['run_id']}: run_log requests_sent={r['requests_sent']} rows in csv={got}")
        assert bad == 0, "row counts do not match the load generator log"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--trace", default=None)
    ap.add_argument("--slow", type=int, default=None)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.set)
    results_path = config.path(a.results or cfg["run"]["results_csv"])
    trace_path = config.path(a.trace or cfg["run"]["trace_jsonl"])
    out_dir = config.ROOT / "runs" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_path = out_dir / ("tables.md" if results_path.name == "results.csv" else f"tables_{results_path.stem}.md")
    if a.verify:
        return verify(cfg, results_path, trace_path, tables_path)
    df = load(results_path)
    if a.slow is not None:
        return slow(df, trace_path, a.slow, a.scenario)
    text = render(df, cfg, trace_path)
    sur = surprises(df)
    share = retrieval_share(trace_path)
    if share:
        sur.append(f"median share of time-to-first-token spent in the retrieval tool: {100 * share[0]:.1f}% (N={share[1]})")
    tail = "\n<!-- surprises -->\n\n## Numbers we could not have guessed (candidates, flagged automatically)\n" + \
           ("\n".join(f"- {s}" for s in sur) if sur else "- none flagged yet")
    tables_path.write_text(text + "\n" + tail + "\n", encoding="utf-8")
    print(text + "\n" + tail)
    print(f"\n-> {tables_path}")


if __name__ == "__main__":
    main()

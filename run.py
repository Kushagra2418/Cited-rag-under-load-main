"""One command per scenario.

  python run.py --scenario steady --source standin
  python run.py --scenario burst | sustained_overload | limit_halved | daily_exhausted
  python run.py --scenario real_steady --source real          (asks before spending budget)
  python run.py --eval --source real [--settings c400_k4_bm25,c400_k4_hybrid] [--set pressure.force=\"close\"]
  python run.py --ask "How many heads does the base Transformer use?" --source standin
  python run.py --archive        (move results.csv / trace.jsonl to runs/archive/<time>/ to start clean)

Add `--set section.key=value` to change any config value for one run (e.g. --set retry.mode=\"naive\").
"""
import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import config


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ budget guard for the real service

def estimate_real_cost(cfg, n_requests):
    """Rough upper estimate of what a run will take from the shared daily budget."""
    p, m = cfg["pipeline"], cfg["models"]
    s = cfg["retrieval"]["settings"][cfg["retrieval"]["active_setting"]]
    calls = 1 + (p["understand_mode"] == "model") + (p["check_mode"] != "heuristic") + 0.15   # +15% regenerate/retry
    draft_tokens = s["k"] * s["chunk_tokens"] + 450 + m["draft_max_tokens"]
    small_tokens = 250 + m["small_max_tokens"]
    tokens = n_requests * (draft_tokens * 1.15 + small_tokens * (calls - 1.15))
    return round(n_requests * calls), round(tokens)


def confirm_real(cfg, n_requests, what):
    import loadgen

    req, tok = estimate_real_cost(cfg, n_requests)
    lim = cfg["limits"]["real"]
    print(f"\nREAL RUN: {what}\n  estimated requests: {req}  ({100 * req / lim['rpd']:.1f}% of {lim['rpd']}/day)"
          f"\n  estimated tokens:   {tok:,}  ({100 * tok / lim['tpd']:.1f}% of {lim['tpd']:,}/day)"
          f"\n  (estimate = upper bound from config; daily counter in {cfg['limiter']['daily_state_file']})")
    if input("Type 'yes' to spend this budget: ").strip().lower() != "yes":
        raise SystemExit("cancelled, nothing sent")


# ------------------------------------------------------------------ stand-in process

def ensure_standin(cfg, extra_args=()):
    """Start the stand-in if it is not up. Returns the process we started (or None)."""
    import httpx

    sc = cfg["standin"]
    url = f"http://{sc['host']}:{sc['port']}/admin/state"
    scaled = {k: sc[k] * sc["limit_scale"] for k in ("rpm", "tpm", "rpd", "tpd")}
    if scaled != {k: cfg["limits"]["standin"][k] for k in scaled}:
        raise SystemExit(f"[limits.standin] must equal standin limits x limit_scale = {scaled}")
    try:
        httpx.get(url, timeout=1)
        log("stand-in already running")
        return None
    except httpx.HTTPError:
        pass
    if not sc["autostart"]:
        raise SystemExit("stand-in not running: python standin_server.py")
    proc = subprocess.Popen([sys.executable, str(config.ROOT / "standin_server.py"), *extra_args])
    for _ in range(60):
        time.sleep(0.5)
        if proc.poll() is not None:
            raise SystemExit("stand-in failed to start (see message above)")
        try:
            state = httpx.get(url, timeout=1).json()
            log(f"stand-in started: limits={state['limits']} calibrated={state['calibrated']}")
            return proc
        except httpx.HTTPError:
            continue
    proc.terminate()
    raise SystemExit("stand-in did not come up")


# ------------------------------------------------------------------ runs

async def build(cfg, source, retriever, results_path=None, trace_path=None, api_key=None):
    from limiter import Gate, Gateway
    from llm import LLMClient
    from logger import Writer
    from pipeline import Relay

    client = LLMClient(cfg, source, api_key=api_key)
    gateway = Gateway(cfg, source, client)
    gate = Gate(cfg, asyncio.get_running_loop().time)
    writer = Writer(cfg, results_path, trace_path)
    return Relay(cfg, source, retriever, gateway, gate, writer), client


async def run_load(cfg, source, scenario, retriever, args):
    import loadgen
    from logger import iso_ms, sample_queue, source_label

    sc = cfg["scenarios"][scenario]
    relay, client = await build(cfg, source, retriever, args.results, args.trace)
    label = args.label or scenario
    run_id = f"{label}-{source}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_queue(relay.writer, relay.gate, run_id, cfg["run"]["queue_sample_ms"], stop))
    started = datetime.now(timezone.utc)
    log(f"run {run_id}: shape={sc['shape']} rate={sc['rate_per_min']}/min duration={sc['duration_s']}s "
        f"retry={cfg['retry']['mode']} setting={cfg['retrieval']['active_setting']}")
    try:
        plan, outs, elapsed = await loadgen.run_scenario(scenario, cfg, source, relay, run_id, log, label)
    finally:
        stop.set()
        await sampler
        await client.close()
    counts = {}
    for o in outs:
        counts[o.status] = counts.get(o.status, 0) + 1
    entry = {"run_id": run_id, "scenario": label, "shape": scenario, "source": source_label(source),
             "requests_sent": len(plan), "rows_written": len(outs), "started_utc": iso_ms(started),
             "ended_utc": iso_ms(), "elapsed_s": round(elapsed, 1), "config_rate_per_min": sc["rate_per_min"],
             "statuses": counts, "peak_queue": relay.gate.peak, "retry_mode": cfg["retry"]["mode"],
             "setting": cfg["retrieval"]["active_setting"], "overrides": args.set,
             "results_csv": str(relay.writer.results_path.name)}
    path = config.path(cfg["run"]["run_log"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    log(f"done: {len(plan)} requests in {elapsed:.0f}s  statuses={counts}  peak_queue={relay.gate.peak}")


async def run_eval(cfg, source, retriever, args):
    import loadgen
    from pipeline import result_row

    questions = loadgen.load_questions(cfg)
    settings = args.settings.split(",") if args.settings else cfg["eval"]["settings"]
    force = cfg["pressure"].get("force") or ""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    for setting in settings:
        label = f"{setting}@{force}" if force else setting
        run_id = f"eval-{label.replace('@', '-')}-{source}-{stamp}"
        out_dir = config.path(cfg["eval"]["out_dir"]) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        relay, client = await build(cfg, source, retriever, args.results, args.trace)
        log(f"eval {run_id}: {len(questions)} questions, setting={label}")
        with open(out_dir / "answers.jsonl", "w", encoding="utf-8") as f:
            for i, q in enumerate(questions):
                # Pace BETWEEN questions (outside the timed request) so the eval is never dropped by
                # the per-minute token limit and its latency numbers do not include our own pacing.
                s = cfg["retrieval"]["settings"][setting]
                lim = relay.gateway.limits(cfg["models"]["draft"])
                need = s["k"] * s["chunk_tokens"] + 450 + cfg["models"]["draft_max_tokens"]
                while (w := lim.wait_time(need)) > 0:
                    await asyncio.sleep(w)
                o = await relay.handle(f"{run_id}-{i:03d}", q["question"], "eval", setting=setting,
                                       setting_label=label, write=False)
                rec = {"question": q, "row": result_row(o), "reply": o.reply, "refused": o.refused,
                       "check": o.check, "citations": o.citations, "degraded": o.degraded, "model": o.model,
                       "usage_estimated": o.usage_estimated,
                       "retrieved": [{"label": h.chunk.label(), "chunk_id": h.chunk.chunk_id, "score": round(h.score, 3),
                                      "key": h.key, "text": h.chunk.text[:600]} for h in o.hits]}
                f.write(json.dumps(rec, default=str) + "\n")
                f.flush()
                log(f"  {q['id']} {o.status:<12} refused={o.refused!s:<5} ft={o.first_token_ms()} "
                    f"tok={o.tokens_in}+{o.tokens_out}  {o.reply[:90]!r}")
        await client.close()
        log(f"saved {out_dir / 'answers.jsonl'}  ->  grade it with: python grade.py {run_id}")


async def run_ask(cfg, source, retriever, question, args):
    relay, client = await build(cfg, source, retriever, args.results, args.trace)
    o = await relay.handle(f"ask-{source}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}", question, "ask")
    await client.close()
    print(f"\nstatus={o.status} first_token_ms={o.first_token_ms()} total_ms={o.total_ms()} "
          f"tokens={o.tokens_in}+{o.tokens_out} retries={o.retries} check={o.check} degraded={o.degraded}\n")
    print(o.reply)


def archive(cfg):
    dest = config.ROOT / "runs" / "archive" / datetime.now().strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    for key in ("results_csv", "trace_jsonl", "run_log"):
        p = config.path(cfg["run"][key])
        if p.exists():
            shutil.move(str(p), dest / p.name)
    log(f"archived to {dest}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario")
    ap.add_argument("--label", default=None, help="scenario name written to results.csv (default: --scenario)")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--settings", default=None, help="comma-separated retrieval settings for --eval")
    ap.add_argument("--ask")
    ap.add_argument("--source", choices=["real", "standin"])
    ap.add_argument("--archive", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the budget confirmation (scripted re-runs)")
    ap.add_argument("--results", default=None, help="write rows to another CSV (e.g. smoke tests)")
    ap.add_argument("--trace", default=None)
    ap.add_argument("--standin-args", default="", help="extra args for an auto-started stand-in")
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    cfg = config.load(overrides=args.set)
    if args.archive:
        return archive(cfg)
    source = args.source or cfg["run"]["source"]

    # Budget check BEFORE loading anything or sending anything.
    if source == "real" and not args.yes:
        if args.scenario:
            sc = cfg["scenarios"][args.scenario]
            confirm_real(cfg, round(sc["rate_per_min"] * sc["duration_s"] / 60 * 1.1), f"scenario {args.scenario}")
        elif args.eval:
            import loadgen

            n = len(loadgen.load_questions(cfg)) * len(args.settings.split(",") if args.settings else cfg["eval"]["settings"])
            confirm_real(cfg, n, "eval")
        elif args.ask:
            confirm_real(cfg, 1, "one question")

    # The auto-started stand-in gets the same --set overrides, so both sides agree on limits.
    proc = (ensure_standin(cfg, args.standin_args.split() + [f"--set={s}" for s in args.set])
            if source == "standin" else None)
    try:
        from retrieve import Retriever
        log("loading retriever (models + indexes, once)...")
        retriever = Retriever(cfg)
        if args.scenario:
            asyncio.run(run_load(cfg, source, args.scenario, retriever, args))
        elif args.eval:
            asyncio.run(run_eval(cfg, source, retriever, args))
        elif args.ask:
            asyncio.run(run_ask(cfg, source, retriever, args.ask, args))
        else:
            ap.print_help()
    finally:
        if proc is not None:
            proc.terminate()


if __name__ == "__main__":
    main()

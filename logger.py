"""results.csv (one row per request, the graded raw file) and trace.jsonl (events per request).

Conventions (also in README):
- start_time: ISO 8601 UTC with milliseconds, e.g. 2026-11-11T10:15:02.123Z, = when the request arrived.
- first_token_ms: arrival -> first visible token the user receives (includes queueing). Filled only
  when status=ok. Empty when the user never got an answer token.
- total_ms: arrival -> reply complete, or -> the moment it failed / was shed / the user gave up.
- status: ok | rate_limited | timeout | error. A user giving up is status=timeout.
- tokens_in/tokens_out: summed over every model call of the request, including retries.
"""
import asyncio
import csv
import json
import threading
from datetime import datetime, timezone

import config

COLUMNS = ["request_id", "scenario", "source", "start_time", "first_token_ms", "total_ms", "status",
           "retries", "tokens_in", "tokens_out", "retrieval_setting", "answer_grade"]
STATUSES = {"ok", "rate_limited", "timeout", "error"}
SOURCES = {"real", "stand-in"}
GRADES = {"", "correct", "wrong", "refused_correctly", "refused_wrongly"}


def iso_ms(dt=None):
    dt = dt or datetime.now(timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def source_label(source):
    return "real" if source == "real" else "stand-in"


class Trace:
    """Collects timestamped events for one request; times are ms since arrival."""

    def __init__(self, rid, t0, clock):
        self.rid, self.t0, self.clock = rid, t0, clock
        self.events = []

    def rel(self, t):
        return None if t is None else round((t - self.t0) * 1000, 1)

    def ev(self, name, **fields):
        self.events.append({"t_ms": self.rel(self.clock()), "ev": name, **fields})


class Writer:
    """Single writer guarded by a lock; every row is flushed immediately so a crash loses nothing."""

    def __init__(self, cfg, results_path=None, trace_path=None):
        self.results_path = config.path(results_path or cfg["run"]["results_csv"])
        self.trace_path = config.path(trace_path or cfg["run"]["trace_jsonl"])
        self.lock = threading.Lock()
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.results_path.exists() or self.results_path.stat().st_size == 0:
            with open(self.results_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(COLUMNS)

    def row(self, **r):
        missing = [c for c in COLUMNS if c not in r]
        if missing:
            raise ValueError(f"results row missing {missing}")
        assert r["status"] in STATUSES, r["status"]
        assert r["source"] in SOURCES, r["source"]
        assert (r["answer_grade"] or "") in GRADES, r["answer_grade"]
        with self.lock, open(self.results_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["" if r[c] is None else r[c] for c in COLUMNS])
            f.flush()

    def trace(self, obj):
        with self.lock, open(self.trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, default=str) + "\n")
            f.flush()


async def sample_queue(writer, gate, run_id, every_ms, stop):
    """Background task: queue length over time, for the peak-queue column and plots."""
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    while not stop.is_set():
        writer.trace({"type": "queue_sample", "run_id": run_id, "t_ms": round((loop.time() - t0) * 1000),
                      "queued": gate.waiting(), "inflight": gate.inflight})
        try:
            await asyncio.wait_for(stop.wait(), every_ms / 1000)
        except TimeoutError:
            pass

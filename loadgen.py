"""Open-loop load generation: arrival times are fixed in advance from a seeded RNG and never wait
for replies (a closed loop would hide overload by slowing arrivals down).

Shapes: poisson (steady / overload / limit_halved / daily_exhausted) and burst (a spike on top
of a base rate). The request mix picks short, many-step (cross-paper) and looping (unanswerable,
retrieval widens then refuses) questions.
"""
import asyncio
import json
import random

import httpx

import config

POOLS = {"short": ("answerable", "numeric", "table-or-equation"),
         "many_step": ("cross-paper",),
         "looping": ("unanswerable", "adversarial-near-miss")}


def arrivals(sc, rng):
    """Arrival offsets in seconds."""
    def poisson(rate_per_min, start, end):
        out, t = [], start
        if rate_per_min <= 0:
            return out
        while True:
            t += rng.expovariate(rate_per_min / 60.0)
            if t >= end:
                return out
            out.append(t)

    ts = poisson(sc["rate_per_min"], 0.0, sc["duration_s"])
    if sc["shape"] == "burst":
        b0 = sc["burst_start_s"]
        ts += poisson(sc["burst_rate_per_min"] - sc["rate_per_min"], b0, b0 + sc["burst_len_s"])
    return sorted(ts)


def load_questions(cfg):
    data = json.loads(config.path(cfg["eval"]["questions"]).read_text(encoding="utf-8"))
    return data["questions"]


def pick(rng, mix, questions):
    kinds = list(mix)
    kind = rng.choices(kinds, weights=[mix[k] for k in kinds])[0]
    pool = [q for q in questions if q["type"] in POOLS[kind]] or questions
    return kind, rng.choice(pool)


async def admin(cfg, path, payload=None):
    url = f"http://{cfg['standin']['host']}:{cfg['standin']['port']}{path}"
    async with httpx.AsyncClient(timeout=5) as c:
        r = await (c.post(url, json=payload) if payload is not None else c.get(url))
        r.raise_for_status()
        return r.json()


async def run_scenario(name, cfg, source, relay, run_id, log, label=None):
    """name picks the load shape from config; label is what goes in results.csv (e.g. burst_naive_retry)."""
    sc = cfg["scenarios"][name]
    label = label or name
    rng = random.Random(cfg["run"]["seed"])
    questions = load_questions(cfg)
    times = arrivals(sc, rng)
    plan = [(t, *pick(rng, cfg["mix"], questions)) for t in times]
    loop = asyncio.get_running_loop()

    if source == "standin":
        await admin(cfg, "/admin/reset", {})
        if name == "daily_exhausted":
            await admin(cfg, "/admin/daily", {"requests_left": sc["daily_requests_left"]})
            log(f"stand-in daily budget set to {sc['daily_requests_left']} requests")
    elif name in ("limit_halved", "daily_exhausted"):
        raise SystemExit(f"{name} changes the provider's limits; only possible on the stand-in.")

    async def halve_later():
        await asyncio.sleep(sc["halve_at_s"])
        lim = (await admin(cfg, "/admin/state"))["limits"]
        new = await admin(cfg, "/admin/limits", {"rpm": lim["rpm"] // 2, "tpm": lim["tpm"] // 2})
        relay.writer.trace({"type": "scenario_event", "run_id": run_id, "event": "limits_halved",
                            "t_s": sc["halve_at_s"], "limits": new})
        log(f"t={sc['halve_at_s']}s stand-in per-minute limits halved -> {new}")

    side = asyncio.create_task(halve_later()) if name == "limit_halved" else None
    t0 = loop.time()
    tasks = []
    for i, (t, kind, q) in enumerate(plan):
        delay = t0 + t - loop.time()
        if delay > 0:
            await asyncio.sleep(delay)
        rid = f"{run_id}-{i:05d}"
        relay.writer.trace({"type": "arrival", "run_id": run_id, "request_id": rid, "kind": kind, "qid": q["id"]})
        tasks.append(asyncio.create_task(relay.handle(rid, q["question"], label)))
        if (i + 1) % 25 == 0:
            log(f"  sent {i + 1}/{len(plan)}  queued={relay.gate.waiting()} inflight={relay.gate.inflight}")
    outs = await asyncio.gather(*tasks)
    if side is not None:
        side.cancel()
    return plan, outs, loop.time() - t0

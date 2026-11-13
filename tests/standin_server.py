"""A stand-in for Groq's OpenAI-compatible chat endpoint that I control.

It can be slow (fitted lognormal + heavy tail), slower under load, fail (5xx, dropped connection,
malformed chunk, hang), succeed slowly, refuse with 429 + Retry-After + x-ratelimit-* headers, and
streams its reply in SSE chunks with usage in the final chunk.

Run:  python standin_server.py [--no-faults] [--allow-uncalibrated]
Admin: GET /admin/state, POST /admin/limits {"rpm":..,"tpm":..,"rpd":..,"tpd":..},
       POST /admin/daily {"requests_left": n}, POST /admin/reset
"""
import argparse
import asyncio
import json
import math
import random
import re
import time
import uuid
from collections import deque

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

import config
from llm import estimate_prompt_tokens, estimate_tokens

app = FastAPI()
S = {}   # server state, filled in setup()


def setup(cfg, no_faults, allow_uncalibrated):
    sc = cfg["standin"]
    params_file = config.path(sc["params_file"])
    if params_file.exists():
        params = json.loads(params_file.read_text(encoding="utf-8"))
        params["calibrated"] = True
    elif allow_uncalibrated or sc["allow_uncalibrated"]:
        params = {"ttft_median_ms": sc["uncal_ttft_median_ms"], "ttft_sigma": sc["uncal_ttft_sigma"],
                  "tps_median": sc["uncal_tps_median"], "tps_sigma": sc["uncal_tps_sigma"],
                  "p_tail": sc["uncal_p_tail"], "tail_factor": sc["uncal_tail_factor"],
                  "out_tokens_median": 120, "out_tokens_sigma": 0.5, "calibrated": False}
        print("WARNING: stand-in is UNCALIBRATED (placeholder parameters). Do not report these numbers.")
    else:
        raise SystemExit(f"No {params_file}. Run probe_groq.py then calibrate.py fit, or pass --allow-uncalibrated for smoke tests.")
    scale = sc["limit_scale"]
    S.update(cfg=cfg, sc=sc, params=params, rng=random.Random(cfg["run"]["seed"] + 7),
             faults=not no_faults, inflight=0,
             limits={"rpm": sc["rpm"] * scale, "tpm": sc["tpm"] * scale, "rpd": sc["rpd"] * scale, "tpd": sc["tpd"] * scale},
             models={})
    print(f"stand-in params: {json.dumps(params)}")
    print(f"stand-in limits per model: {S['limits']}  faults={'on' if S['faults'] else 'off'}")


def _model_state(model):
    if model not in S["models"]:
        S["models"][model] = {"req": deque(), "tok": deque(), "day_req": 0, "day_tok": 0, "day_start": time.time(),
                              "b_req": [0.0, time.time()], "b_tok": [0.0, time.time()]}
    return S["models"][model]


def _go_duration(seconds):
    """Format like Groq's reset headers: '2m59.56s', '7.66s'."""
    h, rest = divmod(max(0.0, seconds), 3600)
    m, s = divmod(rest, 60)
    if h >= 1:
        return f"{int(h)}h{int(m)}m{s:.2f}s"
    return f"{int(m)}m{s:.2f}s" if m >= 1 else f"{s:.2f}s"


def _window(dq, now):
    while dq and dq[0][0] <= now - 60:
        dq.popleft()
    return sum(x for _, x in dq)


def _continuous():
    """Minute limits as a continuously refilling bucket (matches what the real service did:
    recovered 2.2 s after a 429 at 30 RPM and 12.7 s at 7000 input tokens/min) instead of a
    sliding 60 s window that would keep a burst blocked for almost a minute."""
    return S["sc"].get("limit_refill", "continuous") == "continuous"


def _decay(b, per_min, now):
    """Used amount right now: it drains at limit/60 per second. b = [used, last_update_time]."""
    used = max(0.0, b[0] - max(0.0, now - b[1]) * per_min / 60.0)   # never negative elapsed time
    b[0], b[1] = used, now
    return used


def _used_req(st, now):
    if _continuous():
        return _decay(st["b_req"], S["limits"]["rpm"], now)
    return len([1 for t, _ in st["req"] if t > now - 60])


def _used_tok(st, now):
    if _continuous():
        return _decay(st["b_tok"], S["limits"]["tpm"], now)
    return _window(st["tok"], now)


def _admit(st, need_tokens, now):
    if _continuous():
        st["b_req"][0] += 1
        st["b_tok"][0] += need_tokens
    else:
        st["req"].append((now, 1))
        st["tok"].append((now, need_tokens))


def _refund(st, n_tokens, now):
    """Give back the part of the max_tokens reservation that was not produced (assumption:
    the real service does this; the probes only showed the reservation, not a refund)."""
    if _continuous():
        _decay(st["b_tok"], S["limits"]["tpm"], now)
        st["b_tok"][0] = max(0.0, st["b_tok"][0] - n_tokens)
    else:
        st["tok"].append((now, -n_tokens))


def _headers(st, now):
    L = S["limits"]
    used_tok = _used_tok(st, now)
    if _continuous():
        tok_reset = used_tok / (L["tpm"] / 60.0)          # time until the bucket is empty again
    else:
        tok_reset = (st["tok"][0][0] + 60 - now) if st["tok"] else 0.0
    day_left = 86400 - (now - st["day_start"])
    return {"x-ratelimit-limit-requests": str(L["rpd"]),
            "x-ratelimit-limit-tokens": str(L["tpm"]),
            "x-ratelimit-remaining-requests": str(max(0, L["rpd"] - st["day_req"])),
            "x-ratelimit-remaining-tokens": str(max(0, int(L["tpm"] - used_tok))),
            "x-ratelimit-reset-requests": _go_duration(day_left),
            "x-ratelimit-reset-tokens": _go_duration(tok_reset),
            "x-request-id": f"req_{uuid.uuid4().hex[:24]}"}


def _limit_check(model, st, need_tokens, now):
    """Returns None or (scope_text, type, limit, used, retry_after_s). Same order Groq documents:
    day limits first (no point waiting a minute), then minute limits."""
    L = S["limits"]
    if st["day_req"] + 1 > L["rpd"]:
        return ("requests per day (RPD)", "requests", L["rpd"], st["day_req"], 86400 - (now - st["day_start"]))
    if st["day_tok"] + need_tokens > L["tpd"]:
        return ("tokens per day (TPD)", "tokens", L["tpd"], st["day_tok"], 86400 - (now - st["day_start"]))
    used_req = _used_req(st, now)
    if used_req + 1 > L["rpm"]:
        if _continuous():
            wait = (used_req + 1 - L["rpm"]) / (L["rpm"] / 60.0)        # real: 2.0 s at 30 RPM
        else:
            wait = st["req"][0][0] + 60 - now
        return ("requests per minute (RPM)", "requests", L["rpm"], int(round(used_req)), wait)
    used_tok = _used_tok(st, now)
    if used_tok + need_tokens > L["tpm"]:
        if _continuous():
            # time until enough tokens have drained: real 11.9 s for Used 5592 + Requested 2797 vs 7000
            wait = (used_tok + need_tokens - L["tpm"]) / (L["tpm"] / 60.0)
        else:
            # Retry-After = when enough old tokens fall out of the window.
            acc, wait = used_tok, 0.0
            for t, x in st["tok"]:
                acc -= x
                wait = t + 60 - now
                if acc + need_tokens <= L["tpm"]:
                    break
        return ("tokens per minute (TPM)", "tokens", L["tpm"], int(used_tok), max(0.1, wait))
    return None


def _answer_text(messages, n_tokens):
    """Content is the least realistic part: echo passage S1 with a citation so the pipeline's
    checks see a well-formed answer; JSON for the understand step; a verdict for the check step."""
    last = messages[-1]["content"]
    if "Respond with JSON only" in last:
        q = last.rsplit("Question:", 1)[-1].strip()
        return json.dumps({"query": q, "class": "answerable", "papers": []})
    if "SUPPORTED or UNSUPPORTED" in last:
        return "SUPPORTED"
    m = re.search(r"\[S1\][^\n]*\n(.*?)(?:\n\n\[S2\]|\n\nQuestion:)", last, re.S)
    if not m:
        return " ".join(["token"] * n_tokens)
    words = m.group(1).split()
    out, toks = [], 0
    while toks < n_tokens - 3 and words:
        w = words[len(out) % len(words)]
        out.append(w)
        toks = len(out) * 4 // 3
    return " ".join(out) + " [S1]."


def _sse(obj):
    return f"data: {json.dumps(obj)}\n\n"


@app.post("/openai/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    model, messages = body.get("model", "standin"), body.get("messages", [])
    max_tokens = int(body.get("max_tokens") or 512)
    P, sc, rng = S["params"], S["sc"], S["rng"]
    now = time.time()
    st = _model_state(model)
    prompt_tokens = estimate_prompt_tokens(messages)
    # Reserve prompt + max_tokens at admission (assumption: Groq checks against max_tokens too).
    hit = _limit_check(model, st, prompt_tokens + max_tokens, now)
    if hit:
        scope, kind, limit, used, retry = hit
        msg = (f"Rate limit reached for model `{model}` in organization `org_standin` service tier `on_demand` "
               f"on {scope}: Limit {limit}, Used {used}, Requested {prompt_tokens + max_tokens if kind == 'tokens' else 1}. "
               f"Please try again in {_go_duration(retry)}.")
        h = _headers(st, now)
        h["retry-after"] = str(max(1, math.ceil(retry)))
        return JSONResponse({"error": {"message": msg, "type": kind, "code": "rate_limit_exceeded"}},
                            status_code=429, headers=h)
    _admit(st, prompt_tokens + max_tokens, now)
    st["day_req"] += 1

    f = S["faults"]
    roll = rng.random()
    if f and roll < sc["p_server_error"]:
        code = rng.choice([500, 503])
        return JSONResponse({"error": {"message": "Internal Server Error" if code == 500 else "Service Unavailable",
                                       "type": "internal_server_error"}}, status_code=code, headers=_headers(st, now))
    roll -= sc["p_server_error"]
    mode = "normal"
    for name in ("p_conn_reset", "p_malformed", "p_hang", "p_slow_success"):
        if f and 0 <= roll < sc[name]:
            mode = name[2:]
            break
        roll -= sc[name]

    # Latency: lognormal body x heavy tail x load slowdown (x slow-success).
    ttft = rng.lognormvariate(math.log(P["ttft_median_ms"]), P["ttft_sigma"]) / 1000
    if rng.random() < P["p_tail"]:
        ttft *= P["tail_factor"]
    tps = rng.lognormvariate(math.log(P["tps_median"]), P["tps_sigma"])
    S["inflight"] += 1
    load = 1 + sc["load_slope"] * max(0, S["inflight"] - sc["load_knee"])
    ttft *= load
    tps /= load
    if mode == "slow_success":
        ttft *= sc["slow_success_factor"]
        tps /= sc["slow_success_factor"]
    n_out = max(1, min(max_tokens, int(rng.lognormvariate(math.log(P["out_tokens_median"]), P["out_tokens_sigma"]))))
    text = _answer_text(messages, n_out)
    pieces = re.findall(r"\S+\s*", text)
    words_per_chunk = max(1, sc["chunk_tokens"] * 3 // 4)
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:20]}", int(now)
    headers = _headers(st, now)

    async def stream():
        sent_tokens = 0
        try:
            await asyncio.sleep(ttft)
            if mode == "hang":
                await asyncio.sleep(3600)
            yield _sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            t_stream = time.perf_counter()
            for n, i in enumerate(range(0, len(pieces), words_per_chunk)):
                piece = "".join(pieces[i:i + words_per_chunk])
                # Absolute schedule: chunk n is due at n * chunk_tokens / tps after the first one.
                due = t_stream + n * sc["chunk_tokens"] / tps - time.perf_counter()
                if due > 0:
                    await asyncio.sleep(due)
                if mode == "conn_reset" and i >= len(pieces) // 2:
                    raise ConnectionResetError("stand-in: dropped connection mid-stream")
                if mode == "malformed" and i >= len(pieces) // 2:
                    yield "data: {\"id\": \"broken\", \"choices\": [{\"delta\": {\"content\": \n\n"
                    return
                sent_tokens += estimate_tokens(piece)
                yield _sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
            usage = {"prompt_tokens": prompt_tokens, "completion_tokens": sent_tokens,
                     "total_tokens": prompt_tokens + sent_tokens}
            yield _sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "x_groq": {"id": headers["x-request-id"], "usage": usage}, "usage": usage})
            yield "data: [DONE]\n\n"
        finally:
            S["inflight"] -= 1
            # Reconcile the minute/day token windows with what was actually produced.
            _refund(st, max_tokens - sent_tokens, time.time())
            st["day_tok"] += prompt_tokens + sent_tokens

    return StreamingResponse(stream(), media_type="text/event-stream", headers=headers)


@app.get("/openai/v1/models")
async def models():
    return {"object": "list", "data": [{"id": m, "object": "model"} for m in
                                       (S["cfg"]["models"]["draft"], S["cfg"]["models"]["draft_fallback"], S["cfg"]["models"]["small"])]}


@app.get("/admin/state")
async def state():
    now = time.time()
    return {"limits": S["limits"], "inflight": S["inflight"], "calibrated": S["params"]["calibrated"],
            "faults": S["faults"],
            "models": {m: {"req_last_min": round(_used_req(st, now)),
                           "tok_last_min": round(_used_tok(st, now)), "day_req": st["day_req"], "day_tok": st["day_tok"]}
                       for m, st in S["models"].items()}}


@app.post("/admin/limits")
async def set_limits(req: Request):
    S["limits"].update({k: int(v) for k, v in (await req.json()).items() if k in S["limits"]})
    return S["limits"]


@app.post("/admin/daily")
async def set_daily(req: Request):
    left = int((await req.json())["requests_left"])
    for m in (S["cfg"]["models"]["draft"], S["cfg"]["models"]["draft_fallback"], S["cfg"]["models"]["small"]):
        _model_state(m)["day_req"] = max(0, S["limits"]["rpd"] - left)
    return {"requests_left": left}


@app.post("/admin/reset")
async def reset():
    sc = S["sc"]
    s = sc["limit_scale"]
    S["limits"] = {"rpm": sc["rpm"] * s, "tpm": sc["tpm"] * s, "rpd": sc["rpd"] * s, "tpd": sc["tpd"] * s}
    S["models"] = {}
    S["rng"] = random.Random(S["cfg"]["run"]["seed"] + 7)
    return {"ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-faults", action="store_true")
    ap.add_argument("--allow-uncalibrated", action="store_true")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.set)
    setup(cfg, a.no_faults, a.allow_uncalibrated)
    uvicorn.run(app, host=cfg["standin"]["host"], port=cfg["standin"]["port"], log_level="warning")


if __name__ == "__main__":
    main()
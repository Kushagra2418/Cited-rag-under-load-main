"""The system under test: UNDERSTAND -> RETRIEVE (tool) -> DECIDE (branch/loop) -> DRAFT -> CHECK.

One Relay object per run; it holds everything loaded once (retriever, prompts, vocabulary).
Each request is one call to Relay.handle(), which always produces exactly one results.csv row.
"""
import asyncio
if hasattr(asyncio, "timeout_at"):
    _timeout_at = asyncio.timeout_at
else:
    from async_timeout import timeout_at as _timeout_at

def _reschedule(timer, when):
    if hasattr(timer, "reschedule"):
        timer.reschedule(when)
    else:
        timer.update(when)
import json
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import config
from limiter import CallFailed, DailyExhausted, Shed
from llm import estimate_tokens
from logger import Trace, iso_ms, source_label
from retrieve import min_score, papers_named, tokenize

CITE = re.compile(r"\[S(\d+)\]")
NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:%)?")
DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten",
}


@dataclass
class Outcome:
    rid: str
    question: str
    scenario: str
    source: str
    setting: str
    status: str = "ok"
    reply: str = ""
    refused: bool = False
    retracted: bool = False
    daily_reply: bool = False
    check: str = ""
    citations: list = field(default_factory=list)
    hits: list = field(default_factory=list)
    degraded: list = field(default_factory=list)
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    usage_estimated: bool = False
    retries: int = 0
    tool_failures: int = 0
    start_wall: datetime = None
    t0: float = 0.0                  # loop clock: deadlines and asyncio timeouts
    p0: float = 0.0                  # perf_counter: every reported duration (Windows loop clock is 15.6 ms coarse)
    t_first: float | None = None
    t_end: float | None = None
    give_up_total: float = 0.0
    deadline: float = 0.0
    timer: object = None
    label: str = ""
    error_detail: str = ""

    def add(self, res, retries=0):
        if res is not None:
            self.tokens_in += res.tokens_in
            self.tokens_out += res.tokens_out
            self.usage_estimated |= res.usage_estimated
        self.retries += retries

    def first_token_ms(self):
        # Only a request that ends ok has a first token in results.csv (see logger.py conventions).
        if self.status != "ok" or self.t_first is None:
            return None
        return round((self.t_first - self.p0) * 1000, 1)

    def total_ms(self):
        return round((self.t_end - self.p0) * 1000, 1)


def result_row(out, grade=""):
    return dict(request_id=out.rid, scenario=out.scenario, source=source_label(out.source),
                start_time=iso_ms(out.start_wall), first_token_ms=out.first_token_ms(),
                total_ms=out.total_ms(), status=out.status, retries=out.retries,
                tokens_in=out.tokens_in, tokens_out=out.tokens_out,
                retrieval_setting=out.label, answer_grade=grade)


class ToolFailed(Exception):
    pass


def load_prompts():
    d = config.ROOT / "prompts"
    return {p.stem: p.read_text(encoding="utf-8") for p in d.glob("*.txt")}


def format_passages(hits):
    return "\n\n".join(f"[S{i}] {h.chunk.label()}\n{h.chunk.text}" for i, h in enumerate(hits, 1))


def heuristic_check(answer, hits, refusal):
    """Cheap, zero-token verification. Returns (ok, reason)."""
    a = answer.strip()
    if not a:
        return False, "empty"
    if a.rstrip(".") == refusal.rstrip("."):
        return True, "refusal"
    cited = [int(x) for x in CITE.findall(a)]
    if not cited:
        return False, "no_citation"
    if any(c < 1 or c > len(hits) for c in cited):
        return False, "invalid_citation"
    # Every number in the answer must appear in one of the passages it cites (allow matching word-numbers).
    source = " ".join(hits[c - 1].chunk.text for c in set(cited)).replace(",", "")
    source_lower = source.lower()
    for num in NUMBER.findall(CITE.sub("", a)):
        n = num.replace(",", "").rstrip("%")
        word = DIGIT_WORDS.get(n)
        if n not in source and not (word and re.search(rf"\b{word}\b", source_lower)):
            return False, f"unsupported_number:{num}"
    return True, "ok"


class Relay:
    def __init__(self, cfg, source, retriever, gateway, gate, writer):
        self.cfg, self.source = cfg, source
        self.retriever, self.gateway, self.gate, self.writer = retriever, gateway, gate, writer
        self.prompts = load_prompts()
        self.p = cfg["pipeline"]
        self.refusal = self.p["refusal_sentence"]
        self.retrieval_slots = asyncio.Semaphore(cfg["retrieval"]["max_parallel"])
        self.retrieval_waiting = 0                     # requests queued for a retrieval slot
        self.fault_rng = random.Random(cfg["run"]["seed"] + 1)
        self.vocab = {s: retriever.vocabulary(s) for s in cfg["retrieval"]["settings"]}
        self.loop = asyncio.get_running_loop()
        estimate_tokens("warm up")                    # load the tokenizer now, not inside the first request's timing

    # ------------------------------------------------------------ entry point

    async def handle(self, rid, question, scenario, setting=None, setting_label=None, grade="", write=True,
                     trace_enabled=True):
        setting = setting if setting is not None else self.cfg["retrieval"]["active_setting"]
        t0 = self.loop.time()
        out = Outcome(rid=rid, question=question, scenario=scenario, source=self.source, setting=setting,
                      start_wall=datetime.now(timezone.utc), t0=t0, p0=time.perf_counter())
        pat = self.cfg["patience"]
        out.deadline = t0 + pat["first_token_ms"] / 1000      # until the first token arrives
        out.give_up_total = t0 + pat["total_ms"] / 1000        # after it
        trace = Trace(rid, out.p0, time.perf_counter)
        trace.ev("arrive", question=question[:200], setting=setting)
        try:
            async with _timeout_at(out.deadline) as timer:
                out.timer = timer
                await self._run(out, trace)
        except (TimeoutError, asyncio.TimeoutError):
            out.status = "timeout"
            trace.ev("user_gave_up", had_first_token=out.t_first is not None)
        except Exception as e:                 # a bug must still produce a row, not vanish
            out.status = "error"
            out.error_detail = f"{type(e).__name__}: {str(e)[:200]}"
            trace.ev("crash", error=repr(e)[:500])
        out.t_end = time.perf_counter()
        trace.ev("done", status=out.status)
        out.label = setting_label or setting
        if write:   # eval runs write their row later, after the grade is confirmed (grade.py)
            self.writer.row(**result_row(out, grade))
        if trace_enabled:
            self.writer.trace({"type": "request", "request_id": rid, "scenario": scenario,
                               "source": source_label(self.source), "status": out.status,
                               "refused": out.refused, "retracted": out.retracted, "check": out.check,
                               "degraded": out.degraded, "model": out.model,
                               "usage_estimated": out.usage_estimated, "events": trace.events})
        return out

    def emit(self, out, trace, text):
        """Everything the user sees goes through here; the first call is the user's first token."""
        if out.t_first is None:
            out.t_first = time.perf_counter()
            trace.ev("first_token")
            out.deadline = out.give_up_total
            _reschedule(out.timer, out.give_up_total)
        out.reply += text

    # ------------------------------------------------------------ orchestration

    async def _run(self, out, trace):
        models = self.cfg["models"]
        model = models["draft"]
        daily = self.gateway.daily
        # Daily budget gone (or inside the reserve): answer instantly, never queue, never guess.
        if not daily.accepting_new_work(model):
            fb = models["draft_fallback"]
            if fb and daily.accepting_new_work(fb):
                model = fb
                out.degraded.append("daily_low:fallback_model")
                trace.ev("degrade", what="model", to=fb, why="daily budget low on draft model")
            else:
                return await self._daily_reply(out, trace, daily.reset_at(model) or None)
        est = 2000
        trace.ev("enqueued", queued=self.gate.waiting(), inflight=self.gate.inflight)
        try:
            waited = await self.gate.enter(out.rid, out.t0, out.deadline, est)
        except Shed as s:
            out.status, out.reply = "rate_limited", self.p["busy_message"]
            trace.ev("shed", reason=s.reason)
            return
        trace.ev("dequeued", waited_ms=round(waited * 1000, 1))
        t_deq = time.perf_counter()
        try:
            await self._steps(out, trace, model)
        except DailyExhausted as d:
            await self._daily_reply(out, trace, d.reset_at)
        except CallFailed as f:
            res = f.result
            out.add(res, f.retries)
            out.status = "rate_limited" if res is None or res.status == "rate_limited" else res.status
            out.reply = self.p["busy_message"]
            trace.ev("failed", reason=f.reason)
        except ToolFailed as e:
            out.status, out.reply = "error", "I couldn't search the papers just now. Please try again."
            trace.ev("failed", reason=f"tool:{e}")
        finally:
            if out.t_first is not None:
                self.gate.observe_service(out.t_first - t_deq)
            self.gate.leave()

    def _pressure(self, model):
        pc = self.cfg["pressure"]
        if pc.get("force"):
            return pc["force"]
        # Backlog = admission queue + requests stuck behind CPU-bound retrieval.
        fill, queued = self.gateway.pressure(model), self.gate.waiting() + self.retrieval_waiting
        if fill < pc["critical_at"] or queued >= pc["queue_critical"]:
            return "critical"
        if fill < pc["close_at"] or queued >= pc["queue_close"]:
            return "close"
        return "normal"

    async def _steps(self, out, trace, model):
        cfg, p, pc = self.cfg, self.p, self.cfg["pressure"]
        s = cfg["retrieval"]["settings"][out.setting]

        # 1. UNDERSTAND
        trace.ev("step_start", step="understand", mode=p["understand_mode"])
        u = await self._understand(out, trace)
        trace.ev("step_end", step="understand", cls=u["class"], query=u["query"][:200],
                 subqueries=[[q[:80], pp] for q, pp in u["subqueries"]])
        if u["class"] == "off_topic":
            return self._refuse(out, trace, "The question does not match anything in the three papers.")

        # 3a. DECIDE (pressure): what to give up before spending anything.
        k, rerank, max_tokens, model_check = s["k"], s["rerank"], cfg["models"]["draft_max_tokens"], p["check_mode"] != "heuristic"
        level = self._pressure(model)
        if level in ("close", "critical"):
            k, rerank = min(k, pc["close_k"]), rerank and pc["close_rerank"]
            out.degraded += [f"{level}:k={k}", f"{level}:rerank={rerank}"]
        if level == "critical":
            k, max_tokens = min(k, pc["critical_k"]), pc["critical_max_tokens"]
            out.degraded += [f"critical:k={k}", f"critical:max_tokens={max_tokens}"]
            if pc["critical_skip_model_check"] and model_check:
                model_check = False
                out.degraded.append("critical:model_check_skipped")
            fb = cfg["models"]["draft_fallback"]
            if pc["critical_use_fallback_model"] and fb and fb != model:
                model = fb
                out.degraded.append(f"critical:model={fb}")
        if level != "normal":
            trace.ev("degrade", level=level, k=k, rerank=rerank, max_tokens=max_tokens, model=model,
                     model_check=model_check)

        # 2. RETRIEVE (tool call) + 3b. DECIDE (loop: widen once, then refuse)
        trace.ev("step_start", step="retrieve")
        hits = await self._retrieve(out, trace, u["subqueries"], k, rerank, mode=None)
        loops = 0
        while self._weak(hits) and loops < p["max_retrieval_loops"]:
            loops += 1
            trace.ev("decide", action="widen", top=hits[0].score if hits else None, loop=loops)
            # Widen: original wording, no paper filter, more candidates, fused BM25+dense.
            hits = await self._retrieve(out, trace, [(out.question, None)], k * p["widen_k_factor"], rerank,
                                        mode="hybrid")
        trace.ev("step_end", step="retrieve", n=len(hits), top=round(hits[0].score, 3) if hits else None,
                 key=hits[0].key if hits else None)
        if self._weak(hits):
            best = f"{max(h.score for h in hits):.2f} ({hits[0].key}) < {min_score(cfg, hits[0].key)}" if hits else "no passages"
            return self._refuse(out, trace, f"Searched all three papers for \"{u['query'][:80]}\"; best match {best}.")
        out.hits = hits
        trace.ev("decide", action="answer", n_passages=len(hits))

        # 4. DRAFT
        stream = p["stream_mode"] == "stream"
        answer = await self._draft(out, trace, hits, model, max_tokens, strict_reason=None, stream=stream)

        # 5. CHECK (regenerate once with a stricter prompt, else refuse)
        ok, reason = await self._check(out, trace, answer, hits, model_check)
        if not ok and p["regenerate_on_check_fail"]:
            trace.ev("decide", action="regenerate", reason=reason)
            if stream and out.t_first is not None:
                return self._retract(out, trace, reason)
            answer = await self._draft(out, trace, hits, model, max_tokens, strict_reason=reason, stream=False)
            ok, reason = await self._check(out, trace, answer, hits, model_check)
        if not ok:
            if stream and out.t_first is not None:
                return self._retract(out, trace, reason)
            return self._refuse(out, trace, "A drafted answer could not be verified against the passages.")
        out.check = reason if model_check else f"{reason}:heuristic_only"
        self._finish(out, trace, answer, hits, already_streamed=stream)

    # ------------------------------------------------------------ steps

    async def _understand(self, out, trace):
        q = out.question
        terms = [t for t in tokenize(q) if len(t) >= 3]
        vocab = self.vocab[out.setting]
        papers = papers_named(q)
        rules = {"query": " ".join(terms) or q,
                 "class": "answerable" if any(t in vocab for t in terms) else "off_topic",
                 "papers": papers}
        u = rules
        if self.p["understand_mode"] == "model":
            msg = [{"role": "user", "content": self.prompts["understand"].format(question=q)}]
            res, retries = await self.gateway.call(self.cfg["models"]["small"], msg, self.cfg["models"]["small_max_tokens"],
                                                   lambda: out.deadline, trace, "understand",
                                                   hard_deadline=out.give_up_total)
            out.add(res, retries)
            try:
                m = json.loads(res.text[res.text.index("{"): res.text.rindex("}") + 1])
                u = {"query": str(m.get("query") or rules["query"]), "class": m.get("class", "answerable"),
                     "papers": [x for x in m.get("papers", []) if x in ("Attention", "Moshi", "DynamicChunking")]}
            except ValueError:
                trace.ev("understand_parse_failed", text=res.text[:200])
        if u["class"] == "ambiguous":
            u["class"] = "answerable"           # answer what the papers say; the draft prompt covers partial answers
        names = u["papers"][: self.p["max_subqueries"]]
        u["subqueries"] = [(u["query"], n) for n in names] if names else [(u["query"], None)]
        return u

    def _weak(self, hits):
        if len(hits) < self.p["min_hits"]:
            return True
        if max(h.score for h in hits) >= min_score(self.cfg, hits[0].key):
            return False
        if hits[0].key == "dense" and max(h.scores.get("bm25", -1e9) for h in hits) >= min_score(self.cfg, "bm25"):
            return False
        return True

    async def _retrieve(self, out, trace, subqueries, k, rerank, mode):
        rc = self.cfg["retrieval"]
        trace.ev("tool_start", tool="retrieve", k=k, rerank=rerank, mode=mode, n_queries=len(subqueries))
        t = time.perf_counter()
        self.retrieval_waiting += 1
        try:
            await self.retrieval_slots.acquire()
        finally:
            self.retrieval_waiting -= 1
        if time.perf_counter() - t > 0.001:          # queued behind other CPU-bound searches
            trace.ev("slot_wait", what="retrieval", ms=round((time.perf_counter() - t) * 1000, 1))
        try:
            r = self.fault_rng.random()
            if r < rc["fault_p_error"]:
                self.retrieval_slots.release()
                raise ToolFailed("injected_error")
            # CPU-bound search runs in a thread so it does not stall other requests' streams.
            # The slot is released when the THREAD finishes, not when we stop waiting for it:
            # a thread cannot be cancelled, and releasing early lets abandoned searches pile up
            # on the CPU (this caused a collapse under overload in an early smoke test).
            job = asyncio.ensure_future(asyncio.to_thread(
                self._tool_job, subqueries, out.setting, k, rerank, mode,
                rc["fault_delay_ms"] / 1000 + (rc["timeout_ms"] / 1000 + 1 if r < rc["fault_p_error"] + rc["fault_p_timeout"] else 0)))
            job.add_done_callback(lambda _: self.retrieval_slots.release())
            hits, search_ms = await asyncio.wait_for(asyncio.shield(job), rc["timeout_ms"] / 1000)
        except (TimeoutError, ToolFailed) as e:
            trace.ev("tool_end", tool="retrieve", ok=False, error=type(e).__name__, ms=round((time.perf_counter() - t) * 1000, 1))
            out.tool_failures += 1
            if out.tool_failures >= 2:
                raise ToolFailed("retrieval failed twice")
            return []                           # weak -> the decide loop retries once
        trace.ev("tool_end", tool="retrieve", ok=True, ms=round((time.perf_counter() - t) * 1000, 1),
                 search_ms=round(search_ms, 1), hits=[[h.chunk.chunk_id, round(h.score, 3)] for h in hits])
        return hits

    def _tool_job(self, subqueries, setting, k, rerank, mode, injected_delay_s):
        if injected_delay_s:
            time.sleep(injected_delay_s)              # injected slow tool: occupies the slot like a real one
        return self._search_all(subqueries, setting, k, rerank, mode)

    def _search_all(self, subqueries, setting, k, rerank, mode):
        per = max(1, k // len(subqueries)) if len(subqueries) > 1 else k
        lists, total = [], 0.0
        for q, paper in subqueries:
            hits, ms = self.retriever.search(q, setting, k=per, rerank=rerank, mode=mode, paper=paper)
            lists.append(hits)
            total += ms
        merged, seen = [], set()
        for group in zip(*[l + [None] * (k - len(l)) for l in lists]):   # interleave so each paper is represented
            for h in group:
                if h is not None and h.chunk.chunk_id not in seen:
                    seen.add(h.chunk.chunk_id)
                    merged.append(h)
        if len(subqueries) > 1:
            merged.sort(key=lambda h: -h.score)
        return merged[:k], total

    async def _draft(self, out, trace, hits, model, max_tokens, strict_reason, stream):
        system = (self.prompts["draft_strict_system"].format(reason=strict_reason, refusal=self.refusal)
                  if strict_reason else self.prompts["draft_system"].format(refusal=self.refusal))
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": self.prompts["draft_user"].format(
                        passages=format_passages(hits), question=out.question)}]
        on_text = (lambda piece: self.emit(out, trace, piece)) if stream else None
        trace.ev("step_start", step="draft", model=model, strict=bool(strict_reason))
        try:
            res, retries = await self.gateway.call(model, messages, max_tokens, lambda: out.deadline, trace, "draft",
                                                   on_text=on_text, hard_deadline=out.give_up_total)
        except CallFailed as f:
            fb = self.cfg["models"]["draft_fallback"]
            # Rate-limited on the main model (by the provider, or by our own limiter because the wait
            # would outlast the user): a weaker answer from the fallback model beats no answer.
            limited = f.result is None or f.result.status == "rate_limited"
            if limited and fb and fb != model and out.t_first is None:
                out.add(f.result, f.retries)
                out.degraded.append(f"rate_limited:model={fb}")
                trace.ev("degrade", what="model", to=fb, why="draft model rate limited")
                res, retries = await self.gateway.call(fb, messages, max_tokens, lambda: out.deadline, trace,
                                                       "draft_fallback", on_text=on_text,
                                                       hard_deadline=out.give_up_total)
                model = fb
            else:
                raise
        out.add(res, retries)
        out.model = model
        trace.ev("step_end", step="draft", chars=len(res.text))
        return res.text.strip()

    async def _check(self, out, trace, answer, hits, model_check):
        trace.ev("step_start", step="check", model_check=model_check)
        ok, reason = heuristic_check(answer, hits, self.refusal)
        if ok and model_check and reason != "refusal":
            msg = [{"role": "user", "content": self.prompts["check"].format(passages=format_passages(hits), answer=answer)}]
            res, retries = await self.gateway.call(self.cfg["models"]["small"], msg, 5, lambda: out.deadline, trace,
                                                   "check", hard_deadline=out.give_up_total)
            out.add(res, retries)
            verdict = res.text.strip().upper()
            ok, reason = ("UNSUPPORTED" not in verdict and "SUPPORTED" in verdict), f"model:{verdict[:20]}"
        trace.ev("step_end", step="check", ok=ok, reason=reason)
        return ok, reason

    # ------------------------------------------------------------ replies

    def _finish(self, out, trace, answer, hits, already_streamed):
        if answer.strip().rstrip(".") == self.refusal.rstrip("."):
            if not already_streamed:
                self.emit(out, trace, self.refusal)
            out.refused = True
            return
        cited = sorted({int(x) for x in CITE.findall(answer)})
        out.citations = [hits[i - 1].chunk.label() for i in cited]
        sources = "\n\nSources:\n" + "\n".join(f"[S{i}] {hits[i - 1].chunk.label()}" for i in cited)
        self.emit(out, trace, sources if already_streamed else answer + sources)

    def _refuse(self, out, trace, note):
        out.refused = True
        out.check = "refusal"
        trace.ev("decide", action="refuse", note=note)
        self.emit(out, trace, f"{self.refusal} ({note})")

    def _retract(self, out, trace, reason):
        out.refused, out.retracted, out.check = True, True, f"retracted:{reason}"
        trace.ev("decide", action="retract", reason=reason)
        self.emit(out, trace, f"\n\n[Correction: the text above could not be verified against the papers; "
                              f"please disregard it.] {self.refusal}")

    async def _daily_reply(self, out, trace, reset_at):
        """Instant, honest, zero-token reply when the day's budget is gone."""
        d = self.cfg["daily_reply"]
        out.status, out.daily_reply = "rate_limited", True
        if reset_at is not None:
            mins = max(0, int((reset_at - datetime.now(timezone.utc)).total_seconds() // 60))
            reset_line = d["reset_known"].format(reset_utc=reset_at.strftime("%H:%M"),
                                                 reset_in=f"{mins // 60}h {mins % 60}m" if mins >= 60 else f"{mins} min")
        else:
            reset_line = d["reset_unknown"]
        excerpt_intro = ""
        if d["show_excerpts"]:
            try:
                hits, _ = await asyncio.wait_for(asyncio.to_thread(
                    self.retriever.search, out.question, out.setting, k=d["excerpt_count"], rerank=False),
                    self.cfg["retrieval"]["timeout_ms"] / 1000)
            except TimeoutError:
                hits = []
            if hits and not self._weak(hits):
                excerpt_intro = d["excerpt_header"] + "".join(
                    f"\n- {h.chunk.label()}: \"{h.chunk.text[: d['excerpt_chars']].strip()}...\"" for h in hits)
        out.reply = d["text"].format(reset_line=reset_line, excerpt_intro=excerpt_intro)
        trace.ev("daily_reply", reset_at=reset_at.isoformat() if reset_at else None, excerpts=bool(excerpt_intro))

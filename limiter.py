"""Hand-written rate limiting, admission queue, daily budget and retry policy.

Pieces, from the outside in:
  Gate          bounded admission queue + max pipelines in flight + shedding
  ModelLimits   per-model token buckets (requests/min, tokens/min), 429 cooldown, header sync
  DailyBudget   requests/tokens per day; persisted to disk for the real service
  RetryPolicy   which failures to retry, backoff with jitter, Retry-After, deadline, retry budget
  Gateway       the one place a model call happens: limits -> in-flight slot -> call -> retry
"""
import asyncio
import heapq
import itertools
import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import config
from llm import estimate_prompt_tokens, parse_duration


# ------------------------------------------------------------------ token bucket

class TokenBucket:
    """capacity units, refilled continuously at per_minute/60 per second.
    The level may go negative after reconciling an underestimate: that debt delays the next caller."""

    def __init__(self, per_minute, clock=time.monotonic):
        self.clock = clock
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.level = float(per_minute)
        self.t = clock()
        self.paused_until = 0.0

    def _refill(self):
        now = self.clock()
        self.level = min(self.capacity, self.level + (now - self.t) * self.rate)
        self.t = now
        return now

    def wait_time(self, n):
        """Seconds until n units are available (0 if now)."""
        now = self._refill()
        n = min(n, self.capacity)                  # a request bigger than the bucket waits for a full bucket
        pause = max(0.0, self.paused_until - now)
        deficit = n - self.level
        return max(pause, deficit / self.rate if deficit > 0 else 0.0)

    def take(self, n):
        self._refill()
        self.level -= min(n, self.capacity)

    def adjust(self, delta):
        """Reconcile an estimate with the real usage (delta > 0 means we used more than reserved)."""
        self._refill()
        self.level = min(self.capacity, self.level - delta)

    def pause(self, seconds):
        self.paused_until = max(self.paused_until, self.clock() + seconds)

    def set_limit(self, per_minute):
        self._refill()
        self.capacity = float(per_minute)
        self.rate = per_minute / 60.0
        self.level = min(self.level, self.capacity)

    def fill(self):
        self._refill()
        return max(0.0, self.level) / self.capacity


# ------------------------------------------------------------------ daily budget

class DailyExhausted(Exception):
    def __init__(self, reset_at):
        super().__init__("daily budget exhausted")
        self.reset_at = reset_at                    # datetime (UTC) or None if unknown


class DailyBudget:
    """Counts requests/tokens per model per day. For the real service it persists to disk so that
    every script (probe, eval, load) shares one budget, like the provider does."""

    def __init__(self, cfg, source, limits, persist):
        self.cfg = cfg
        self.rpd, self.tpd = limits["rpd"], limits["tpd"]
        self.reserve = cfg["limiter"]["daily_reserve_frac"]
        self.persist = persist
        self.file = config.path(cfg["limiter"]["daily_state_file"])
        self.source = source
        self.state = {}
        if persist and self.file.exists():
            self.state = json.loads(self.file.read_text(encoding="utf-8"))

    def _day(self):
        h = self.cfg["limiter"]["daily_reset_utc_hour"]
        return (datetime.now(timezone.utc) - timedelta(hours=h)).date().isoformat()

    def _model(self, model):
        key = f"{self.source}|{model}"
        s = self.state.get(key)
        if s is None or s["day"] != self._day():
            s = {"day": self._day(), "requests": 0, "tokens": 0, "exhausted_until": None,
                 "provider_remaining_requests": None}
            self.state[key] = s
        if s["exhausted_until"] is not None and datetime.fromisoformat(s["exhausted_until"]) <= datetime.now(timezone.utc):
            s["exhausted_until"] = None
        return s

    def _save(self):
        if self.persist:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(self.state, indent=1), encoding="utf-8")

    def remaining_frac(self, model):
        s = self._model(model)
        req_left = self.rpd - s["requests"]
        if s["provider_remaining_requests"] is not None:          # the provider's count wins
            req_left = min(req_left, s["provider_remaining_requests"])
        return max(0.0, min(req_left / self.rpd, (self.tpd - s["tokens"]) / self.tpd))

    def exhausted(self, model):
        s = self._model(model)
        return s["exhausted_until"] is not None or self.remaining_frac(model) <= 0.0

    def accepting_new_work(self, model):
        """Below the reserve, new requests are refused fast instead of failing halfway."""
        return not self.exhausted(model) and self.remaining_frac(model) > self.reserve

    def record(self, model, requests, tokens):
        s = self._model(model)
        s["requests"] += requests
        s["tokens"] += tokens
        self._save()

    def observe_remaining(self, model, remaining_requests):
        if remaining_requests is not None:
            self._model(model)["provider_remaining_requests"] = remaining_requests
            self._save()

    def mark_exhausted(self, model, retry_after_s):
        s = self._model(model)
        if retry_after_s is not None:
            until = datetime.now(timezone.utc) + timedelta(seconds=retry_after_s)
        else:
            until = self.next_reset()
        s["exhausted_until"] = until.isoformat()
        self._save()

    def set_remaining_requests(self, model, n):
        """Used by the daily_exhausted scenario to start a run with a small budget."""
        s = self._model(model)
        s["requests"] = max(0, self.rpd - n)
        self._save()

    def next_reset(self):
        h = self.cfg["limiter"]["daily_reset_utc_hour"]
        now = datetime.now(timezone.utc)
        reset = now.replace(hour=h, minute=0, second=0, microsecond=0)
        return reset if reset > now else reset + timedelta(days=1)

    def reset_at(self, model):
        s = self._model(model)
        return datetime.fromisoformat(s["exhausted_until"]) if s["exhausted_until"] else None


# ------------------------------------------------------------------ per-model minute limits

class ModelLimits:
    def __init__(self, cfg, limits):
        safety = cfg["limiter"]["safety"]
        self.cfg = cfg
        self.rpm = TokenBucket(limits["rpm"] * safety)
        self.tpm = TokenBucket(limits["tpm"] * safety)
        self.assumed_tpm = limits["tpm"]
        self.safety = safety

    def wait_time(self, est_tokens):
        return max(self.rpm.wait_time(1), self.tpm.wait_time(est_tokens))

    def take(self, est_tokens):
        self.rpm.take(1)
        self.tpm.take(est_tokens)

    def cooldown(self, seconds):
        self.rpm.pause(seconds)
        self.tpm.pause(seconds)

    def pressure(self):
        return min(self.rpm.fill(), self.tpm.fill())

    def observe_headers(self, headers):
        """Sync with what the provider says. Limits can change without notice; headers are the
        only place we see it. (x-ratelimit-*-tokens is per minute; *-requests is per day on Groq.)"""
        if not self.cfg["limiter"]["adapt_to_headers"]:
            return
        lim = headers.get("x-ratelimit-limit-tokens")
        rem = headers.get("x-ratelimit-remaining-tokens")
        try:
            if lim is not None and abs(float(lim) - self.assumed_tpm) > 0.5:
                self.assumed_tpm = float(lim)
                self.tpm.set_limit(float(lim) * self.safety)
            if rem is not None:
                self.tpm._refill()
                self.tpm.level = min(self.tpm.level, float(rem) * self.safety)
        except ValueError:
            pass


# ------------------------------------------------------------------ retry policy

class RetryBudget:
    """Retries may add at most `ratio` extra traffic (plus a small floor), across all requests.
    Without this, a provider outage turns every request into max_attempts requests."""

    def __init__(self, ratio, floor):
        self.ratio, self.floor = ratio, floor
        self.first_attempts = 0
        self.retries = 0

    def allow(self):
        return self.retries < self.floor + self.ratio * self.first_attempts


class RetryPolicy:
    def __init__(self, cfg, rng):
        self.c = cfg["retry"]
        self.rng = rng
        self.budget = RetryBudget(self.c["budget_ratio"], self.c["budget_floor"])

    def backoff_s(self, attempt, retry_after_s):
        """attempt = number of the attempt that just failed (1-based)."""
        exp = min(self.c["cap_ms"], self.c["base_ms"] * 2 ** (attempt - 1)) / 1000
        wait = self.rng.uniform(0, exp) if self.c["jitter"] == "full" else exp
        if self.c["honor_retry_after"] and retry_after_s is not None:
            wait = max(wait, retry_after_s)        # never come back before the server said to
        return wait

    def decide(self, result, attempt, now, deadline):
        """Returns (retry?, backoff seconds, reason)."""
        if not result.retryable:
            return False, 0.0, f"not_retryable:{result.kind or result.status}"
        if result.kind.endswith("timeout") and not self.c["retry_on_timeout"]:
            return False, 0.0, "timeout_not_retried"
        if attempt >= self.c["max_attempts"]:
            return False, 0.0, "max_attempts"
        if not self.budget.allow():
            return False, 0.0, "retry_budget_exhausted"
        wait = self.backoff_s(attempt, result.retry_after_s)
        if now + wait + self.c["min_time_left_ms"] / 1000 > deadline:
            return False, wait, "would_pass_deadline"
        return True, wait, "retry"


# ------------------------------------------------------------------ admission queue

class Shed(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


@dataclass(order=True)
class _Entry:
    key: tuple
    rid: str = field(compare=False)
    arrival: float = field(compare=False)
    give_up_at: float = field(compare=False)
    future: asyncio.Future = field(compare=False, default=None)


class Gate:
    """Bounded queue in front of the pipeline. At most max_inflight_requests work at once.
    Discipline: fifo (oldest first), lifo (newest first: under overload, newer users are still
    waiting while older ones are about to give up), cheapest (smallest estimated tokens first)."""

    def __init__(self, cfg, clock):
        c = cfg["limiter"]
        self.max_inflight, self.queue_max = c["max_inflight_requests"], c["queue_max"]
        self.discipline, self.when_full = c["queue_discipline"], c["shed_when_full"]
        self.shed_hopeless = c["shed_hopeless"]
        self.clock = clock
        self.inflight = 0
        self.heap = []
        self.seq = itertools.count()
        self.peak = 0
        self.service_ewma = None                  # seconds from dequeue to first token, learned online

    def waiting(self):
        return sum(1 for e in self.heap if not e.future.done())

    def _key(self, arrival, est_tokens):
        n = next(self.seq)
        if self.discipline == "lifo":
            return (-arrival, n)
        if self.discipline == "cheapest":
            return (est_tokens, arrival, n)
        return (arrival, n)

    async def enter(self, rid, arrival, give_up_at, est_tokens):
        """Returns seconds spent queued. Raises Shed if turned away."""
        if self.inflight < self.max_inflight and self.waiting() == 0:
            self.inflight += 1
            return 0.0
        if self.waiting() >= self.queue_max:
            if self.when_full == "reject_new":
                raise Shed("queue_full")
            live = [e for e in self.heap if not e.future.done()]
            victim = min(live, key=lambda e: e.arrival)
            victim.future.set_exception(Shed("queue_full_evicted"))
        entry = _Entry(self._key(arrival, est_tokens), rid, arrival, give_up_at,
                       asyncio.get_running_loop().create_future())
        heapq.heappush(self.heap, entry)
        self.peak = max(self.peak, self.waiting())
        t0 = time.perf_counter()
        try:
            await entry.future                      # cancelled here if the user gives up while queued
        except asyncio.CancelledError:
            # The slot may have been granted in the same tick the user gave up: hand it back.
            if entry.future.done() and not entry.future.cancelled() and entry.future.exception() is None:
                self.leave()
            raise
        return time.perf_counter() - t0

    def leave(self):
        self.inflight -= 1
        self._dispatch()

    def observe_service(self, seconds):
        self.service_ewma = seconds if self.service_ewma is None else 0.8 * self.service_ewma + 0.2 * seconds

    def _dispatch(self):
        while self.inflight < self.max_inflight and self.heap:
            e = heapq.heappop(self.heap)
            if e.future.done():                     # user already gave up / evicted
                continue
            if (self.shed_hopeless and self.service_ewma is not None
                    and self.clock() + self.service_ewma > e.give_up_at):
                # Starting work for someone who will leave before the first token wastes quota.
                e.future.set_exception(Shed("hopeless"))
                continue
            self.inflight += 1
            e.future.set_result(None)


# ------------------------------------------------------------------ gateway

class CallFailed(Exception):
    def __init__(self, result, reason, retries=0):
        super().__init__(reason)
        self.result = result          # last CallResult, or None if our own limiter refused to send
        self.reason = reason
        self.retries = retries


class Gateway:
    """Every model call goes through here: daily check -> minute buckets -> in-flight slot ->
    stream -> reconcile tokens -> retry decision. Shared by all requests of a run."""

    def __init__(self, cfg, source, client, rng=None):
        self.cfg, self.source, self.client = cfg, source, client
        self.limits_cfg = cfg["limits"][source]
        self.models = {}
        self.daily = DailyBudget(cfg, source, self.limits_cfg, persist=(source == "real"))
        self.slots = asyncio.Semaphore(cfg["limiter"]["max_inflight_calls"])
        self.retry = RetryPolicy(cfg, rng or random.Random(cfg["run"]["seed"]))
        self.clock = asyncio.get_running_loop().time

    def limits(self, model):
        if model not in self.models:
            self.models[model] = ModelLimits(self.cfg, self.limits_cfg)
        return self.models[model]

    def pressure(self, model):
        return self.limits(model).pressure()

    async def call(self, model, messages, max_tokens, deadline, trace, step, on_text=None, hard_deadline=None):
        """Returns (CallResult, retries). Raises CallFailed, DailyExhausted, or CancelledError
        (when the user gives up; nothing is retried after that because the task is gone).
        deadline: callable -> the moment the user stops waiting (moves out after the first token).
        hard_deadline: latest moment a stream may still run (the user's total patience)."""
        lim = self.limits(model)
        est = estimate_prompt_tokens(messages) + max_tokens
        attempt, retries = 0, 0
        while True:
            if self.daily.exhausted(model):
                raise DailyExhausted(self.daily.reset_at(model) or self.daily.next_reset())
            attempt += 1
            # 1) minute limits: wait our turn, but never past the user's deadline.
            wait = lim.wait_time(est) if self.cfg["limiter"]["client_limiter"] else 0.0
            if wait > 0:
                if self.clock() + wait > deadline():
                    trace.ev("limiter_reject", step=step, model=model, wait_ms=round(wait * 1000))
                    raise CallFailed(None, "limiter_wait_exceeds_deadline", retries)
                trace.ev("limiter_wait_start", step=step, model=model, wait_ms=round(wait * 1000))
                while (wait := lim.wait_time(est)) > 0:
                    await asyncio.sleep(wait)
                trace.ev("limiter_wait_end", step=step, model=model)
            lim.take(est)
            # 2) in-flight slot
            t_slot = time.perf_counter()
            async with self.slots:
                if time.perf_counter() - t_slot > 0.001:
                    trace.ev("slot_wait", step=step, ms=round((time.perf_counter() - t_slot) * 1000, 1))
                if attempt == 1:
                    self.retry.budget.first_attempts += 1
                trace.ev("call_start", step=step, model=model, attempt=attempt)
                time_left = (hard_deadline if hard_deadline is not None else deadline()) - self.clock()
                res = await self.client.chat(model, messages, max_tokens, self.cfg["models"]["temperature"],
                                             on_text=on_text,
                                             total_s=min(self.cfg["timeouts"]["total_ms"] / 1000, max(0.1, time_left)))
            trace.ev("call_end", step=step, model=model, attempt=attempt, status=res.status, kind=res.kind,
                     http=res.http_status, first_any_ms=res.ms(res.t_first_any),
                     first_visible_ms=res.ms(res.t_first_visible), total_ms=res.ms(res.t_end),
                     tokens_in=res.tokens_in, tokens_out=res.tokens_out, est=res.usage_estimated,
                     headers=res.headers, retry_after_s=res.retry_after_s, scope=res.limit_scope,
                     error=res.error_body[:300] if res.error_body else None, t0=trace.rel(res.t_start),
                     t_first=trace.rel(res.t_first_visible), t1=trace.rel(res.t_end))
            # 3) bookkeeping: tokens actually used vs reserved; what the provider told us.
            used = res.tokens_in + res.tokens_out
            lim.tpm.adjust(used - est)
            if res.http_status is not None and res.status != "rate_limited":
                self.daily.record(model, 1, used)
            lim.observe_headers(res.headers)
            rem = res.headers.get("x-ratelimit-remaining-requests")
            self.daily.observe_remaining(model, int(float(rem)) if rem is not None else None)
            if res.status == "ok":
                return res, retries
            if res.status == "rate_limited":
                if res.limit_scope == "day":
                    self.daily.mark_exhausted(model, res.retry_after_s
                                              or parse_duration(res.headers.get("x-ratelimit-reset-requests")))
                    raise DailyExhausted(self.daily.reset_at(model))
                if self.cfg["limiter"]["cooldown_on_429"] and res.retry_after_s is not None:
                    lim.cooldown(res.retry_after_s)   # everyone waits, not just this request: no stampede
            # 4) retry?
            ok, wait, reason = self.retry.decide(res, attempt, self.clock(), deadline())
            if not ok:
                trace.ev("give_up_call", step=step, reason=reason)
                raise CallFailed(res, reason, retries)
            retries += 1
            self.retry.budget.retries += 1
            trace.ev("retry", step=step, attempt=attempt, reason=res.kind or res.status,
                     backoff_ms=round(wait * 1000), retry_after_s=res.retry_after_s)
            await asyncio.sleep(wait)
            trace.ev("backoff_end", step=step)

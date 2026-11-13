import random

import config
from limiter import RetryBudget, RetryPolicy
from llm import CallResult, parse_duration


def policy(**over):
    cfg = config.load()
    cfg["retry"].update(over)
    return RetryPolicy(cfg, random.Random(0))


def r429(retry_after=None, scope="minute"):
    return CallResult(model="m", status="rate_limited", kind="http_429", retry_after_s=retry_after, limit_scope=scope)


def test_retry_after_is_honoured():
    p = policy(jitter="full", base_ms=100, cap_ms=200)
    ok, wait, _ = p.decide(r429(retry_after=7.0), attempt=1, now=0, deadline=100)
    assert ok and wait >= 7.0


def test_retry_after_ignored_when_configured_naive():
    p = policy(jitter="none", base_ms=100, cap_ms=100, honor_retry_after=False)
    ok, wait, _ = p.decide(r429(retry_after=7.0), attempt=1, now=0, deadline=100)
    assert ok and abs(wait - 0.1) < 1e-9


def test_deadline_respected():
    ok, _, reason = policy().decide(r429(retry_after=5.0), attempt=1, now=0, deadline=3.0)
    assert not ok and reason == "would_pass_deadline"


def test_daily_limit_never_retried():
    ok, _, reason = policy().decide(r429(retry_after=1.0, scope="day"), attempt=1, now=0, deadline=100)
    assert not ok and reason.startswith("not_retryable")


def test_client_errors_not_retried():
    assert not policy().decide(CallResult(model="m", status="error", kind="http_4xx"), 1, 0, 100)[0]


def test_max_attempts():
    assert not policy(max_attempts=3).decide(CallResult(model="m", status="error", kind="http_5xx"), 3, 0, 100)[0]


def test_retry_budget_caps_retries():
    p = policy()
    p.budget = RetryBudget(ratio=0.1, floor=0)
    p.budget.first_attempts, p.budget.retries = 10, 1
    ok, _, reason = p.decide(CallResult(model="m", status="error", kind="http_5xx"), 1, 0, 100)
    assert not ok and reason == "retry_budget_exhausted"


def test_full_jitter_stays_within_exponential_cap():
    p = policy(jitter="full", base_ms=250, cap_ms=4000)
    waits = [p.backoff_s(attempt=3, retry_after_s=None) for _ in range(200)]
    assert min(waits) >= 0 and max(waits) <= 1.0     # 250 ms * 2^2 = 1000 ms
    assert len({round(w, 3) for w in waits}) > 50     # actually spread out, not synchronised


def test_naive_preset_is_one_switch():
    cfg = config.load(overrides=['retry.mode="naive"'])
    assert cfg["retry"]["jitter"] == "none" and cfg["retry"]["honor_retry_after"] is False
    assert cfg["limiter"]["cooldown_on_429"] is False


def test_groq_duration_format():
    assert abs(parse_duration("2m59.56s") - 179.56) < 1e-9
    assert parse_duration("7.66s") == 7.66
    assert parse_duration("2") == 2.0
    assert parse_duration(None) is None

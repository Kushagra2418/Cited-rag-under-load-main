"""Async streaming chat client over raw httpx, same interface for real Groq and the stand-in.

Why raw HTTP: we need status codes, rate-limit headers, Retry-After, error bodies, and the exact
moment the first streamed piece arrives. SDKs hide or retry these.
"""
import asyncio
if hasattr(asyncio, "timeout"):
    _timeout = asyncio.timeout
else:
    from async_timeout import timeout as _timeout

def _reschedule(timer, when):
    if hasattr(timer, "reschedule"):
        timer.reschedule(when)
    else:
        timer.update(when)
import json
import os
import re
import time
from dataclasses import dataclass, field

import httpx
import tiktoken

import config

_ENC = None


def estimate_tokens(text):
    """Fallback when the provider gives no usage. o200k_base is gpt-oss's tokenizer family;
    for other models it is an approximation, and rows using it are flagged usage_estimated."""
    global _ENC
    if _ENC is None:
        _ENC = tiktoken.get_encoding("o200k_base")
    return len(_ENC.encode(text, disallowed_special=()))


def estimate_prompt_tokens(messages):
    return sum(estimate_tokens(m["content"]) + 4 for m in messages) + 3


_DUR = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_duration(text):
    """Groq reset headers look like '2m59.56s' or '7.66s'. Returns seconds or None."""
    if text is None:
        return None
    text = str(text).strip()
    try:
        return float(text)
    except ValueError:
        pass
    parts = _DUR.findall(text)
    if not parts:
        return None
    mult = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(v) * mult[u] for v, u in parts)


def redact(text):
    """Error bodies can carry the organization id; keep it out of logs."""
    return re.sub(r"org_[A-Za-z0-9]+", "org_REDACTED", text or "")


@dataclass
class CallResult:
    model: str
    status: str = "error"            # ok | rate_limited | timeout | error
    kind: str = ""                   # http_429, http_5xx, http_4xx, connect, reset, malformed, ttft_timeout, total_timeout
    http_status: int | None = None
    text: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    usage_estimated: bool = False
    t_start: float = 0.0             # time.perf_counter() seconds: asyncio's clock ticks every 15.6 ms on Windows
    t_first_any: float | None = None     # first streamed delta of any kind (incl. reasoning)
    t_first_visible: float | None = None # first non-empty content delta
    t_end: float = 0.0
    headers: dict = field(default_factory=dict)
    retry_after_s: float | None = None
    limit_scope: str | None = None   # "minute" | "day" (parsed from a 429 body)
    error_body: str | None = None
    reasoning_chars: int = 0

    @property
    def retryable(self):
        if self.status == "rate_limited":
            return self.limit_scope != "day"      # retrying a daily limit only burns time
        return self.kind in ("http_5xx", "connect", "reset", "malformed", "ttft_timeout", "total_timeout")

    def ms(self, t):
        return None if t is None else round((t - self.t_start) * 1000, 1)


class LLMClient:
    def __init__(self, cfg, source, api_key=None):
        self.cfg, self.source = cfg, source
        t = cfg["timeouts"]
        if source == "real":
            config.load_env()
            key = (api_key or "").strip() or os.environ.get(cfg["real"]["api_key_env"])
            if not key:
                raise SystemExit("API key is not set. Enter your API key in the sidebar or set GROQ_API_KEY in .env.")
            base_url = cfg["real"]["base_url"]
        else:
            key = "standin"
            base_url = f"http://{cfg['standin']['host']}:{cfg['standin']['port']}/openai/v1"
        # read=None: the stream deadline is enforced by our own TTFT/total timers, not httpx.
        self.http = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(connect=t["connect_ms"] / 1000, read=None, write=10.0, pool=t["connect_ms"] / 1000),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        self.send_stream_options = source != "real" or cfg["real"]["send_stream_options"]

    async def close(self):
        await self.http.aclose()

    async def list_models(self):
        r = await self.http.get("/models")
        return r.status_code, r.json() if r.status_code == 200 else redact(r.text)

    def _body(self, model, messages, max_tokens, temperature):
        body = {"model": model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": True}
        if self.send_stream_options:
            body["stream_options"] = {"include_usage": True}
        body.update(self.cfg.get("model_params", {}).get(model, {}))
        return body

    async def chat(self, model, messages, max_tokens, temperature=0.0, on_text=None,
                   ttft_s=None, total_s=None):
        """Stream one completion. Never raises for HTTP/network problems: the outcome is in the
        returned CallResult. Raises CancelledError if the caller (the user) gives up."""
        t = self.cfg["timeouts"]
        ttft_s = t["ttft_ms"] / 1000 if ttft_s is None else ttft_s
        total_s = t["total_ms"] / 1000 if total_s is None else total_s
        loop = asyncio.get_running_loop()
        res = CallResult(model=model, t_start=time.perf_counter())
        loop_start = loop.time()          # deadlines use the loop clock; measurements use perf_counter
        usage = None
        try:
            # One timer, first armed for time-to-first-token, then moved out to the total deadline.
            async with _timeout(min(ttft_s, total_s)) as timer:
                async with self.http.stream("POST", "/chat/completions",
                                            json=self._body(model, messages, max_tokens, temperature)) as resp:
                    res.http_status = resp.status_code
                    res.headers = {k.lower(): v for k, v in resp.headers.items()
                                   if k.lower().startswith("x-ratelimit") or k.lower() in ("retry-after", "x-request-id")}
                    if resp.status_code != 200:
                        await self._fail_http(res, resp)
                        return res
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            res.status, res.kind, res.error_body = "error", "malformed", redact(payload[:300])
                            return res
                        if "error" in chunk:
                            res.status, res.kind, res.error_body = "error", "stream_error", redact(json.dumps(chunk)[:1000])
                            return res
                        usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""
                            content = delta.get("content") or ""
                            if (reasoning or content) and res.t_first_any is None:
                                res.t_first_any = time.perf_counter()
                                _reschedule(timer, loop_start + total_s)
                            res.reasoning_chars += len(reasoning)
                            if content:
                                if res.t_first_visible is None:
                                    res.t_first_visible = time.perf_counter()
                                res.text += content
                                if on_text is not None:
                                    on_text(content)
            res.status = "ok"
        except (TimeoutError, asyncio.TimeoutError):
            res.status = "timeout"
            res.kind = "ttft_timeout" if res.t_first_any is None else "total_timeout"
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as e:
            res.status, res.kind, res.error_body = "error", "connect", type(e).__name__
        except (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError) as e:
            res.status, res.kind, res.error_body = "error", "reset", type(e).__name__
        finally:
            res.t_end = time.perf_counter()
            self._fill_usage(res, usage, messages)
        return res

    async def _fail_http(self, res, resp):
        body = redact((await resp.aread()).decode("utf-8", errors="replace")[:2000])
        res.error_body = body
        code = resp.status_code
        if code == 429:
            res.status, res.kind = "rate_limited", "http_429"
            res.retry_after_s = parse_duration(resp.headers.get("retry-after"))
            msg = body.lower()
            if "per day" in msg or "(rpd)" in msg or "(tpd)" in msg:
                res.limit_scope = "day"
            elif "per minute" in msg or "(rpm)" in msg or "(tpm)" in msg:
                res.limit_scope = "minute"
            if res.retry_after_s is None:       # fall back to "Please try again in 1.5s" in the body
                m = re.search(r"try again in ([0-9hms.]+)", body)
                res.retry_after_s = parse_duration(m.group(1)) if m else None
        elif code >= 500 or code == 498:
            res.status, res.kind = "error", "http_5xx"
        else:
            res.status, res.kind = "error", "http_4xx"

    @staticmethod
    def _fill_usage(res, usage, messages):
        if res.status in ("rate_limited",) or res.kind in ("http_5xx", "http_4xx", "connect"):
            return                              # nothing was processed; 5xx are not charged (Groq errors page)
        if usage:
            res.tokens_in = int(usage.get("prompt_tokens") or 0)
            res.tokens_out = int(usage.get("completion_tokens") or 0)
        else:
            # Stream cut short or provider sent no usage: estimate, and say so.
            res.usage_estimated = True
            res.tokens_in = estimate_prompt_tokens(messages)
            res.tokens_out = estimate_tokens(res.text) if res.text else 0

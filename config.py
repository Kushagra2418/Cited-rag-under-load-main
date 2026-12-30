"""Loads config.toml once. Supports `--set a.b=value` overrides for quick experiments."""
import copy
import os
import sys
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Windows consoles default to cp1252; paper text has math symbols that would crash print().
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def _parse_value(text):
    # Reuse the TOML parser so "--set x=0" gives int 0, "true" gives bool, etc.
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def apply_override(cfg, dotted):
    key, _, raw = dotted.partition("=")
    parts = key.strip().split(".")
    node = cfg
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = _parse_value(raw.strip())


def load(path=None, overrides=()):
    path = Path(path) if path is not None else ROOT / "config.toml"
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for o in overrides:
        apply_override(cfg, o)
    if cfg["retry"]["mode"] == "naive":
        # Naive mode is a full preset so the comparison is one switch, not many edits.
        naive = cfg["retry"]["naive"]
        limiter_keys = ("cooldown_on_429", "adapt_to_headers", "client_limiter")
        cfg["retry"].update({k: v for k, v in naive.items() if k not in limiter_keys + ("ttft_timeout_ms",)})
        cfg["limiter"].update({k: naive[k] for k in limiter_keys})
        cfg["timeouts"]["ttft_ms"] = naive["ttft_timeout_ms"]
    return cfg


def path(cfg_value):
    """Resolve a config path relative to the project folder."""
    p = Path(cfg_value)
    return p if p.is_absolute() else ROOT / p


def load_env():
    """Read .env into the process environment. The key is never printed."""
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def snapshot(cfg):
    """A copy safe to store in logs (contains no secrets: the key is never in cfg)."""
    return copy.deepcopy(cfg)

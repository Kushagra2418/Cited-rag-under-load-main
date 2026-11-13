"""Final validation before submitting. Exit code 1 if anything required is missing.

  python check_submission.py
"""
import re
import subprocess
import sys

import pandas as pd

import config
from logger import COLUMNS, GRADES, SOURCES, STATUSES

ROOT = config.ROOT
KEY = re.compile(r"gsk_[A-Za-z0-9]{20,}")
SKIP_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache"}
REQUIRED_SCENARIOS = {"steady", "burst", "sustained_overload", "limit_halved", "daily_exhausted"}

fails = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        fails.append(msg)


def main():
    cfg = config.load()
    path = config.path(cfg["run"]["results_csv"])
    check(path.exists(), "results.csv exists")
    if path.exists():
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        check(list(df.columns) == COLUMNS, f"columns exactly {COLUMNS}")
        check((df["request_id"] != "").all(), "no empty request_id")
        check(df["request_id"].is_unique, "request_ids unique")
        check(df["status"].isin(STATUSES).all(), "status values allowed")
        check(df["source"].isin(SOURCES).all(), "source values allowed")
        check(df["answer_grade"].isin(GRADES).all(), "answer_grade values allowed")
        check(df["start_time"].str.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$").all(), "start_time ISO 8601 UTC ms")
        for col in ("first_token_ms", "total_ms", "retries", "tokens_in", "tokens_out"):
            vals = df[col][df[col] != ""]
            check(pd.to_numeric(vals, errors="coerce").notna().all(), f"{col} numeric")
        ok_rows = df[df["status"] == "ok"]
        check((ok_rows["first_token_ms"] != "").all(), "every ok row has first_token_ms")
        check((df[df["status"] != "ok"]["first_token_ms"] == "").all(), "non-ok rows leave first_token_ms empty (convention)")
        scen = set(df["scenario"])
        missing = REQUIRED_SCENARIOS - scen
        check(not missing, f"load scenarios present (missing: {sorted(missing) or 'none'})")
        check(set(df["source"]) == SOURCES, "both sources (real, stand-in) present")
        graded = df[(df["scenario"] == "eval") & (df["answer_grade"] != "")]
        check(len(graded["request_id"]) >= 15, f">= 15 graded answers per setting overall ({len(graded)} graded rows)")
        n_settings = df[df["scenario"] == "eval"]["retrieval_setting"].nunique()
        check(n_settings >= 3, f">= 3 retrieval settings evaluated ({n_settings})")
        per_setting = graded.groupby("retrieval_setting").size()
        check((per_setting >= 15).all() if len(per_setting) else False, f">= 15 graded questions in every setting {dict(per_setting)}")

    leaks = []
    for p in ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in p.parts) or not p.is_file() or p.suffix in (".pdf", ".npy"):
            continue
        if p.name == ".env":
            continue
        try:
            if KEY.search(p.read_text(encoding="utf-8", errors="ignore")):
                leaks.append(str(p.relative_to(ROOT)))
        except OSError:
            pass
    check(not leaks, f"no API key pattern (gsk_...) in any file {leaks}")
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8") if (ROOT / ".gitignore").exists() else ""
    check(".env" in gi.split(), ".gitignore excludes .env")
    check((ROOT / ".env.example").exists(), ".env.example present")
    check((ROOT / "data" / "standin_params.json").exists(), "stand-in calibrated from real data (data/standin_params.json)")
    for name in ("WRITEUP.md", "DECISIONS.md", "README.md", "questions.json"):
        check((ROOT / name).exists(), f"{name} present")

    r = subprocess.run([sys.executable, str(ROOT / "analyze.py"), "--verify"], capture_output=True, text=True)
    print(r.stdout.strip())
    check(r.returncode == 0, "every table number reproducible from results.csv (analyze.py --verify)" +
          (f": {r.stderr.strip().splitlines()[-1]}" if r.returncode and r.stderr.strip() else ""))

    print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECK(S) FAILED'}")
    print("REMINDER: before zipping, delete .env from the folder you send (check_submission does not read it).")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()

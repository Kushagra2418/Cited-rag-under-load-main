"""Semi-automatic grading of an eval run. The script PROPOSES a grade; you confirm or override it.
Only after grading are the eval rows appended to results.csv (code-generated, never hand-edited).

  python grade.py <eval_run_id>                 # interactive: Enter = accept, or c / w / rc / rw
  python grade.py <eval_run_id> --accept-proposed   # non-interactive (recorded as confirmed_by=auto)

Grades: correct (right AND cited from the right paper), wrong, refused_correctly, refused_wrongly.
A request that did not finish (status != ok) gets no grade but still counts as a question asked.
"""
import argparse
import json

import config
from logger import Writer

SHORT = {"c": "correct", "w": "wrong", "rc": "refused_correctly", "rw": "refused_wrongly"}


def norm(text):
    return text.lower().replace(",", "").replace("‑", "-")


def propose(rec):
    q, row = rec["question"], rec["row"]
    if row["status"] != "ok":
        return "", f"not graded: status={row['status']}"
    if q["must_refuse"]:
        return ("refused_correctly", "refused as expected") if rec["refused"] else ("wrong", "answered a question the papers do not answer")
    if rec["refused"]:
        return "refused_wrongly", "refused, but the papers answer this"
    missing = [k for k in q["expected_keywords"] if norm(k) not in norm(rec["reply"])]
    gold = [g for g in q["gold_paper"].split(";") if g]
    cited_papers = {c.split(" ", 1)[0].lstrip("[") for c in rec["citations"]}
    no_gold_cite = [g for g in gold if g not in cited_papers]
    if missing or no_gold_cite:
        return "wrong", f"missing keywords {missing} / gold paper not cited {no_gold_cite}"
    return "correct", "all expected keywords present and gold paper cited"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_id")
    ap.add_argument("--accept-proposed", action="store_true")
    ap.add_argument("--results", default=None)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = config.load(overrides=a.set)
    d = config.path(cfg["eval"]["out_dir"]) / a.run_id
    done = d / "graded.jsonl"
    if done.exists():
        raise SystemExit(f"{a.run_id} is already graded ({done}). Rows are in results.csv.")
    recs = [json.loads(l) for l in open(d / "answers.jsonl", encoding="utf-8")]
    writer = Writer(cfg, a.results)
    graded = []
    for rec in recs:
        q = rec["question"]
        grade, why = propose(rec)
        final, by = grade, "auto"
        if not a.accept_proposed and rec["row"]["status"] == "ok":
            print("\n" + "=" * 100)
            print(f"{q['id']} [{q['type']}] must_refuse={q['must_refuse']}\nQ: {q['question']}\nEXPECTED: {q['expected_answer']} "
                  f"({q['gold_paper']} {q['gold_section_or_page']})\n--- reply ---\n{rec['reply']}\n--- retrieved ---")
            for i, h in enumerate(rec["retrieved"], 1):
                print(f"  [S{i}] {h['label']} {h['key']}={h['score']}")
            ans = input(f"PROPOSED: {grade} ({why})  [Enter=accept | c/w/rc/rw]: ").strip().lower()
            if ans:
                final, by = SHORT.get(ans, ans), "human_override"
            else:
                by = "human_accepted"
            assert final in SHORT.values(), final
        graded.append({"request_id": rec["row"]["request_id"], "qid": q["id"], "proposed": grade, "final": final,
                       "why": why, "confirmed_by": by})
        writer.row(**{**rec["row"], "answer_grade": final})
    with open(done, "w", encoding="utf-8") as f:
        for g in graded:
            f.write(json.dumps(g) + "\n")
    counts = {}
    for g in graded:
        counts[g["final"] or "ungraded"] = counts.get(g["final"] or "ungraded", 0) + 1
    print(f"\n{len(graded)} rows appended to results.csv: {counts}\ngrades -> {done}")


if __name__ == "__main__":
    main()

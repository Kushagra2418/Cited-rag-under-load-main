import csv

import pytest

import config
from logger import COLUMNS, Writer


def row(**over):
    r = dict(request_id="x-1", scenario="steady", source="stand-in", start_time="2026-11-11T10:00:00.000Z",
             first_token_ms=12.5, total_ms=40.0, status="ok", retries=0, tokens_in=10, tokens_out=5,
             retrieval_setting="c400_k4_bm25", answer_grade="")
    r.update(over)
    return r


def test_header_and_order(tmp_path):
    w = Writer(config.load(), tmp_path / "r.csv", tmp_path / "t.jsonl")
    w.row(**row())
    w.row(**row(request_id="x-2", status="timeout", first_token_ms=None))
    lines = list(csv.reader(open(tmp_path / "r.csv", encoding="utf-8")))
    assert lines[0] == COLUMNS
    assert lines[2][COLUMNS.index("first_token_ms")] == ""        # None -> empty, never "None"


@pytest.mark.parametrize("bad", [dict(status="failed"), dict(source="mock"), dict(answer_grade="ok")])
def test_rejects_values_outside_the_spec(tmp_path, bad):
    w = Writer(config.load(), tmp_path / "r.csv", tmp_path / "t.jsonl")
    with pytest.raises(AssertionError):
        w.row(**row(**bad))


def test_missing_column_rejected(tmp_path):
    w = Writer(config.load(), tmp_path / "r.csv", tmp_path / "t.jsonl")
    r = row()
    del r["retries"]
    with pytest.raises(ValueError):
        w.row(**r)

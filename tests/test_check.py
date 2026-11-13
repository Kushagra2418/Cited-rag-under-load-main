from types import SimpleNamespace

from pipeline import heuristic_check

R = "The papers don't say."


def hits(*texts):
    return [SimpleNamespace(chunk=SimpleNamespace(text=t)) for t in texts]


def test_refusal_passes():
    assert heuristic_check(R, hits("x"), R) == (True, "refusal")


def test_uncited_answer_fails():
    assert heuristic_check("It uses 8 heads.", hits("h = 8"), R)[0] is False


def test_invalid_citation_fails():
    assert heuristic_check("It uses 8 heads [S3].", hits("h = 8"), R) == (False, "invalid_citation")


def test_number_must_come_from_cited_passage():
    assert heuristic_check("It uses 16 heads [S1].", hits("we employ h = 8 heads"), R)[0] is False
    assert heuristic_check("It uses 8 heads [S1].", hits("we employ h = 8 heads"), R) == (True, "ok")


def test_thousands_separator_normalised():
    assert heuristic_check("Trained for 300,000 steps [S1].", hits("trained for 300,000 steps"), R)[0]

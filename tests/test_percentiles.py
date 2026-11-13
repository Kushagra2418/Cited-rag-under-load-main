import pandas as pd

from analyze import pcts


def test_linear_percentiles_match_hand_computation():
    # Sorted 10,20,30,40,50 (n=5). Linear method: rank = p/100 * (n-1).
    # p50: rank 2 -> 30.  p95: rank 3.8 -> 40 + 0.8*10 = 48.  p99: rank 3.96 -> 49.6 -> "50" at 0 dp.
    s = pd.Series([50, 10, 40, 20, 30])
    assert pcts(s, (50, 95, 99)) == "30 / 48 / 50 (N=5) (p99≈max)"


def test_empty_is_not_measured():
    assert pcts(pd.Series([], dtype=float), (50, 95)) == "not measured"


def test_nans_are_ignored():
    assert pcts(pd.Series([1.0, None, 3.0]), (50,)) == "2 (N=2)"

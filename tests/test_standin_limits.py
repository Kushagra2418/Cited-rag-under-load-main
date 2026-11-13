"""The stand-in's minute limits should recover like the real service did in the probes:
30 RPM -> 2.0 s retry-after, recovered 2.2 s after the first 429;
7000 input tokens/min with Used 5592 + Requested 2797 -> 'try again in 11.9057s', recovered 12.7 s.
A sliding 60 s window (mode 'window') would not."""
import pytest

import standin_server as ss

NOW = 1_000_000.0


@pytest.fixture
def server():
    ss.S.clear()
    ss.S.update(sc={"limit_refill": "continuous"},
                limits={"rpm": 30, "tpm": 7000, "rpd": 1000, "tpd": 200000}, models={})
    yield ss
    ss.S.clear()


def _try(model, need, now):
    st = ss._model_state(model)
    hit = ss._limit_check(model, st, need, now)
    if hit is None:
        ss._admit(st, need, now)
    return hit


def test_rpm_burst_then_refills_one_slot_per_two_seconds(server):
    for _ in range(30):
        assert _try("m", 23, NOW) is None
    hit = _try("m", 23, NOW + 1.1)
    assert hit is not None and hit[0].startswith("requests per minute")
    assert hit[2] == 30 and hit[3] in (29, 30)      # real body said: Limit 30, Used 30
    assert 0.8 < hit[4] < 2.1                       # about one 2 s slot, minus the 1.1 s already elapsed
    assert _try("m", 23, NOW + 2.3) is None         # real service: next request succeeded 2.2 s after the 429


def test_input_token_limit_matches_the_real_429(server):
    assert _try("m", 2796, NOW) is None
    assert _try("m", 2796, NOW) is None
    hit = _try("m", 2797, NOW)
    assert hit is not None and hit[1] == "tokens"
    assert hit[2] == 7000 and hit[3] == 5592        # real body: Limit 7000, Used 5592, Requested 2797
    assert hit[4] == pytest.approx(11.9057, abs=0.01)   # real body: "try again in 11.905714285s"
    assert _try("m", 2797, NOW + 12.0) is None      # real service recovered 12.7 s after the first 429


def test_window_mode_keeps_a_burst_blocked_for_almost_a_minute(server):
    ss.S["sc"]["limit_refill"] = "window"
    for _ in range(30):
        assert _try("m", 23, NOW) is None
    hit = _try("m", 23, NOW + 1.1)
    assert hit is not None and hit[4] > 55          # why the sliding window was replaced


def test_unused_reservation_is_given_back(server):
    st = ss._model_state("m")
    assert _try("m", 2807, NOW) is None             # prompt 2797 + max_tokens 10
    ss._refund(st, 2807 - 2797 - 5, NOW)            # only 5 tokens were produced
    assert ss._used_tok(st, NOW) == pytest.approx(2802, abs=1)
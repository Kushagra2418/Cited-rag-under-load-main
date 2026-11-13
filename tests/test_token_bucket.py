from limiter import TokenBucket


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_starts_full_and_allows_a_burst():
    c = Clock()
    b = TokenBucket(60, clock=c)                     # 60/min = 1/s
    assert b.wait_time(60) == 0
    b.take(60)
    assert abs(b.wait_time(1) - 1.0) < 1e-9


def test_refills_continuously_and_caps_at_capacity():
    c = Clock()
    b = TokenBucket(60, clock=c)
    b.take(60)
    c.t = 30
    assert abs(b.fill() - 0.5) < 1e-9
    c.t = 1000
    assert b.fill() == 1.0


def test_request_larger_than_bucket_waits_for_full_bucket_not_forever():
    c = Clock()
    b = TokenBucket(60, clock=c)
    b.take(60)
    assert abs(b.wait_time(500) - 60.0) < 1e-9


def test_pause_blocks_even_when_full():
    c = Clock()
    b = TokenBucket(60, clock=c)
    b.pause(5)
    assert abs(b.wait_time(1) - 5) < 1e-9


def test_reconcile_underestimate_creates_debt():
    c = Clock()
    b = TokenBucket(60, clock=c)
    b.take(60)
    b.adjust(+30)                                     # used 30 more than reserved
    assert abs(b.wait_time(1) - 31.0) < 1e-9


def test_set_limit_halves_rate():
    c = Clock()
    b = TokenBucket(60, clock=c)
    b.set_limit(30)
    b.take(30)
    assert abs(b.wait_time(1) - 2.0) < 1e-9

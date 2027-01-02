from coach.utils import rate_limiter
from coach.utils.rate_limiter import RateLimiter


class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def patch_clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(rate_limiter.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(rate_limiter.time, "sleep", clock.sleep)
    return clock


class TestRateLimiter:
    def test_first_call_does_not_wait(self, monkeypatch):
        clock = patch_clock(monkeypatch)
        RateLimiter(15).wait()
        assert clock.sleeps == []

    def test_waits_the_gap_between_calls(self, monkeypatch):
        clock = patch_clock(monkeypatch)
        limiter = RateLimiter(15)  # one call every 4 seconds
        limiter.wait()
        limiter.wait()
        assert clock.sleeps == [4.0]

    def test_only_sleeps_for_the_time_left(self, monkeypatch):
        clock = patch_clock(monkeypatch)
        limiter = RateLimiter(15)
        limiter.wait()
        clock.now += 3  # the API call itself took 3 seconds
        limiter.wait()
        assert clock.sleeps == [1.0]

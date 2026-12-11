"""Per-user request limits (holoagent/api/limits.py) and resource bounds on
tool calls (holoagent/orchestrator/limits.py)."""

import threading
import time

import pytest

from holoagent.api.limits import LimitExceeded, RequestLimiter
from holoagent.orchestrator.limits import DEFAULT_MAX_WORK, ResourceLimits


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# --- RequestLimiter --------------------------------------------------------

def test_one_user_cannot_run_two_queries_at_once_but_another_user_can():
    lim = RequestLimiter(max_concurrent_per_user=1, max_concurrent_total=4, max_per_minute=100)
    with lim.slot("alice"):
        with pytest.raises(LimitExceeded, match="already have a query running"):
            with lim.slot("alice"):
                pass
        with lim.slot("bob"):  # someone else is unaffected
            pass
    with lim.slot("alice"):  # released on exit
        pass


def test_total_concurrency_cap_applies_across_users():
    lim = RequestLimiter(max_concurrent_per_user=1, max_concurrent_total=2, max_per_minute=100)
    with lim.slot("a"), lim.slot("b"):
        with pytest.raises(LimitExceeded, match="capacity") as exc:
            with lim.slot("c"):
                pass
        assert exc.value.retry_after > 0


def test_rate_window_slides_and_a_rejected_request_costs_nothing():
    clock = Clock()
    lim = RequestLimiter(max_concurrent_per_user=5, max_concurrent_total=50, max_per_minute=2, clock=clock)
    for _ in range(2):
        with lim.slot("a"):
            pass
    with pytest.raises(LimitExceeded, match="last minute") as exc:
        with lim.slot("a"):
            pass
    assert 1 <= exc.value.retry_after <= 61

    for _ in range(20):  # hammering while limited must not extend the penalty
        with pytest.raises(LimitExceeded):
            with lim.slot("a"):
                pass
    clock.t += 61
    with lim.slot("a"):
        pass


def test_a_slot_is_released_when_the_query_raises():
    lim = RequestLimiter(max_concurrent_per_user=1, max_concurrent_total=1, max_per_minute=100)
    with pytest.raises(RuntimeError):
        with lim.slot("a"):
            raise RuntimeError("model fell over")
    with lim.slot("a"):
        pass


def test_the_total_cap_holds_under_real_thread_contention():
    lim = RequestLimiter(max_concurrent_per_user=100, max_concurrent_total=3, max_per_minute=10_000)
    lock, state = threading.Lock(), {"now": 0, "peak": 0, "rejected": 0}

    def worker(i):
        try:
            with lim.slot(f"u{i}"):
                with lock:
                    state["now"] += 1
                    state["peak"] = max(state["peak"], state["now"])
                time.sleep(0.02)
                with lock:
                    state["now"] -= 1
        except LimitExceeded:
            with lock:
                state["rejected"] += 1

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(40)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert state["peak"] <= 3
    assert state["rejected"] > 0  # the cap actually bit


# --- ResourceLimits --------------------------------------------------------

SCHEMA = {"properties": {"n_x": {"default": 64}, "n_iters": {"default": 800}}}


def test_ordinary_calls_pass_and_oversized_ones_are_named():
    lim = ResourceLimits()
    assert lim.violations({"n_x": 128, "n_iters": 400}, SCHEMA) == []
    assert lim.violations({"n_x": 1024, "n_iters": 800}, SCHEMA) == []  # one paper-scale run is allowed
    bad = lim.violations({"n_x": 100_000, "n_iters": 5000, "n_starts": 500}, SCHEMA)
    assert any(v.startswith("n_x=") for v in bad)
    assert any(v.startswith("n_iters=") for v in bad)
    assert any(v.startswith("n_starts=") for v in bad)


def test_a_long_sweep_is_refused_even_when_each_run_is_small():
    lim = ResourceLimits()
    assert any("sweep_values" in v for v in lim.violations({"n_x": 32, "n_iters": 10, "sweep_values": list(range(500))}, SCHEMA))


def test_the_work_estimate_multiplies_grid_iterations_and_sweep_runs():
    lim = ResourceLimits()
    each = {"n_x": 1024, "n_iters": 800}
    assert lim.violations({**each, "sweep_values": [1, 2]}, SCHEMA) == []  # 1.6M <= 2M
    over = lim.violations({**each, "sweep_values": [1, 2, 3, 4]}, SCHEMA)  # 3.3M
    assert any("estimated work" in v for v in over)


def test_leaving_an_argument_out_cannot_dodge_the_limit():
    """n_iters omitted -> the tool's own schema default is what would actually run."""
    tight = ResourceLimits(max_work=50_000)
    assert any("estimated work" in v for v in tight.violations({"n_x": 128}, SCHEMA))  # 128 * 800 default


def test_booleans_and_non_numbers_are_ignored_not_crashed_on():
    assert ResourceLimits().violations({"n_x": True, "n_iters": "lots", "sweep_values": "abc"}, SCHEMA) == []


def test_limits_can_be_tightened_from_the_environment(monkeypatch):
    monkeypatch.setenv("HOLOAGENT_RESOURCE_LIMITS", '{"scalar_caps": {"n_x": 256}, "max_work": 100000}')
    lim = ResourceLimits.from_env()
    assert lim.scalar_caps["n_x"] == 256 and lim.scalar_caps["n_iters"] == 1000  # others keep defaults
    assert lim.max_work == 100000
    monkeypatch.delenv("HOLOAGENT_RESOURCE_LIMITS")
    assert ResourceLimits.from_env().max_work == DEFAULT_MAX_WORK


def test_a_malformed_limits_setting_fails_loudly_instead_of_meaning_no_limits(monkeypatch):
    monkeypatch.setenv("HOLOAGENT_RESOURCE_LIMITS", "{not json")
    with pytest.raises(ValueError):
        ResourceLimits.from_env()

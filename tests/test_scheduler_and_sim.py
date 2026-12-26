"""Scheduler behavior, simulator accounting and trace handling."""

import math
from pathlib import Path

import numpy as np
import pytest

from edgeinfer_kv.hardware import PLATFORMS, StepWork
from edgeinfer_kv.scheduler import ContinuousBatcher, Request, Scheduler, StaticBatcher
from edgeinfer_kv.simulator import SimulationResult, simulate
from edgeinfer_kv.traces import Trace, load_csv, load_trace, synthetic_trace, trace_filename

PLATFORM = PLATFORMS["l4"]
BLOCKS = PLATFORM.num_blocks(16)
POLICIES = ("static", "unpadded", "reserved", "paged", "shared")
PREFIX = 100


def continuous(
    blocks: int = BLOCKS, reserve: int | None = None, prefix: int = 0
) -> ContinuousBatcher:
    return ContinuousBatcher(blocks, 16, 32, 16384, 0.01, reserve, prefix)


def make(policy: str) -> Scheduler:
    if policy in ("static", "unpadded"):
        return StaticBatcher(BLOCKS * 16, 32, padded=policy == "static")
    if policy == "reserved":
        return continuous(reserve=1000)
    return continuous(prefix=PREFIX if policy == "shared" else 0)


def trace(count: int = 200, rate: float = 1.0) -> Trace:
    base = synthetic_trace("code", count, seed=7).window(0, count, rate)
    # Every prompt starts with room for the shared prefix used by one of the policies.
    return Trace("code", base.source, "", base.arrivals, base.prompts + PREFIX, base.outputs)


def run(policy: str, rate: float = 1.0) -> SimulationResult:
    return simulate(trace(rate=rate), make(policy), PLATFORM)


@pytest.mark.parametrize("policy", POLICIES)
def test_token_conservation_and_causality(policy: str) -> None:
    source = trace()
    result = simulate(source, make(policy), PLATFORM)
    assert len(result.requests) == len(source)
    assert sum(r.generated for r in result.requests) == source.outputs.sum()
    for request in result.requests:
        assert request.generated == request.output
        assert request.arrival < request.first_token <= request.finish


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("rate", [0.2, 5.0, math.inf])
def test_littles_law(policy: str, rate: float) -> None:
    """The event loop's integral of N(t) equals the sum of independently timed sojourns."""
    metrics = run(policy, rate).metrics()
    assert metrics["littles_law_l"] > 0
    assert metrics["littles_law_rel_error"] < 1e-9


def test_policy_ordering_under_load() -> None:
    results = {
        policy: run(policy, math.inf).metrics() for policy in ("static", "reserved", "paged")
    }
    throughput = [results[p]["throughput_tok_s"] for p in ("static", "reserved", "paged")]
    assert throughput == sorted(throughput)
    assert results["paged"]["ttft_mean_s"] < results["static"]["ttft_mean_s"]
    assert results["paged"]["kv_utilization"] > 0.95 > results["reserved"]["kv_utilization"]


def test_policies_agree_for_a_single_request() -> None:
    """Without concurrency there is nothing to schedule, so all timings must coincide."""
    single = Trace("code", "synthetic", "", np.zeros(1), np.array([500]), np.array([20]))
    times = [simulate(single, make(p), PLATFORM).makespan for p in POLICIES]
    assert times[1:] == pytest.approx([times[0]] * (len(times) - 1), rel=1e-12)
    expected = 0.0
    for step in range(20):
        work = StepWork()
        work.add(cached=500 + step - 1 if step else 0, new=1 if step else 500)
        expected += PLATFORM.step_time(work)
    assert times[0] == pytest.approx(expected, rel=1e-12)


def test_static_batch_holds_slots_until_the_longest_member_finishes() -> None:
    scheduler = StaticBatcher(capacity_tokens=1000, max_batch=2)
    for rid, output in enumerate((2, 5, 1)):
        scheduler.submit(Request(rid, 0.0, 10, output))
    for step in range(5):
        scheduler.plan()
        assert len(scheduler.batch) == 2
        assert scheduler.memory()[1] == 2 * 14
        scheduler.commit(float(step + 1))
    assert scheduler.batch == []
    assert [r.rid for r in scheduler.waiting] == [2]


def test_unpadded_static_charges_only_real_tokens() -> None:
    """One request of 10+1 tokens batched with one of 4+3: padding costs 6 prompt tokens."""
    work = {}
    for padded in (True, False):
        scheduler = StaticBatcher(1000, 2, padded)
        scheduler.submit(Request(0, 0.0, 10, 1))
        scheduler.submit(Request(1, 0.0, 4, 3))
        steps = []
        while scheduler.has_work():
            steps.append(scheduler.plan().new_tokens)
            scheduler.commit(float(len(steps)))
        work[padded] = steps
    assert work[True] == [20, 2, 2]
    assert work[False] == [14, 1, 1]


def test_preemption_recomputes_and_completes() -> None:
    """Two requests that fit alone but not together force the later one out."""
    scheduler = continuous(blocks=20)
    demand = Trace("code", "synthetic", "", np.zeros(2), np.array([100, 100]), np.array([150, 150]))
    result = simulate(demand, scheduler, PLATFORM)
    first, second = result.requests
    assert first.preemptions == 0 < second.preemptions
    assert first.finish < second.finish
    assert second.generated == 150
    assert scheduler.allocator.used_blocks == 0
    scheduler.allocator.check_invariants()


def test_allocator_is_clean_after_shared_prefix_run() -> None:
    scheduler = continuous(prefix=PREFIX)
    simulate(trace(), scheduler, PLATFORM)
    scheduler.allocator.check_invariants()
    assert scheduler.allocator.used_blocks == math.ceil(PREFIX / 16)
    assert scheduler.allocator.cow_copies >= 200


def test_prefix_sharing_reduces_work_and_memory() -> None:
    source = trace(rate=0.5)
    private, shared = continuous(), continuous(prefix=PREFIX)
    slow = simulate(source, private, PLATFORM).metrics()
    fast = simulate(source, shared, PLATFORM).metrics()
    assert fast["ttft_mean_s"] < slow["ttft_mean_s"]
    assert shared.peak_blocks <= private.peak_blocks


def test_oversized_requests_are_rejected() -> None:
    too_long = Request(0, 0.0, 16 * BLOCKS, 2)
    for policy in POLICIES:
        with pytest.raises(ValueError, match="exceeds KV capacity"):
            make(policy).submit(too_long)
    with pytest.raises(ValueError, match="output reservation"):
        continuous(reserve=10).submit(Request(0, 0.0, 5, 11))
    with pytest.raises(ValueError, match="shared prefix"):
        continuous(prefix=PREFIX).submit(Request(0, 0.0, PREFIX, 2))


def test_window_rescales_rate_and_preserves_burstiness() -> None:
    base = synthetic_trace("conv", 500, seed=1)
    window = base.window(100, 200, rate=2.0)
    gaps, original = np.diff(window.arrivals), np.diff(base.arrivals[100:300])
    assert 1 / gaps.mean() == pytest.approx(2.0)
    assert gaps.std() / gaps.mean() == pytest.approx(original.std() / original.mean())
    assert not base.window(0, 10, math.inf).arrivals.any()
    with pytest.raises(ValueError, match="out of range"):
        base.window(450, 100, 1.0)


def test_csv_parsing_and_validation(tmp_path: Path) -> None:
    path = tmp_path / trace_filename("code")
    header = "TIMESTAMP,ContextTokens,GeneratedTokens\n"
    rows = ["2023-11-16 18:17:03.9799600,4808,10\n", "2023-11-16 18:17:04.0319600,3180,8\n"]
    path.write_text(header + "".join(rows))
    parsed = load_csv(path, "code")
    assert parsed.source == "custom"
    assert parsed.arrivals.tolist() == pytest.approx([0.0, 0.052])
    assert parsed.prompts.tolist() == [4808, 3180]
    path.write_text(header + rows[1] + rows[0])
    with pytest.raises(ValueError, match="unordered"):
        load_csv(path, "code")
    path.write_text("a,b,c\n")
    with pytest.raises(ValueError, match="header"):
        load_csv(path, "code")


def test_missing_trace_is_never_replaced_silently(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download_azure_traces"):
        load_trace(tmp_path, "code")
    substitute = load_trace(tmp_path, "code", allow_synthetic=True)
    assert substitute.source == "synthetic"
    assert substitute.sha256 == ""

"""Discrete-event engine that replays a trace against a scheduler and a platform."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from edgeinfer_kv.hardware import Platform
from edgeinfer_kv.scheduler import Request, Scheduler
from edgeinfer_kv.traces import Trace


@dataclass(frozen=True)
class SimulationResult:
    requests: list[Request]
    makespan: float
    busy_time: float
    iterations: int
    integral_in_system: float  # integral of N(t) dt, accumulated by the event loop
    integral_stored: float  # integral of occupied KV slots
    integral_claimed: float  # integral of claimed KV slots
    integral_batch: float  # integral of running batch size
    capacity_tokens: int

    def metrics(self) -> dict[str, float]:
        """Latency, throughput and memory metrics. Times are modeled seconds."""
        arrival = np.array([r.arrival for r in self.requests])
        first = np.array([r.first_token for r in self.requests])
        finish = np.array([r.finish for r in self.requests])
        output = np.array([r.output for r in self.requests])
        ttft = first - arrival
        sojourn = finish - arrival
        multi = output > 1
        tpot = (finish - first)[multi] / (output - 1)[multi]
        # Little's law, L = lambda W. L comes from the event loop, lambda and W from requests.
        mean_in_system = self.integral_in_system / self.makespan
        lambda_w = len(self.requests) / self.makespan * float(sojourn.mean())
        return {
            "throughput_tok_s": float(output.sum()) / self.makespan,
            "throughput_req_s": len(self.requests) / self.makespan,
            "ttft_mean_s": float(ttft.mean()),
            "ttft_p50_s": float(np.percentile(ttft, 50)),
            "ttft_p99_s": float(np.percentile(ttft, 99)),
            "tpot_mean_s": float(tpot.mean()),
            "tpot_p99_s": float(np.percentile(tpot, 99)),
            "latency_mean_s": float(sojourn.mean()),
            "normalized_latency_s_tok": float((sojourn / output).mean()),
            "kv_utilization": self.integral_stored / self.integral_claimed,
            "kv_occupancy": self.integral_claimed / (self.capacity_tokens * self.busy_time),
            "mean_batch": self.integral_batch / self.busy_time,
            "device_busy": self.busy_time / self.makespan,
            "preemptions": float(sum(r.preemptions for r in self.requests)),
            "iterations": float(self.iterations),
            "littles_law_l": mean_in_system,
            "littles_law_lambda_w": lambda_w,
            "littles_law_rel_error": abs(mean_in_system - lambda_w) / lambda_w,
        }


def simulate(trace: Trace, scheduler: Scheduler, platform: Platform) -> SimulationResult:
    """Run every request of `trace` to completion.

    Iterations are atomic: a request arriving during one is seen by the scheduler at its end,
    while the integral of N(t) counts it from its arrival instant.
    """
    requests = [
        Request(i, float(a), int(p), int(g))
        for i, (a, p, g) in enumerate(
            zip(trace.arrivals, trace.prompts, trace.outputs, strict=True)
        )
    ]
    now = 0.0
    index = 0
    iterations = 0
    busy = in_system = stored = claimed = batch = 0.0
    while index < len(requests) or scheduler.has_work():
        while index < len(requests) and requests[index].arrival <= now:
            scheduler.submit(requests[index])
            index += 1
        if not scheduler.has_work():
            now = requests[index].arrival
            continue
        present = scheduler.in_system()
        duration = platform.step_time(scheduler.plan())
        end = now + duration
        in_system += present * duration
        later = index
        while later < len(requests) and requests[later].arrival < end:
            in_system += end - requests[later].arrival
            later += 1
        used, taken = scheduler.memory()
        stored += used * duration
        claimed += taken * duration
        batch += scheduler.batch_size() * duration
        busy += duration
        iterations += 1
        now = end
        scheduler.commit(now)
    return SimulationResult(
        requests=requests,
        makespan=now - requests[0].arrival,
        busy_time=busy,
        iterations=iterations,
        integral_in_system=in_system,
        integral_stored=stored,
        integral_claimed=claimed,
        integral_batch=batch,
        capacity_tokens=scheduler.capacity_tokens,
    )

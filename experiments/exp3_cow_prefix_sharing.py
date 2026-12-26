"""Experiment 3: copy-on-write sharing of a system prompt.

The Azure traces hold token counts, not text, so shared prefixes cannot be observed in them.
A system prompt of fixed length is therefore prepended to every Conversation request.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

from common import (
    BLOCK_SIZE,
    BLUE,
    FIGURES_DIR,
    MAX_BATCH,
    MAX_PREFILL_TOKENS,
    RESULTS_DIR,
    SEED,
    VERMILLION,
    WATERMARK,
    WINDOW_REQUESTS,
    WINDOWS,
    official_trace,
    paired_ratio,
    parallel_map,
    provenance,
    save_figure,
    save_json,
    subplots,
    summarize,
    windows,
)

from edgeinfer_kv.hardware import PLATFORMS
from edgeinfer_kv.paged_allocator import PagedAllocator
from edgeinfer_kv.scheduler import ContinuousBatcher
from edgeinfer_kv.simulator import simulate
from edgeinfer_kv.traces import Trace

PREFIXES = (250, 500, 1000, 2000)
CONCURRENCY = (1, 2, 4, 8, 16, 32, 64)
MEMORY_PREFIX = 1000
RATES = {"edge": 0.3, "l4": 0.75}


class Job(NamedTuple):
    platform: str
    shared: bool
    prefix: int
    trace: Trace


def closed_form(prefix: int, private: list[int], block: int) -> tuple[int, int]:
    """Blocks needed without and with sharing (THEORY.md, Section 3)."""
    separate = sum(-(-(prefix + u) // block) for u in private)
    shared = -(-prefix // block) + separate - len(private) * (prefix // block)
    return separate, shared


def memory_sweep(prefix: int) -> dict[str, Any]:
    """Run both layouts through the allocator and check them against the closed form."""
    trace = official_trace("conv")
    lengths = (trace.prompts + trace.outputs - 1).tolist()
    sweep: dict[str, Any] = {}
    for count in CONCURRENCY:
        private = lengths[:count]
        separate, shared = closed_form(prefix, private, BLOCK_SIZE)
        baseline = PagedAllocator(separate, BLOCK_SIZE)
        sharing = PagedAllocator(separate + 1 + prefix // BLOCK_SIZE, BLOCK_SIZE)
        sharing.create("prefix")
        sharing.append("prefix", prefix)
        for i, tokens in enumerate(private):
            baseline.create(i)
            baseline.append(i, prefix + tokens)
            sharing.fork("prefix", i)
            sharing.append(i, tokens)
        baseline.check_invariants()
        sharing.check_invariants()
        if (baseline.used_blocks, sharing.used_blocks) != (separate, shared):
            raise AssertionError("live allocator disagrees with the closed form")
        sweep[str(count)] = {
            "blocks_unshared": separate,
            "blocks_shared": shared,
            "saving_fraction": 1 - shared / separate,
            "cow_copies": sharing.cow_copies,
        }
    return sweep


def run_job(job: Job) -> dict[str, float]:
    platform = PLATFORMS[job.platform]
    trace = replace(job.trace, prompts=job.trace.prompts + job.prefix)
    scheduler = ContinuousBatcher(
        platform.num_blocks(BLOCK_SIZE),
        BLOCK_SIZE,
        MAX_BATCH,
        MAX_PREFILL_TOKENS,
        WATERMARK,
        shared_prefix=job.prefix if job.shared else 0,
    )
    metrics = simulate(trace, scheduler, platform).metrics()
    metrics["cow_copies"] = float(scheduler.allocator.cow_copies)
    metrics["peak_blocks"] = float(scheduler.peak_blocks)
    return metrics


def latency_sweep() -> tuple[dict[str, Any], float]:
    trace = official_trace("conv")
    keys = [
        (p, prefix, point, shared)
        for p in PLATFORMS
        for prefix in PREFIXES
        for point in ("online", "offline")
        for shared in (False, True)
    ]
    jobs = [
        Job(p, shared, prefix, window)
        for p, prefix, point, shared in keys
        for window in windows(trace, RATES[p] if point == "online" else math.inf)
    ]
    metrics = parallel_map(run_job, jobs)
    cells = {key: metrics[i * WINDOWS : (i + 1) * WINDOWS] for i, key in enumerate(keys)}
    report: dict[str, Any] = {}
    for p in PLATFORMS:
        for prefix in PREFIXES:
            entry: dict[str, Any] = {}
            for point in ("online", "offline"):
                off, on = cells[p, prefix, point, False], cells[p, prefix, point, True]
                entry[point] = {
                    "unshared": {m: summarize([w[m] for w in off]) for m in KEPT},
                    "shared": {m: summarize([w[m] for w in on]) for m in KEPT},
                    "shared_over_unshared": {
                        m: paired_ratio([w[m] for w in on], [w[m] for w in off])
                        for m in ("throughput_tok_s", "ttft_mean_s", "tpot_mean_s")
                    },
                }
            report.setdefault(p, {})[str(prefix)] = entry
    return report, max(m["littles_law_rel_error"] for m in metrics)


KEPT = (
    "throughput_tok_s",
    "ttft_mean_s",
    "ttft_p99_s",
    "tpot_mean_s",
    "mean_batch",
    "preemptions",
    "cow_copies",
    "peak_blocks",
)


def plot(results: dict[str, Any], directory: Path) -> None:
    figure, (left, right) = subplots(2, 7.0, 2.4)
    sweep = results["memory"][str(MEMORY_PREFIX)]
    layouts = (
        ("blocks_unshared", "Private copies", VERMILLION, "s"),
        ("blocks_shared", "Copy-on-write sharing", BLUE, "o"),
    )
    for key, label, color, marker in layouts:
        counts = [sweep[str(n)][key] for n in CONCURRENCY]
        left.plot(CONCURRENCY, counts, color=color, marker=marker, label=label)
    left.set_xlim(0, 70)
    left.set_ylim(bottom=0)
    left.set(xlabel="Concurrent sequences", ylabel="Physical KV blocks")
    left.set_title(f"(a) Memory, {MEMORY_PREFIX}-token system prompt")
    left.legend(loc="upper left")
    for (p, platform), color, marker in zip(
        PLATFORMS.items(), (VERMILLION, BLUE), "so", strict=True
    ):
        ratios = [
            results["latency"][p][str(s)]["offline"]["shared_over_unshared"]["throughput_tok_s"]
            for s in PREFIXES
        ]
        means = [r["mean"] for r in ratios]
        errors = [[r["mean"] - r["lo"] for r in ratios], [r["hi"] - r["mean"] for r in ratios]]
        right.errorbar(
            PREFIXES,
            means,
            yerr=errors,
            color=color,
            marker=marker,
            capsize=2,
            label=platform.hardware.name,
        )
    right.set_xlim(0, 2150)
    right.set_ylim(bottom=1)
    right.set(xlabel="System prompt length (tokens)", ylabel="Throughput ratio")
    right.set_title("(b) Offline throughput, sharing vs. private")
    right.legend(loc="upper left")
    save_figure(figure, "fig4_prefix_sharing", directory)


def run(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR) -> None:
    latency, error = latency_sweep()
    results = {
        "config": {
            "seed": SEED,
            "windows": WINDOWS,
            "requests_per_window": WINDOW_REQUESTS,
            "block_size": BLOCK_SIZE,
            "max_batch": MAX_BATCH,
            "prefix_tokens": PREFIXES,
            "concurrency": CONCURRENCY,
            "rates_req_s": RATES,
        },
        "provenance": provenance(),
        "memory": {str(prefix): memory_sweep(prefix) for prefix in PREFIXES},
        "latency": latency,
        "littles_law": {"max_rel_error": error},
    }
    saved = save_json("exp3", results, results_dir)
    plot(saved, figures_dir)


if __name__ == "__main__":
    run()

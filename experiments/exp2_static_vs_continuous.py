"""Experiment 2: static vs. continuous batching on the Azure traces, two platforms."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from common import (
    BLOCK_SIZE,
    BLUE,
    FIGURES_DIR,
    GREEN,
    MAX_BATCH,
    MAX_PREFILL_TOKENS,
    RESULTS_DIR,
    SEED,
    VERMILLION,
    WATERMARK,
    WINDOW_REQUESTS,
    WINDOWS,
    WORKLOAD_LABELS,
    WORKLOADS,
    official_trace,
    paired_ratio,
    parallel_map,
    platform_config,
    provenance,
    save_figure,
    save_json,
    subplots,
    summarize,
    windows,
)

from edgeinfer_kv.hardware import (
    EDGE_8GB,
    LLAMA_3_1_8B_FP16,
    LLAMA_3_2_3B_INT8,
    PLATFORMS,
    Platform,
    StepWork,
)
from edgeinfer_kv.scheduler import ContinuousBatcher, Scheduler, StaticBatcher
from edgeinfer_kv.simulator import simulate
from edgeinfer_kv.traces import Trace

POLICIES = ("static", "reserved", "paged")
LABELS = {
    "static": "Static",
    "reserved": "Continuous, contiguous reservation",
    "paged": "Continuous, paged",
}
STYLES = {"static": (VERMILLION, "s"), "reserved": (GREEN, "^"), "paged": (BLUE, "o")}
RATES = {
    "edge": {"code": (0.05, 0.1, 0.15, 0.2, 0.3), "conv": (0.1, 0.2, 0.3, 0.4, 0.5)},
    "l4": {"code": (0.2, 0.4, 0.6, 0.8, 1.0), "conv": (0.25, 0.5, 0.75, 1.0, 1.25)},
}
OFFLINE = math.inf
COMPUTE_EFFICIENCIES = (0.25, 0.5, 0.75)
MEMORY_EFFICIENCIES = (0.6, 0.8, 0.95)
RESERVATIONS = (2048, 4096, 8192)

# INT4 generation rates (tokens/s, MLC runtime) published by NVIDIA for the Jetson Orin Nano 8GB
# before and after its "Super" update, with the published memory bandwidth of each (bytes/s).
PUBLISHED_DECODE = {
    "orin_nano": (68e9, {"llama_3b": 27.7, "llama_8b": 14.0}),
    "orin_nano_super": (102e9, {"llama_3b": 43.07, "llama_8b": 19.14}),
}


class Job(NamedTuple):
    platform: Platform
    policy: str  # "static", "unpadded", "paged", "reserved" or "reserved:<output tokens>"
    trace: Trace
    max_output: int


def make_scheduler(job: Job) -> Scheduler:
    blocks = job.platform.num_blocks(BLOCK_SIZE)
    if job.policy in ("static", "unpadded"):
        return StaticBatcher(blocks * BLOCK_SIZE, MAX_BATCH, padded=job.policy == "static")
    policy, _, size = job.policy.partition(":")
    reserve = int(size or job.max_output) if policy == "reserved" else None
    return ContinuousBatcher(
        blocks, BLOCK_SIZE, MAX_BATCH, MAX_PREFILL_TOKENS, WATERMARK, reserve_output=reserve
    )


def run_job(job: Job) -> dict[str, float]:
    return simulate(job.trace, make_scheduler(job), job.platform).metrics()


def run_grid(cells: Sequence[tuple[Platform, str, str, float]]) -> list[list[dict[str, float]]]:
    """Per-window metrics for each (platform, workload, policy, rate) cell."""
    traces = {name: official_trace(name) for name in WORKLOADS}
    jobs = [
        Job(platform, policy, window, int(np.max(traces[workload].outputs)))
        for platform, workload, policy, rate in cells
        for window in windows(traces[workload], rate)
    ]
    metrics = parallel_map(run_job, jobs)
    return [metrics[i : i + WINDOWS] for i in range(0, len(metrics), WINDOWS)]


def column(cell: list[dict[str, float]], metric: str) -> list[float]:
    return [window[metric] for window in cell]


def rate_key(rate: float) -> str:
    return "offline" if math.isinf(rate) else f"{rate:g}"


def compare(
    by_policy: dict[str, list[dict[str, float]]], numerator: str, denominator: str
) -> dict[str, dict[str, float]]:
    metrics = ("throughput_tok_s", "ttft_mean_s", "tpot_mean_s", "normalized_latency_s_tok")
    return {
        m: paired_ratio(column(by_policy[numerator], m), column(by_policy[denominator], m))
        for m in metrics
    }


def main_grid() -> dict[str, Any]:
    keys = [
        (p, w, rate, policy)
        for p in PLATFORMS
        for w in WORKLOADS
        for rate in (*RATES[p][w], OFFLINE)
        for policy in POLICIES
    ]
    grid = run_grid([(PLATFORMS[p], w, policy, rate) for p, w, rate, policy in keys])
    cells = dict(zip(keys, grid, strict=True))
    sweep: dict[str, Any] = {}
    comparison: dict[str, Any] = {}
    for p in PLATFORMS:
        for w in WORKLOADS:
            rates = (*RATES[p][w], OFFLINE)
            sweep.setdefault(p, {})[w] = {
                rate_key(rate): {
                    policy: {
                        metric: summarize(column(cells[p, w, rate, policy], metric))
                        for metric in cells[p, w, rate, policy][0]
                        if not metric.startswith("littles_law")
                    }
                    for policy in POLICIES
                }
                for rate in rates
            }
            points = {"lowest": RATES[p][w][0], "middle": RATES[p][w][2], "offline": OFFLINE}
            comparison.setdefault(p, {})[w] = {
                point: {
                    "rate": rate_key(rate),
                    "paged_over_static": compare(
                        {k: cells[p, w, rate, k] for k in POLICIES}, "paged", "static"
                    ),
                    "reserved_over_static": compare(
                        {k: cells[p, w, rate, k] for k in POLICIES}, "reserved", "static"
                    ),
                    "paged_over_reserved": compare(
                        {k: cells[p, w, rate, k] for k in POLICIES}, "paged", "reserved"
                    ),
                }
                for point, rate in points.items()
            }
    errors = [window["littles_law_rel_error"] for cell in grid for window in cell]
    return {
        "sweep": sweep,
        "comparison": comparison,
        "littles_law": {"max_rel_error": max(errors), "simulations": len(errors)},
    }


def sensitivity() -> dict[str, Any]:
    """Offline throughput gain of paged continuous over static under other efficiencies."""
    keys = [
        (p, w, ec, em)
        for p in PLATFORMS
        for w in WORKLOADS
        for ec in COMPUTE_EFFICIENCIES
        for em in MEMORY_EFFICIENCIES
    ]
    cells = []
    for p, w, ec, em in keys:
        base = PLATFORMS[p]
        hardware = replace(base.hardware, compute_efficiency=ec, memory_efficiency=em)
        for policy in ("paged", "static"):
            cells.append((replace(base, hardware=hardware), w, policy, OFFLINE))
    grid = run_grid(cells)
    ratios: dict[str, Any] = {}
    for i, (p, w, ec, em) in enumerate(keys):
        paged, static = (column(cell, "throughput_tok_s") for cell in grid[2 * i : 2 * i + 2])
        entry = ratios.setdefault(p, {}).setdefault(w, {})
        entry[f"compute={ec:g},memory={em:g}"] = paired_ratio(paged, static)["mean"]
    for p in PLATFORMS:
        for w in WORKLOADS:
            values = list(ratios[p][w].values())
            ratios[p][w].update(min=min(values), max=max(values))
    return ratios


def baseline_dependence() -> dict[str, Any]:
    """How the offline gain, and its split, depend on the choice of baseline."""
    reserved = ("reserved", *(f"reserved:{size}" for size in RESERVATIONS))
    policies = ("static", "unpadded", "paged", *reserved)
    keys = [(p, w) for p in PLATFORMS for w in WORKLOADS]
    grid = run_grid([(PLATFORMS[p], w, policy, OFFLINE) for p, w in keys for policy in policies])
    report: dict[str, Any] = {}
    for i, (p, w) in enumerate(keys):
        cells = grid[i * len(policies) : (i + 1) * len(policies)]
        rate = {k: column(c, "throughput_tok_s") for k, c in zip(policies, cells, strict=True)}
        report.setdefault(p, {})[w] = {
            "unpadded_over_static": paired_ratio(rate["unpadded"], rate["static"]),
            "paged_over_unpadded": paired_ratio(rate["paged"], rate["unpadded"]),
            "reservation": {
                policy.partition(":")[2] or "trace_max": {
                    "reserved_over_static": paired_ratio(rate[policy], rate["static"]),
                    "paged_over_reserved": paired_ratio(rate["paged"], rate[policy]),
                }
                for policy in reserved
            },
        }
    return report


def published_check() -> dict[str, Any]:
    """Compare modeled decoding with published INT4 rates.

    The efficiency factors are the defaults and are not adjusted. The batch size and
    context length behind the published rates are not known. One sequence is assumed and its KV
    reads are left out, which makes the modeled rate slightly higher.
    """
    models = {
        "llama_3b": replace(LLAMA_3_2_3B_INT8, weight_bytes_per_param=0.5),
        "llama_8b": replace(LLAMA_3_1_8B_FP16, weight_bytes_per_param=0.5),
    }
    work = StepWork()
    work.add(cached=0, new=1)
    report: dict[str, Any] = {}
    for device, (bandwidth, published) in PUBLISHED_DECODE.items():
        hardware = replace(EDGE_8GB, bandwidth=bandwidth)
        for name, measured in published.items():
            modeled = 1 / Platform(hardware, models[name]).step_time(work)
            report.setdefault(device, {})[name] = {
                "published_tok_s": measured,
                "modeled_tok_s": modeled,
                "relative_error": modeled / measured - 1,
            }
    errors = [entry["relative_error"] for d in report.values() for entry in d.values()]
    report["max_abs_relative_error"] = max(abs(e) for e in errors)
    return report


def plot_reservation(results: dict[str, Any], directory: Path) -> None:
    figure, axes = subplots(2, 7.0, 2.5, share_y=True)
    panels = (
        ("reserved_over_static", "(a) Reserved over static"),
        ("paged_over_reserved", "(b) Paged over reserved"),
    )
    colors = {"edge": VERMILLION, "l4": BLUE}
    markers = {"code": ("s", "--"), "conv": ("o", "-")}
    for ax, (ratio, title) in zip(axes, panels, strict=True):
        for p in PLATFORMS:
            for w in WORKLOADS:
                entry = results["baselines"][p][w]["reservation"]
                sizes = [results["config"]["max_output"][w], *RESERVATIONS]
                keys = ["trace_max", *map(str, RESERVATIONS)]
                marker, line = markers[w]
                ax.plot(
                    sizes,
                    [entry[k][ratio]["mean"] for k in keys],
                    color=colors[p],
                    marker=marker,
                    linestyle=line,
                    label=f"{PLATFORMS[p].hardware.name}, {WORKLOAD_LABELS[w]}",
                )
        ax.set_xscale("log", base=2)
        ax.set_xticks([1024, *RESERVATIONS], ["1024", *map(str, RESERVATIONS)])
        ax.set_ylim(0, 5)
        ax.set_xlabel("Output tokens reserved per request")
        ax.set_title(title)
    axes[0].set_ylabel("Offline throughput ratio")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=4)
    save_figure(figure, "fig5_reservation", directory)


def plot_load(results: dict[str, Any], directory: Path) -> None:
    figure, axes = subplots(4, 7.2, 2.15, share_y=True)
    panels = [(p, w) for p in PLATFORMS for w in WORKLOADS]
    for letter, ax, (p, w) in zip("abcd", axes, panels, strict=True):
        rates = RATES[p][w]
        for policy in POLICIES:
            points = [
                results["sweep"][p][w][rate_key(r)][policy]["normalized_latency_s_tok"]
                for r in rates
            ]
            color, marker = STYLES[policy]
            ax.plot(
                rates,
                [q["mean"] for q in points],
                color=color,
                marker=marker,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=LABELS[policy],
            )
        ax.set_yscale("log")
        ax.set_xlim(left=0)
        ax.set_title(f"({letter}) {PLATFORMS[p].hardware.name}, {w.capitalize()}")
        ax.set_xlabel("Arrival rate (req/s)")
    axes[0].set_ylabel("Normalized latency\n(modeled s/token)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3)
    save_figure(figure, "fig2_latency_vs_rate", directory)


def plot_offline(results: dict[str, Any], directory: Path) -> None:
    figure, axes = subplots(2, 7.6, 2.5)
    panels = [(p, w) for p in PLATFORMS for w in WORKLOADS]
    names = [f"{PLATFORMS[p].hardware.name}\n{WORKLOAD_LABELS[w]}" for p, w in panels]
    metrics = (
        (
            "throughput_tok_s",
            1,
            "Output tokens per modeled second",
            "(a) Offline throughput",
            ".3g",
        ),
        ("kv_utilization", 100, "Claimed KV slots in use (%)", "(b) KV memory utilization", ".1f"),
    )
    for ax, (metric, factor, label, title, spec) in zip(axes, metrics, strict=True):
        for k, policy in enumerate(POLICIES):
            stats = [results["sweep"][p][w]["offline"][policy][metric] for p, w in panels]
            means = [factor * s["mean"] for s in stats]
            bars = ax.bar(
                np.arange(len(panels)) + (k - 1) * 0.27,
                means,
                0.25,
                yerr=[factor * s["ci95"] for s in stats],
                error_kw={"elinewidth": 0.8, "ecolor": "#555555", "capsize": 1.5},
                color=STYLES[policy][0],
                label=LABELS[policy],
            )
            ax.bar_label(bars, [f"{m:{spec}}" for m in means], fontsize=5.8, padding=1)
        ax.set_xticks(range(len(panels)), names)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(label)
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3)
    save_figure(figure, "fig3_offline_throughput", directory)


def run(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR) -> None:
    results = {
        "config": {
            "seed": SEED,
            "windows": WINDOWS,
            "requests_per_window": WINDOW_REQUESTS,
            "block_size": BLOCK_SIZE,
            "max_batch": MAX_BATCH,
            "max_prefill_tokens": MAX_PREFILL_TOKENS,
            "watermark": WATERMARK,
            "rates_req_s": RATES,
            "compute_efficiencies": COMPUTE_EFFICIENCIES,
            "memory_efficiencies": MEMORY_EFFICIENCIES,
            "reservations": RESERVATIONS,
            "max_output": {w: int(np.max(official_trace(w).outputs)) for w in WORKLOADS},
            "platforms": platform_config(),
        },
        "provenance": provenance(),
        **main_grid(),
        "sensitivity": sensitivity(),
        "baselines": baseline_dependence(),
        "published_check": published_check(),
    }
    saved = save_json("exp2", results, results_dir)
    plot_load(saved, figures_dir)
    plot_offline(saved, figures_dir)
    plot_reservation(saved, figures_dir)


if __name__ == "__main__":
    run()

"""Experiment 1: numerical PagedAttention check and block-size fragmentation sweep."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from common import (
    BLOCK_SIZE,
    BLUE,
    FIGURES_DIR,
    INK,
    RESULTS_DIR,
    SEED,
    VERMILLION,
    WORKLOAD_LABELS,
    WORKLOADS,
    official_trace,
    parallel_map,
    provenance,
    save_figure,
    save_json,
    subplots,
)

from edgeinfer_kv.paged_allocator import PagedAllocator
from edgeinfer_kv.paged_attention import PagedKVStore, contiguous_attention

HEADS, HEAD_DIM = 8, 64
KV_HEADS = (8, 2, 1)
LENGTHS = (1, 17, 64, 255, 1024, 4096)
ATTENTION_BLOCKS = (1, 7, 16, 64)
TRIALS = 5
BLOCK_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
REPLAYED = 500
TOLERANCE = {"float32": 1e-6, "float64": 1e-12}


def attention_trial(
    rng: np.random.Generator, dtype: str, kv_heads: int, length: int, block: int
) -> float:
    """Largest absolute error for one random sequence and for a copy-on-write fork of it.

    Two sequences are written in interleaved random chunks so that their physical blocks are
    scattered. The first is then forked and both copies are extended with different tokens.
    """
    shape = (length, kv_heads, HEAD_DIM)
    keys, values = (rng.standard_normal(shape).astype(dtype) for _ in range(2))
    noise = rng.standard_normal(shape).astype(dtype)
    store = PagedKVStore(4 * (length // block + 4), block, kv_heads, HEAD_DIM, dtype)
    for name in ("target", "noise"):
        store.allocator.create(name)
    done = 0
    while done < length:
        chunk = int(rng.integers(1, max(2, length // 4) + 1))
        store.append("target", keys[done : done + chunk], values[done : done + chunk])
        store.append("noise", noise[done : done + chunk], noise[done : done + chunk])
        done += chunk
    store.allocator.fork("target", "fork")
    query = rng.standard_normal((HEADS, HEAD_DIM)).astype(dtype)
    error = 0.0
    for name in ("fork", "target"):
        extra = rng.standard_normal((2, 3, kv_heads, HEAD_DIM)).astype(dtype)
        store.append(name, extra[0], extra[1])
        full_keys = np.concatenate([keys, extra[0]])
        full_values = np.concatenate([values, extra[1]])
        reference = contiguous_attention(query, full_keys, full_values)
        error = max(error, float(np.abs(store.attend(name, query) - reference).max()))
    store.allocator.check_invariants()
    return error


def worst_error(case: tuple[str, int]) -> float:
    """Largest error over GQA layouts, block sizes and trials, with a stream per case."""
    dtype, length = case
    rng = np.random.default_rng([SEED, list(TOLERANCE).index(dtype), length])
    return max(
        attention_trial(rng, dtype, kv_heads, length, block)
        for kv_heads in KV_HEADS
        for block in ATTENTION_BLOCKS
        for _ in range(TRIALS)
    )


def verify_attention() -> dict[str, Any]:
    report: dict[str, Any] = {}
    cases = [(dtype, length) for dtype in TOLERANCE for length in LENGTHS]
    errors = dict(zip(cases, parallel_map(worst_error, cases, chunk=1), strict=True))
    for dtype, tolerance in TOLERANCE.items():
        by_length = {str(length): errors[dtype, length] for length in LENGTHS}
        worst = max(by_length.values())
        report[dtype] = {
            "max_abs_error_by_length": by_length,
            "max_abs_error": worst,
            "tolerance": tolerance,
            "passed": worst < tolerance,
        }
    # Each trial compares the original and its fork.
    combinations = len(KV_HEADS) * len(ATTENTION_BLOCKS) * len(LENGTHS) * TRIALS
    report["comparisons_per_dtype"] = 2 * combinations
    return report


def fragmentation(name: str) -> dict[str, Any]:
    """Internal fragmentation of final sequence lengths, in closed form and by live replay."""
    trace = official_trace(name)
    lengths = trace.prompts + trace.outputs - 1
    sweep: dict[str, Any] = {}
    for block in BLOCK_SIZES:
        blocks = -(-lengths // block)
        waste = blocks * block - lengths
        allocator = PagedAllocator(int(blocks[:REPLAYED].sum()), block)
        for i, length in enumerate(lengths[:REPLAYED].tolist()):
            allocator.create(i)
            allocator.append(i, length)
        expected = int(blocks[:REPLAYED].sum())
        if allocator.used_blocks != expected:
            raise AssertionError("live allocator disagrees with the closed form")
        predicted = (block - 1) / 2
        sweep[str(block)] = {
            "waste_fraction": float(waste.sum() / (blocks * block).sum()),
            "predicted_waste_fraction": predicted / (float(lengths.mean()) + predicted),
            "mean_waste_tokens": float(waste.mean()),
            "max_waste_tokens": int(waste.max()),
            "mean_table_entries": float(blocks.mean()),
        }
    reserved = trace.prompts + np.max(trace.outputs) - 1
    return {
        "requests": len(trace),
        "mean_length": float(lengths.mean()),
        "mean_prompt": float(trace.prompts.mean()),
        "mean_output": float(trace.outputs.mean()),
        "max_output": int(np.max(trace.outputs)),
        "contiguous_reservation_waste_fraction": 1 - float(lengths.sum()) / float(reserved.sum()),
        "sweep": sweep,
    }


def plot(results: dict[str, Any], directory: Path) -> None:
    figure, (left, right) = subplots(2, 7.0, 2.4)
    colors = {"code": BLUE, "conv": VERMILLION}
    for name, marker in zip(WORKLOADS, "os", strict=True):
        sweep = results["fragmentation"][name]["sweep"]
        left.plot(
            BLOCK_SIZES,
            [100 * sweep[str(b)]["waste_fraction"] for b in BLOCK_SIZES],
            color=colors[name],
            marker=marker,
            label=WORKLOAD_LABELS[name],
        )
        left.plot(
            BLOCK_SIZES,
            [100 * sweep[str(b)]["predicted_waste_fraction"] for b in BLOCK_SIZES],
            color=INK,
            linewidth=0.9,
            linestyle="--",
            label="Uniform-remainder model" if name == "conv" else None,
            zorder=3,
        )
    left.set_xscale("log", base=2)
    left.set_xticks(BLOCK_SIZES, [str(b) for b in BLOCK_SIZES])
    left.set_ylim(bottom=0)
    left.set(xlabel="Block size (tokens)", ylabel="KV memory wasted (%)")
    left.set_title("(a) Internal fragmentation, full Azure traces")
    left.legend(loc="upper left")
    styles = {"float32": (BLUE, "o"), "float64": (VERMILLION, "s")}
    for dtype, (color, marker) in styles.items():
        entry = results["attention"][dtype]
        errors = [entry["max_abs_error_by_length"][str(n)] for n in LENGTHS]
        right.plot(LENGTHS, errors, color=color, marker=marker, label=dtype)
        right.axhline(entry["tolerance"], color=INK, linewidth=0.9, linestyle="--")
        right.annotate(
            f"{dtype} tolerance",
            (LENGTHS[0], entry["tolerance"]),
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=7,
        )
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.set_ylim(1e-17, 1e-4)
    right.set(xlabel="Sequence length (tokens)", ylabel="Max absolute error")
    right.set_title("(b) Paged vs. contiguous attention")
    right.legend(loc="center right", bbox_to_anchor=(1.0, 0.52))
    save_figure(figure, "fig1_paged_memory", directory)


def run(results_dir: Path = RESULTS_DIR, figures_dir: Path = FIGURES_DIR) -> None:
    results = {
        "config": {
            "seed": SEED,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "kv_heads": KV_HEADS,
            "lengths": LENGTHS,
            "attention_block_sizes": ATTENTION_BLOCKS,
            "trials": TRIALS,
            "default_block_size": BLOCK_SIZE,
            "replayed_requests": REPLAYED,
        },
        "provenance": provenance(),
        "attention": verify_attention(),
        "fragmentation": dict(
            zip(WORKLOADS, parallel_map(fragmentation, WORKLOADS, chunk=1), strict=True)
        ),
    }
    if not all(results["attention"][dtype]["passed"] for dtype in TOLERANCE):
        raise AssertionError("PagedAttention exceeds its numerical tolerance")
    saved = save_json("exp1", results, results_dir)
    plot(saved, figures_dir)


if __name__ == "__main__":
    run()

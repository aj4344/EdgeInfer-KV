"""Shared paths, seeds, statistics, persistence, templating and plot style."""

from __future__ import annotations

import json
import math
import os
import platform as platform_module
import re
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

import matplotlib
import numpy as np
import scipy
from scipy import stats

from edgeinfer_kv.hardware import PLATFORMS
from edgeinfer_kv.traces import Trace, load_trace

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datasets" / "azure"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

SEED = 20260101
WORKLOADS = ("code", "conv")
WORKLOAD_LABELS = {"code": "Code", "conv": "Conversation"}
BLOCK_SIZE = 16
MAX_BATCH = 64
MAX_PREFILL_TOKENS = 16384
WATERMARK = 0.01
WINDOWS = 8
WINDOW_REQUESTS = 1000

# Okabe-Ito palette, one fixed color and marker per entity within a figure.
BLUE, GREEN, VERMILLION, INK, GRID = "#0072B2", "#009E73", "#D55E00", "#333333", "#DDDDDD"

Item = TypeVar("Item")
Output = TypeVar("Output")


def official_trace(name: str) -> Trace:
    """Load a trace for a reported experiment. Only the verified official file is accepted."""
    trace = load_trace(DATA_DIR, name)
    if trace.source != "azure":
        raise ValueError(f"trace {name} is not the official file (source: {trace.source})")
    return trace


def windows(trace: Trace, rate: float) -> list[Trace]:
    """Evenly spaced disjoint windows, rescaled to `rate` (infinite: all arrive at once)."""
    stride = len(trace) // WINDOWS
    return [trace.window(i * stride, WINDOW_REQUESTS, rate) for i in range(WINDOWS)]


def environment() -> dict[str, str]:
    """Software versions that can change floating-point rounding or figure encoding."""
    return {
        "python": platform_module.python_version(),
        "machine": platform_module.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
    }


def provenance() -> dict[str, Any]:
    return {
        name: {"source": t.source, "sha256": t.sha256, "rows": len(t)}
        for name in WORKLOADS
        for t in [official_trace(name)]
    }


def platform_config() -> dict[str, Any]:
    config: dict[str, Any] = {}
    for key, platform in PLATFORMS.items():
        hw, model = platform.hardware, platform.model
        blocks = platform.num_blocks(BLOCK_SIZE)
        config[key] = {
            "name": hw.name,
            "device": hw.device,
            "model": model.name,
            "memory_gib": hw.memory_bytes / 1024**3,
            "reserved_gib": hw.reserved_bytes / 1024**3,
            "bandwidth_gb_s": hw.bandwidth / 1e9,
            "peak_tflops_fp16": hw.peak_flops / 1e12,
            "compute_efficiency": hw.compute_efficiency,
            "memory_efficiency": hw.memory_efficiency,
            "overhead_ms": hw.overhead_s * 1e3,
            "parameters": model.params,
            "parameters_billion": model.params / 1e9,
            "weight_gb": model.weight_bytes / 1e9,
            "kv_bytes_per_token": model.kv_bytes_per_token,
            "kv_kib_per_token": model.kv_bytes_per_token / 1024,
            "kv_budget_gb": platform.kv_budget_bytes / 1e9,
            "kv_blocks": blocks,
            "kv_tokens": blocks * BLOCK_SIZE,
        }
    return config


def summarize(values: Sequence[float]) -> dict[str, float]:
    """Mean and 95% Student-t half-width over windows."""
    data = np.asarray(values, dtype=np.float64)
    half = stats.t.ppf(0.975, len(data) - 1) * data.std(ddof=1) / math.sqrt(len(data))
    return {"mean": float(data.mean()), "ci95": float(half)}


def paired_ratio(numerator: Sequence[float], denominator: Sequence[float]) -> dict[str, float]:
    """Geometric mean of per-window ratios with a 95% t interval on the log scale."""
    logs = np.log(np.asarray(numerator) / np.asarray(denominator))
    summary = summarize(logs.tolist())
    mean, half = summary["mean"], summary["ci95"]
    return {"mean": math.exp(mean), "lo": math.exp(mean - half), "hi": math.exp(mean + half)}


def parallel_map(
    function: Callable[[Item], Output], items: Iterable[Item], chunk: int = 4
) -> list[Output]:
    """Order-preserving map over processes, so results do not depend on the worker count."""
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        return list(pool.map(function, items, chunksize=chunk))


def _rounded(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{float(value):.10g}")
    if isinstance(value, np.integer):
        return int(value)
    return value


def save_json(name: str, payload: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Write results and return them as persisted. Figures are drawn from the returned copy."""
    directory.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_rounded(payload), indent=1, sort_keys=True, allow_nan=False)
    (directory / f"{name}.json").write_text(text + "\n", encoding="utf-8")
    persisted: dict[str, Any] = json.loads(text)
    return persisted


def load_results(directory: Path = RESULTS_DIR) -> dict[str, Any]:
    """All persisted results, keyed by file stem."""
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json"))
    }


def lookup(results: dict[str, Any], path: str) -> Any:
    """Resolve a slash-separated key path such as `exp2/config/max_batch`."""
    node: Any = results
    for part in path.split("/"):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def fill(template: str, results: dict[str, Any]) -> str:
    """Replace each `<path|format>` in `template` with the formatted persisted value.

    A trailing `%` in the format multiplies by one hundred without printing a percent sign.
    """

    def substitute(match: re.Match[str]) -> str:
        value = lookup(results, match["path"])
        spec = match["spec"]
        if spec.endswith("%"):
            return format(100 * value, spec[:-1])
        return format(value, spec)

    return re.sub(r"<(?P<path>[\w./-]+)\|(?P<spec>[^>]*)>", substitute, template)


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#888888",
            "axes.linewidth": 0.6,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "lines.linewidth": 1.6,
            "lines.markersize": 5,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )


def subplots(
    columns: int, width: float, height: float, share_y: bool = False
) -> tuple[Figure, list[Axes]]:
    style()
    figure, axes = plt.subplots(
        1, columns, figsize=(width, height), layout="constrained", sharey=share_y
    )
    return figure, list(np.atleast_1d(axes))


def save_figure(figure: Figure, name: str, directory: Path) -> None:
    """Write a PDF and a 300 DPI PNG without timestamps, so output bytes are reproducible."""
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.pdf", metadata={"CreationDate": None})
    figure.savefig(directory / f"{name}.png", dpi=300)
    plt.close(figure)

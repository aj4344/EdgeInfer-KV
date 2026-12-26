"""Azure LLM inference trace loader, windowing and arrival-rate rescaling."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

HEADER = ["TIMESTAMP", "ContextTokens", "GeneratedTokens"]
OFFICIAL_SHA256 = {
    "code": "54e9a6d2a4bd06ba1e060304b900abbc74cbea53de96506e60fe5bb4f2277fb6",
    "conv": "2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8",
}
OFFICIAL_ROWS = {"code": 8819, "conv": 19366}


@dataclass(frozen=True)
class Trace:
    """Arrival times in seconds from the first request, with token counts per request."""

    name: str
    source: str  # "azure" for a verified official file, otherwise "synthetic" or "custom"
    sha256: str
    arrivals: NDArray[np.float64]
    prompts: NDArray[np.int64]
    outputs: NDArray[np.int64]

    def __len__(self) -> int:
        return len(self.arrivals)

    def window(self, start: int, count: int, rate: float) -> Trace:
        """Requests [start, start+count), with gaps rescaled to `rate` requests per second.

        Rescaling multiplies every inter-arrival gap by one constant, so burstiness
        (the coefficient of variation of the gaps) is preserved.
        """
        part = slice(start, start + count)
        arrivals = self.arrivals[part] - self.arrivals[start]
        if len(arrivals) != count or arrivals[-1] <= 0:
            raise ValueError("window is out of range or has zero duration")
        scale = (count - 1) / (rate * arrivals[-1])
        return Trace(
            self.name,
            self.source,
            self.sha256,
            arrivals * scale,
            self.prompts[part],
            self.outputs[part],
        )


def trace_filename(name: str) -> str:
    return f"AzureLLMInferenceTrace_{name}.csv"


def load_csv(path: Path, name: str) -> Trace:
    """Parse a trace file, validating the header, the ordering and the token counts."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if not rows or rows[0] != HEADER:
        raise ValueError(f"{path.name}: unexpected header")
    # Timestamps carry seven fractional digits; datetime accepts six.
    stamps = [datetime.strptime(row[0][:26], "%Y-%m-%d %H:%M:%S.%f") for row in rows[1:]]
    arrivals = np.array([(s - stamps[0]).total_seconds() for s in stamps], dtype=np.float64)
    prompts = np.array([int(row[1]) for row in rows[1:]], dtype=np.int64)
    outputs = np.array([int(row[2]) for row in rows[1:]], dtype=np.int64)
    if np.any(np.diff(arrivals) < 0) or np.min(prompts) < 1 or np.min(outputs) < 1:
        raise ValueError(f"{path.name}: unordered timestamps or non-positive token counts")
    source = "azure" if digest == OFFICIAL_SHA256.get(name) else "custom"
    return Trace(name, source, digest, arrivals, prompts, outputs)


def synthetic_trace(name: str, count: int, seed: int) -> Trace:
    """Lognormal lengths and Poisson arrivals. Used by unit tests, never for results."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(0.25, count))
    prompts = np.clip(rng.lognormal(6.5, 0.9, count), 4, 8000).astype(np.int64)
    outputs = np.clip(rng.lognormal(4.0, 0.9, count), 2, 1000).astype(np.int64)
    return Trace(name, "synthetic", "", arrivals - arrivals[0], prompts, outputs)


def load_trace(directory: Path, name: str, allow_synthetic: bool = False) -> Trace:
    """Load a trace, refusing to substitute generated data unless explicitly allowed.

    Any substitution is visible in `Trace.source`, which the experiments persist.
    """
    path = directory / trace_filename(name)
    if path.exists():
        return load_csv(path, name)
    if allow_synthetic:
        return synthetic_trace(name, OFFICIAL_ROWS[name], seed=0)
    raise FileNotFoundError(f"{path} is missing; run experiments/download_azure_traces.py")

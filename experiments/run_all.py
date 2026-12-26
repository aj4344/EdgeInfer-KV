"""Regenerate every result, figure and report macro from the raw traces."""

from __future__ import annotations

import sys
import time

import download_azure_traces
import exp1_paged_memory_verify as exp1
import exp2_static_vs_continuous as exp2
import exp3_cow_prefix_sharing as exp3
import render
from common import RESULTS_DIR, environment, save_json


def main() -> int:
    download_azure_traces.main()
    for module in (exp1, exp2, exp3):
        start = time.perf_counter()
        module.run()
        print(f"{module.__name__}: {time.perf_counter() - start:.0f} s")
    save_json("environment", environment(), RESULTS_DIR)
    render.main()
    print("results/, figures/ and report/generated/macros.tex are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())

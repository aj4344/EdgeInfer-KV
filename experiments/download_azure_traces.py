"""Fetch the two 2023 Azure LLM inference traces and verify checksum, schema and row count."""

from __future__ import annotations

import hashlib
import sys
import urllib.request

from common import DATA_DIR

from edgeinfer_kv.traces import OFFICIAL_ROWS, OFFICIAL_SHA256, load_csv, trace_filename

BASE_URL = "https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/"


def ensure_trace(name: str) -> None:
    """Download trace `name` unless a verified copy is already present."""
    path = DATA_DIR / trace_filename(name)
    if not path.exists():
        with urllib.request.urlopen(BASE_URL + path.name, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != OFFICIAL_SHA256[name]:
            raise ValueError(f"{path.name}: checksum mismatch, file not written")
        path.write_bytes(payload)
    trace = load_csv(path, name)
    if trace.source != "azure" or len(trace) != OFFICIAL_ROWS[name]:
        raise ValueError(f"{path.name}: not the official file; delete it and run again")
    print(f"{path.name}: {len(trace)} rows, sha256 {trace.sha256[:16]}, verified")


def main() -> int:
    for name in OFFICIAL_SHA256:
        ensure_trace(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())

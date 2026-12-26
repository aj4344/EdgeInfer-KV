"""Check that the numbers in README.md, docs/PROTOCOL.md and report/report.tex match results/*.json.

Markdown: each claim is a template whose values are read from the results. The filled template
must occur in the text, and no number may remain once all claims and a short list of constants are
removed. Report: numbers come from generated macros, which must be current and not bypassed.
Quantities written as words ("ten times") are rejected in the README and the report. The audit
checks numbers only. It cannot tell whether a sentence interprets them correctly.

With --rerun, all experiments are repeated. Files should be byte-identical. If a JSON file is not,
every value must still agree to 1e-8, except the attention rounding errors, which depend on the
CPU and must only stay within tolerance. A figure may differ only if its data or the software
versions do.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import exp1_paged_memory_verify as exp1
import exp2_static_vs_continuous as exp2
import exp3_cow_prefix_sharing as exp3
from common import (
    FIGURES_DIR,
    RESULTS_DIR,
    ROOT,
    WORKLOAD_LABELS,
    WORKLOADS,
    environment,
    fill,
    load_results,
)
from render import MACROS_PATH, render

from edgeinfer_kv.hardware import PLATFORMS
from edgeinfer_kv.traces import OFFICIAL_ROWS, OFFICIAL_SHA256

README = ROOT / "README.md"
PROTOCOL = ROOT / "docs" / "PROTOCOL.md"
REPORT = ROOT / "report" / "report.tex"
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e-?\d+)?")
# Numbers in README.md that are not results: the language version.
README_CONSTANTS = {"3.10"}
# Published or structural constants in PROTOCOL.md that are inputs, not results: the sparse L4
# rate quoted by NVIDIA, the interval level, the pilot size and the tolerance of the audit.
PROTOCOL_CONSTANTS = {"242", "95", "500", "1e-8"}
WORD_CLAIM = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|twenty|dozens?|hundreds?|thousands?|several"
    r"|many)[\s-](?:times|fold|percent)\b|\b(?:twice|doubl(?!e precision)|tripl|halv)\w*",
    re.IGNORECASE,
)
FIGURE_DATA = {"fig1": "exp1", "fig2": "exp2", "fig3": "exp2", "fig4": "exp3", "fig5": "exp2"}


def readme_claims(results: dict[str, Any]) -> list[str]:
    """Templates of every sentence fragment and table row in README.md that has a number."""
    one, two, three = "exp1", "exp2", "exp3"
    claims = [
        f"<{one}/provenance/code/rows|,> Code and <{one}/provenance/conv/rows|,> Conversation",
        f"below <{one}/attention/float32/tolerance|.0e> in float32",
        f"below <{one}/attention/float64/tolerance|.0e> in float64",
        f"<{one}/attention/comparisons_per_dtype|,> comparisons per precision",
        f"<{one}/attention/float32/max_abs_error|.1e> (float32)",
        f"<{one}/attention/float64/max_abs_error|.1e> (float64)",
        f"blocks of <{two}/config/block_size|d> tokens",
        f"<{one}/fragmentation/code/sweep/16/waste_fraction|.2f%>% of KV memory on Code",
        f"<{one}/fragmentation/conv/sweep/16/waste_fraction|.2f%>% on Conversation",
        f"<{one}/fragmentation/code/contiguous_reservation_waste_fraction|.0f%>% and "
        f"<{one}/fragmentation/conv/contiguous_reservation_waste_fraction|.0f%>%",
        f"<{two}/config/windows|d> disjoint windows of "
        f"<{two}/config/requests_per_window|,> requests",
        f"95% confidence intervals over <{two}/config/windows|d> windows",
        f"<{two}/littles_law/simulations|d> simulations",
        f"relative error of <{two}/littles_law/max_rel_error|.0e>",
        "between <exp2/published_check/orin_nano/llama_8b/relative_error|.1f%>% and "
        "<exp2/published_check/orin_nano/llama_3b/relative_error|.1f%>%",
        " and ".join(
            f"<{two}/sensitivity/{p}/code/min|.2f> to <{two}/sensitivity/{p}/conv/max|.2f> "
            f"({PLATFORMS[p].hardware.name})"
            for p in PLATFORMS
        ),
        f"<{three}/config/prefix_tokens/2|,>-token prompt",
        f"<{three}/memory/1000/64/saving_fraction|.0f%>% of blocks",
        f"at <{three}/config/concurrency/6|d> concurrent sequences",
    ]
    for p, platform in PLATFORMS.items():
        config = f"{two}/config/platforms/{p}"
        claims.append(
            f"| {platform.hardware.name} | <{config}/device|> | <{config}/bandwidth_gb_s|.0f> "
            f"| <{config}/peak_tflops_fp16|.0f> | <{config}/model|> "
            f"| <{config}/kv_kib_per_token|.0f> | <{config}/kv_blocks|,> |"
        )
        for w in WORKLOADS:
            head = f"| {platform.hardware.name} | {WORKLOAD_LABELS[w]}"
            sweep, ratio = f"{two}/sweep/{p}/{w}", f"{two}/comparison/{p}/{w}"
            row = [
                f"<{sweep}/offline/{policy}/throughput_tok_s/mean|.1f>"
                for policy in ("static", "reserved", "paged")
            ]
            for path in (
                f"{ratio}/offline/paged_over_static/throughput_tok_s",
                f"{two}/baselines/{p}/{w}/paged_over_unpadded",
            ):
                row.append(f"<{path}/mean|.2f> [<{path}/lo|.2f>, <{path}/hi|.2f>]")
            claims.append(" | ".join([head, *row]) + " |")
            rate = results["exp2"]["comparison"][p][w]["lowest"]["rate"]
            row = [rate]
            for metric, spec in (("ttft_mean_s", ".2f"), ("tpot_mean_s", ".3f")):
                row += [
                    f"<{sweep}/{rate}/{policy}/{metric}/mean|{spec}>"
                    for policy in ("static", "paged")
                ]
            claims.append(" | ".join([head, *row]) + " |")
            base = f"{two}/baselines/{p}/{w}"
            row = [
                f"<{base}/reservation/{size}/paged_over_reserved/mean|.2f>"
                for size in ("trace_max", *exp2.RESERVATIONS)
            ]
            claims.append(" | ".join([head, *row]) + " |")
    sizes = [f"<{two}/config/reservations/{i}|,>" for i in range(len(exp2.RESERVATIONS))]
    claims.append(" | ".join(["| Reserve trace maximum", *sizes]) + " |")
    for i, prefix in enumerate(exp3.PREFIXES):
        row = [f"| <{three}/config/prefix_tokens/{i}|,>"]
        row.append(f"<{three}/memory/{prefix}/64/saving_fraction|.1f%>%")
        for p in PLATFORMS:
            cell = f"{three}/latency/{p}/{prefix}"
            gain = f"{cell}/offline/shared_over_unshared/throughput_tok_s/mean"
            row.append(f"<{gain}|.2f>")
            row.append(
                f"<{cell}/online/unshared/ttft_mean_s/mean|.2f> to "
                f"<{cell}/online/shared/ttft_mean_s/mean|.2f>"
            )
        claims.append(" | ".join(row) + " |")
    claims.append(
        " and ".join(
            f"<{three}/config/rates_req_s/{p}|.2f> req/s ({PLATFORMS[p].hardware.name})"
            for p in PLATFORMS
        )
    )
    return claims


def protocol_claims() -> list[str]:
    """Templates of every fragment of docs/PROTOCOL.md that has a number."""
    config, one, three = "exp2/config", "exp1/config", "exp3/config"

    def series(path: str, count: int) -> str:
        values = [f"<{path}/{i}|>" for i in range(count)]
        return ", ".join(values[:-1]) + " and " + values[-1]

    def both(field: str) -> str:
        return " | ".join(f"<{config}/platforms/{p}/{field}>" for p in PLATFORMS)

    claims = [
        "Memory capacity (GiB) | " + both("memory_gib|.0f"),
        "Memory held back (GiB, assumption) | " + both("reserved_gib|.1f"),
        "Memory bandwidth (GB/s, published) | " + both("bandwidth_gb_s|.0f"),
        "Dense FP16 rate (TFLOP/s, published) | " + both("peak_tflops_fp16|.0f"),
        f"compute efficiency <{config}/platforms/l4/compute_efficiency|>",
        f"memory efficiency <{config}/platforms/l4/memory_efficiency|>",
        f"<{config}/platforms/l4/overhead_ms|.0f> ms of overhead",
        "compute efficiencies " + series(f"{config}/compute_efficiencies", 3),
        "memory efficiencies " + series(f"{config}/memory_efficiencies", 3),
        f"<{config}/windows|d> disjoint windows of <{config}/requests_per_window|,> consecutive",
        f"over the <{config}/windows|d> windows",
        f"<{config}/windows|d> windows drawn",
        "of " + series(f"{three}/prefix_tokens", 4) + " tokens",
        f"<{three}/rates_req_s/edge|> req/s (Edge-8GB)",
        f"<{three}/rates_req_s/l4|> req/s (L4-24GB)",
        f"blocks of <{config}/block_size|d> tokens",
        f"at most <{config}/max_batch|d> sequences",
        f"<{config}/max_output/code|,> tokens for Code and <{config}/max_output/conv|,> for",
        "reservations of " + series(f"{config}/reservations", 3) + " output tokens",
        f"keeps <{config}/watermark|.0f%>% of blocks",
        f"At most <{config}/max_prefill_tokens|,> prompt tokens",
        f"for <{one}/heads|d> query heads",
        series(f"{one}/kv_heads", 3) + " KV heads",
        f"head dimension <{one}/head_dim|d>",
        "lengths " + series(f"{one}/lengths", 6),
        "block sizes " + series(f"{one}/attention_block_sizes", 4),
        "below <exp1/attention/float32/tolerance|.0e> (float32)",
        "and <exp1/attention/float64/tolerance|.0e> (float64)",
    ]
    for p, platform in PLATFORMS.items():
        for w in WORKLOADS:
            rates = series(f"{config}/rates_req_s/{p}/{w}", 5)
            claims.append(f"| {platform.hardware.name} | {WORKLOAD_LABELS[w]} | {rates} |")
    for device, label in (("orin_nano", "Orin Nano"), ("orin_nano_super", "Orin Nano Super")):
        for model, name in (("llama_3b", "Llama-3.2-3B"), ("llama_8b", "Llama-3.1-8B")):
            path = f"exp2/published_check/{device}/{model}"
            claims.append(
                f"| {label} | {name} | <{path}/published_tok_s|.1f> | <{path}/modeled_tok_s|.1f> "
                f"| <{path}/relative_error|+.1f%>% |"
            )
    return claims


def audit_markdown(
    path: Path, claims: list[str], constants: set[str], results: dict[str, Any]
) -> list[str]:
    raw = path.read_text(encoding="utf-8").split("## References")[0]
    text = re.sub(r"\s+", " ", re.sub(r"^\d\. ", "", raw, flags=re.MULTILINE))
    problems = []
    filled = [fill(claim, results) for claim in claims]
    for claim in filled:
        if claim not in text:
            problems.append(f"{path.name} does not contain: {claim}")
    for claim in sorted(filled, key=len, reverse=True):
        text = text.replace(claim, " ")
    # Link targets and the numbering of sections, experiments and list items are not results.
    text = re.sub(r"\]\([^)]*\)", " ", text)
    text = re.sub(r"\b(?:Section|Experiments?) \d(?: and \d)?", " ", text)
    for platform in PLATFORMS.values():
        for name in (platform.hardware.name, platform.hardware.device, platform.model.name):
            text = text.replace(name, " ")
    problems += [
        f"{path.name} has a number without a source: {number}"
        for number in NUMBER.findall(text)
        if number not in constants
    ]
    return problems


def audit_words(path: Path, text: str) -> list[str]:
    return [f"{path.name} states a quantity in words: {w}" for w in WORD_CLAIM.findall(text)]


def audit_report(results: dict[str, Any]) -> list[str]:
    problems = []
    macros = MACROS_PATH.read_text(encoding="utf-8")
    if macros != render(results):
        problems.append("macros.tex is out of date; run experiments/render.py")
    source = REPORT.read_text(encoding="utf-8")
    for name in re.findall(r"\\newcommand\{\\(\w+)\}", macros):
        if not re.search(rf"\\{name}(?![A-Za-z])", source):
            problems.append(f"macro \\{name} is generated but unused")
    body = source.split(r"\begin{document}")[1].split(r"\begin{thebibliography}")[0]
    body = re.sub(r"(?<!\\)%.*", " ", body)
    problems += audit_words(REPORT, body)
    # Mathematics may hold small structural constants, but not a multiple such as 2 \times.
    display = re.findall(r"\\begin\{(?:equation|align)\}.*?\\end\{(?:equation|align)\}", body, re.S)
    for formula in display + re.findall(r"\$[^$]*\$", body):
        for number in re.findall(r"\d[\d.,]*(?:\s*\\times)?", formula):
            if number.rstrip(",.") not in {"0", "1", "2", "4"}:
                problems.append(f"report.tex has a literal number in math: {number}")
        body = body.replace(formula, " ")
    body = re.sub(
        r"\\(label|ref|eqref|cite|includegraphics|input|setlength)\b[^\s}]*\}+", " ", body
    )
    body = re.sub(r"\\multicolumn\{\d\}", " ", body)
    for platform in PLATFORMS.values():
        body = body.replace(platform.hardware.name, " ")
    body = re.sub(r"Llama-3\.\d-\dB|Llama~3|INT8|FP16|95\\%", " ", body)
    for number in NUMBER.findall(body):
        problems.append(f"report.tex has a literal number: {number}")
    return problems


def audit_provenance(results: dict[str, Any]) -> list[str]:
    problems = []
    for name in ("exp1", "exp2", "exp3"):
        for trace in WORKLOADS:
            expected = {
                "source": "azure",
                "sha256": OFFICIAL_SHA256[trace],
                "rows": OFFICIAL_ROWS[trace],
            }
            if results[name]["provenance"][trace] != expected:
                problems.append(f"{name}.json was not produced from the official {trace} trace")
    return problems


def differences(old: Any, new: Any, path: str) -> list[str]:
    """Paths at which two JSON values disagree beyond the documented tolerance."""
    if "max_abs_error" in path:
        return []  # rounding noise; the accompanying "passed" flag is compared
    if isinstance(old, dict) and isinstance(new, dict) and old.keys() == new.keys():
        return [d for key in old for d in differences(old[key], new[key], f"{path}/{key}")]
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        pairs = enumerate(zip(old, new, strict=True))
        return [d for i, (x, y) in pairs for d in differences(x, y, f"{path}/{i}")]
    if isinstance(old, float) and isinstance(new, float) and "littles_law" in path:
        return [] if max(old, new) < 1e-9 else [path]
    if isinstance(old, float) and isinstance(new, float):
        return [] if math.isclose(old, new, rel_tol=1e-8) else [path]
    return [] if old == new else [path]


def audit_rerun(results: dict[str, Any]) -> list[str]:
    problems = []
    identical = set()
    with tempfile.TemporaryDirectory() as directory:
        fresh = Path(directory)
        for module in (exp1, exp2, exp3):
            module.run(fresh / "results", fresh / "figures")
        for name in ("exp1", "exp2", "exp3"):
            old, new = RESULTS_DIR / f"{name}.json", fresh / "results" / f"{name}.json"
            if old.read_bytes() == new.read_bytes():
                identical.add(name)
            else:
                found = differences(results[name], json.loads(new.read_text("utf-8")), name)
                problems += [f"rerun disagrees at {path}" for path in found[:10]]
        same_software = results["environment"] == environment()
        figures = {p.name for p in FIGURES_DIR.iterdir()}
        if figures != {p.name for p in (fresh / "figures").iterdir()}:
            problems.append("the set of figures differs")
        redrawn = []
        for name in sorted(figures):
            data = FIGURE_DATA[name.split("_")[0]]
            new = fresh / "figures" / name
            if new.exists() and (FIGURES_DIR / name).read_bytes() != new.read_bytes():
                redrawn.append(name)
                if same_software and data in identical:
                    problems.append(f"figures/{name} was not reproduced from identical data")
    print(f"rerun: {len(identical)} of 3 JSON files and {len(figures) - len(redrawn)} of")
    print(f"       {len(figures)} figure files byte-identical, same software: {same_software}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="also repeat all experiments")
    arguments = parser.parse_args()
    results = load_results()
    readme, protocol = readme_claims(results), protocol_claims()
    problems = [
        *audit_provenance(results),
        *audit_markdown(README, readme, README_CONSTANTS, results),
        *audit_words(README, README.read_text(encoding="utf-8")),
        *audit_markdown(PROTOCOL, protocol, PROTOCOL_CONSTANTS, results),
        *audit_report(results),
    ]
    if arguments.rerun:
        problems += audit_rerun(results)
    for problem in problems:
        print(f"FAIL {problem}")
    print(
        f"audit: {len(readme)} README and {len(protocol)} protocol claims, {len(problems)} problems"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

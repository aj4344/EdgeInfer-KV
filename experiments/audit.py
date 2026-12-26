"""Check that every number in README.md and report/report.tex comes from results/*.json.

README.md: each claim is a template whose values are read from the results. The filled template
must occur in the text, and no number may remain once all claims are removed. The report takes
its numbers from generated macros, which must be current and must not be bypassed.

With --rerun, all experiments are repeated and must reproduce the committed files byte for byte.
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

import exp1_paged_memory_verify as exp1
import exp2_static_vs_continuous as exp2
import exp3_cow_prefix_sharing as exp3
from common import FIGURES_DIR, RESULTS_DIR, ROOT, WORKLOAD_LABELS, WORKLOADS, fill, load_results
from render import MACROS_PATH, render

from edgeinfer_kv.hardware import PLATFORMS
from edgeinfer_kv.traces import OFFICIAL_ROWS, OFFICIAL_SHA256

README = ROOT / "README.md"
REPORT = ROOT / "report" / "report.tex"
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?:e-?\d+)?")
# Numbers in README.md that are not results: the language version and the license year.
README_CONSTANTS = {"3.10", "2026"}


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
            for name in ("reserved_over_static", "paged_over_reserved", "paged_over_static"):
                path = f"{ratio}/offline/{name}/throughput_tok_s"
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
            claims.append(
                f"{head} | <{two}/sensitivity/{p}/{w}/min|.2f> to "
                f"<{two}/sensitivity/{p}/{w}/max|.2f> |"
            )
    for i, prefix in enumerate(exp3.PREFIXES):
        memory = f"{three}/memory/{prefix}/64"
        gains = [
            f"<{three}/latency/{p}/{prefix}/offline/shared_over_unshared/throughput_tok_s/mean|.2f>"
            for p in PLATFORMS
        ]
        row = [
            f"| <{three}/config/prefix_tokens/{i}|,>",
            f"<{memory}/saving_fraction|.1f%>%",
            f"<{memory}/cow_copies|d>",
            *gains,
        ]
        claims.append(" | ".join(row) + " |")
    return claims


def audit_readme(results: dict[str, Any]) -> list[str]:
    text = re.sub(r"\s+", " ", README.read_text(encoding="utf-8").split("## References")[0])
    problems = []
    filled = [fill(claim, results) for claim in readme_claims(results)]
    for claim in filled:
        if claim not in text:
            problems.append(f"README.md does not contain: {claim}")
    for claim in sorted(filled, key=len, reverse=True):
        text = text.replace(claim, " ")
    text = re.sub(r"```.*?```|`[^`]*`|\]\([^)]*\)", " ", text)
    names = {spec.hardware.name for spec in PLATFORMS.values()}
    for name in names:
        text = text.replace(name, " ")
    for number in NUMBER.findall(text):
        if number not in README_CONSTANTS:
            problems.append(f"README.md has a number without a source: {number}")
    return problems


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
    # Equations hold structural constants only, layout commands hold lengths and names.
    body = re.sub(r"\\begin\{(equation|align)\}.*?\\end\{\1\}", " ", body, flags=re.S)
    body = re.sub(r"\$[^$]*\$", " ", body)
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


def audit_rerun() -> list[str]:
    with tempfile.TemporaryDirectory() as directory:
        fresh = Path(directory)
        for module in (exp1, exp2, exp3):
            module.run(fresh / "results", fresh / "figures")
        problems = []
        for committed in (RESULTS_DIR, FIGURES_DIR):
            rerun = fresh / committed.name
            names = {p.name for p in committed.iterdir()} | {p.name for p in rerun.iterdir()}
            for name in sorted(names):
                old, new = committed / name, rerun / name
                if not (old.exists() and new.exists() and old.read_bytes() == new.read_bytes()):
                    problems.append(f"{committed.name}/{name} was not reproduced")
        print(f"rerun: compared {len(list(fresh.glob('*/*')))} files")
        return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="also repeat all experiments")
    arguments = parser.parse_args()
    results = load_results()
    problems = audit_provenance(results) + audit_readme(results) + audit_report(results)
    if arguments.rerun:
        problems += audit_rerun()
    for problem in problems:
        print(f"FAIL {problem}")
    print(f"audit: {len(readme_claims(results))} README claims, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

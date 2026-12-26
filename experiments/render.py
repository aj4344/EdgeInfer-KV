"""Generate report/generated/macros.tex from results/*.json. No value is typed by hand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common import ROOT, WORKLOAD_LABELS, WORKLOADS, fill, load_results, lookup

from edgeinfer_kv.hardware import PLATFORMS

MACROS_PATH = ROOT / "report" / "generated" / "macros.tex"

SCALARS = {
    "RowsCode": "<exp1/provenance/code/rows|,>",
    "RowsConv": "<exp1/provenance/conv/rows|,>",
    "MeanPromptCode": "<exp1/fragmentation/code/mean_prompt|.0f>",
    "MeanPromptConv": "<exp1/fragmentation/conv/mean_prompt|.0f>",
    "MeanOutputCode": "<exp1/fragmentation/code/mean_output|.0f>",
    "MeanOutputConv": "<exp1/fragmentation/conv/mean_output|.0f>",
    "MaxOutputCode": "<exp1/fragmentation/code/max_output|,>",
    "MaxOutputConv": "<exp1/fragmentation/conv/max_output|,>",
    "AttentionComparisons": "<exp1/attention/comparisons_per_dtype|,>",
    "ErrorSingle": "<exp1/attention/float32/max_abs_error|.1e>",
    "ErrorDouble": "<exp1/attention/float64/max_abs_error|.1e>",
    "ToleranceSingle": "<exp1/attention/float32/tolerance|.0e>",
    "ToleranceDouble": "<exp1/attention/float64/tolerance|.0e>",
    "BlockSize": "<exp2/config/block_size|d>",
    "WasteCode": "<exp1/fragmentation/code/sweep/16/waste_fraction|.2f%>",
    "WasteConv": "<exp1/fragmentation/conv/sweep/16/waste_fraction|.2f%>",
    "WasteLargeCode": "<exp1/fragmentation/code/sweep/256/waste_fraction|.1f%>",
    "WasteLargeConv": "<exp1/fragmentation/conv/sweep/256/waste_fraction|.1f%>",
    "ReservedWasteCode": "<exp1/fragmentation/code/contiguous_reservation_waste_fraction|.0f%>",
    "ReservedWasteConv": "<exp1/fragmentation/conv/contiguous_reservation_waste_fraction|.0f%>",
    "Windows": "<exp2/config/windows|d>",
    "WindowRequests": "<exp2/config/requests_per_window|,>",
    "MaxBatch": "<exp2/config/max_batch|d>",
    "ComputeEfficiency": "<exp2/config/platforms/l4/compute_efficiency|.1f>",
    "MemoryEfficiency": "<exp2/config/platforms/l4/memory_efficiency|.1f>",
    "OverheadMs": "<exp2/config/platforms/l4/overhead_ms|.0f>",
    "Simulations": "<exp2/littles_law/simulations|d>",
    "LittleError": "<exp2/littles_law/max_rel_error|.0e>",
    "ReserveLargest": "<exp2/config/reservations/2|,>",
    "PublishedErrorMin": "<exp2/published_check/orin_nano/llama_8b/relative_error|.1f%>",
    "PublishedErrorMax": "<exp2/published_check/max_abs_relative_error|.1f%>",
    "SensitivityMin": "<exp2/sensitivity/edge/code/min|.2f>",
    "SensitivityMax": "<exp2/sensitivity/l4/conv/max|.2f>",
    "PrefixRateEdge": "<exp3/config/rates_req_s/edge|>",
    "PrefixRateLfour": "<exp3/config/rates_req_s/l4|>",
    "PrefixExample": "<exp3/config/prefix_tokens/2|,>",
    "PrefixSequences": "<exp3/config/concurrency/6|d>",
    "PrefixMemorySaving": "<exp3/memory/1000/64/saving_fraction|.0f%>",
    "PrefixUnaligned": "<exp3/memory/1000/64/cow_copies|d>",
    "PrefixAligned": "<exp3/memory/2000/64/cow_copies|d>",
}


def cell(platform: str, workload: str) -> str:
    """CamelCase suffix naming one platform and workload, such as `EdgeCode`."""
    return platform.replace("l4", "Lfour").replace("edge", "Edge") + workload.capitalize()


def scalar_templates() -> dict[str, str]:
    templates = dict(SCALARS)
    for p in PLATFORMS:
        for w in WORKLOADS:
            tpot = f"exp2/comparison/{p}/{w}/offline/paged_over_static/tpot_mean_s/mean"
            templates[f"TpotRatio{cell(p, w)}"] = f"<{tpot}|.1f>"
        gain = f"exp3/latency/{p}/2000/offline/shared_over_unshared/throughput_tok_s/mean"
        templates[f"PrefixGain{cell(p, '')}"] = f"<{gain}|.2f>"
    comparisons = {
        "GainStaticEdgeCode": "edge/code/offline/paged_over_static",
        "GainStaticLfourConv": "l4/conv/offline/paged_over_static",
        "GainPagingLfourConv": "l4/conv/offline/paged_over_reserved",
        "GainSchedLfourConv": "l4/conv/offline/reserved_over_static",
    }
    for name, path in comparisons.items():
        templates[name] = f"<exp2/comparison/{path}/throughput_tok_s/mean|.2f>"
    baselines = {
        "PaddingEdgeCode": "edge/code/unpadded_over_static",
        "PaddingLfourConv": "l4/conv/unpadded_over_static",
        "GainUnpaddedEdgeCode": "edge/code/paged_over_unpadded",
        "GainUnpaddedLfourConv": "l4/conv/paged_over_unpadded",
        "LargePagingLfourConv": "l4/conv/reservation/8192/paged_over_reserved",
        "LargePagingLfourCode": "l4/code/reservation/8192/paged_over_reserved",
        "LargeSchedLfourConv": "l4/conv/reservation/8192/reserved_over_static",
    }
    for name, path in baselines.items():
        templates[name] = f"<exp2/baselines/{path}/mean|.2f>"
    return templates


def rows(results: dict[str, Any]) -> dict[str, list[str]]:
    """Table bodies. Each entry is one row template with columns separated by &."""
    tables: dict[str, list[str]] = {name: [] for name in ("Platform", "Offline", "Light")}
    fields = (
        ("Memory (GiB)", "memory_gib|.0f"),
        ("Reserved (GiB)", "reserved_gib|.1f"),
        ("Bandwidth (GB/s)", "bandwidth_gb_s|.0f"),
        ("Dense FP16 (TFLOP/s)", "peak_tflops_fp16|.0f"),
        ("Parameters ($10^9$)", "parameters_billion|.2f"),
        ("Weights (GB)", "weight_gb|.2f"),
        ("KV per token (KiB)", "kv_kib_per_token|.0f"),
        ("KV budget (GB)", "kv_budget_gb|.2f"),
        ("KV blocks", "kv_blocks|,"),
    )
    for label, field in fields:
        values = [f"<exp2/config/platforms/{p}/{field}>" for p in PLATFORMS]
        tables["Platform"].append(" & ".join([label, *values]))
    for p, platform in PLATFORMS.items():
        for w in WORKLOADS:
            head = f"{platform.hardware.name} & {WORKLOAD_LABELS[w]}"
            sweep = f"exp2/sweep/{p}/{w}"
            ratio = f"exp2/comparison/{p}/{w}/offline"
            offline = [
                f"<{sweep}/offline/{policy}/throughput_tok_s/mean|.1f>"
                for policy in ("static", "reserved", "paged")
            ]
            for path in (
                f"{ratio}/paged_over_static/throughput_tok_s",
                f"exp2/baselines/{p}/{w}/paged_over_unpadded",
            ):
                offline.append(f"<{path}/mean|.2f> [<{path}/lo|.2f>, <{path}/hi|.2f>]")
            tables["Offline"].append(" & ".join([head, *offline]))
            lowest = lookup(results, f"exp2/comparison/{p}/{w}/lowest/rate")
            rate = f"{sweep}/{lowest}"
            light = [lowest]
            for metric, spec in (("ttft_mean_s", ".2f"), ("tpot_mean_s", ".3f")):
                light += [f"<{rate}/{q}/{metric}/mean|{spec}>" for q in ("static", "paged")]
            tables["Light"].append(" & ".join([head, *light]))
    tables["Prefix"] = []
    for i, prefix in enumerate(results["exp3"]["config"]["prefix_tokens"]):
        row = [
            f"<exp3/config/prefix_tokens/{i}|,>",
            f"<exp3/memory/{prefix}/64/saving_fraction|.1f%>",
        ]
        for p in PLATFORMS:
            cell_path = f"exp3/latency/{p}/{prefix}"
            gain = f"{cell_path}/offline/shared_over_unshared/throughput_tok_s/mean"
            row.append(f"<{gain}|.2f>")
            row += [
                f"<{cell_path}/online/{layout}/ttft_mean_s/mean|.2f>"
                for layout in ("unshared", "shared")
            ]
        tables["Prefix"].append(" & ".join(row))
    return tables


def scientific(text: str) -> str:
    """Turn a value such as 5.1e-07 into LaTeX math."""
    if "e-" not in text:
        return text
    mantissa, exponent = text.split("e")
    power = f"10^{{{int(exponent)}}}"
    return (
        f"\\ensuremath{{{power}}}"
        if mantissa == "1"
        else (f"\\ensuremath{{{mantissa}\\times {power}}}")
    )


def render(results: dict[str, Any]) -> str:
    lines = ["% Generated by experiments/render.py from results/*.json. Do not edit."]
    for name, template in scalar_templates().items():
        lines.append(f"\\newcommand{{\\{name}}}{{{scientific(fill(template, results))}}}")
    for name, templates in rows(results).items():
        body = "\n".join(f"  {fill(row, results)} \\\\" for row in templates)
        lines.append(f"\\newcommand{{\\{name}Rows}}{{%\n{body}\n}}")
    return "\n".join(lines) + "\n"


def main(path: Path = MACROS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(load_results()), encoding="utf-8")


if __name__ == "__main__":
    main()

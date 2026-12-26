# EdgeInfer-KV

Paged virtual memory for the KV cache of large language models, with copy-on-write prefix
sharing and continuous batching, studied on memory-limited accelerators using production traces
from Microsoft Azure.

Output lengths are unknown in advance, so a contiguous KV cache must reserve for the worst case.
Paged allocation maps each sequence through a block table to fixed-size physical blocks, as an
operating system maps pages. This repository implements that mechanism, checks that attention over
scattered blocks matches attention over contiguous memory, and studies how much throughput comes
from scheduling, from paging, and from the choice of baseline.

## What runs and what is modeled

The allocator, the schedulers, the trace replay and the attention kernels are Python and NumPy code
that executes on a CPU. **GPU step durations are not measured.** They are computed with a Roofline
model from published memory bandwidth and compute rates, together with assumed efficiency factors.
Every latency and throughput below is therefore a simulation result in modeled seconds.

One part can be compared with hardware. For INT4 decoding on the Jetson Orin Nano, the model gives rates between 0.6% and 14.5%
above those published by NVIDIA ([details](docs/PROTOCOL.md#comparison-with-published-rates)). Prefill,
batching and the L4 have no such check.

| Platform | Device | GB/s | TFLOP/s | Model | KiB per token | KV blocks |
|---|---|---|---|---|---|---|
| Edge-8GB | NVIDIA Jetson Orin Nano Super 8GB | 102 | 17 | Llama-3.2-3B (INT8 weights, FP16 KV) | 112 | 1,760 |
| L4-24GB | NVIDIA L4 24GB | 300 | 121 | Llama-3.1-8B (FP16 weights, FP16 KV) | 128 | 3,400 |

## Results

The traces contain 8,819 Code and 19,366 Conversation requests. Each configuration is run on
8 disjoint windows of 1,000 requests, with arrival times rescaled to a chosen rate. Brackets give
95% confidence intervals over 8 windows.

### Numerical equivalence and fragmentation

The absolute error of paged against contiguous attention stays below 1e-06 in float32 and
below 1e-12 in float64. Over 720 comparisons per precision the largest errors are 6.0e-07 (float32)
and 1.1e-15 (float64), covering grouped-query layouts, interleaved blocks and copy-on-write forks.

With blocks of 16 tokens, internal fragmentation wastes 0.37% of KV memory on Code and
0.54% on Conversation. Reserving the largest output of the trace for each request would waste 47% and 37%.

![Fragmentation and numerical error](figures/fig1_paged_memory.png)

### Static and continuous batching

The table gives output tokens per modeled second when all requests are available at the start.
*Reserved* schedules at every iteration but sets aside contiguous memory for the largest output in
the trace. *Static unpadded* is an idealized static batch that pays only for real tokens, not for
padding or finished sequences.

| Platform | Trace | Static | Continuous, reserved | Continuous, paged | Paged / static | Paged / static unpadded |
|---|---|---|---|---|---|---|
| Edge-8GB | Code | 6.4 | 15.7 | 16.3 | 2.56 [2.48, 2.64] | 1.31 [1.28, 1.34] |
| Edge-8GB | Conversation | 35.9 | 114.9 | 131.9 | 3.73 [3.40, 4.10] | 2.14 [2.02, 2.26] |
| L4-24GB | Code | 11.2 | 41.9 | 44.6 | 3.97 [3.87, 4.07] | 2.14 [2.05, 2.23] |
| L4-24GB | Conversation | 52.3 | 228.6 | 292.1 | 5.70 [5.08, 6.39] | 3.85 [3.52, 4.21] |

Paged continuous batching is fastest throughout, but part of its lead over ordinary static batching
is avoided padding. How much of the rest is due to paging depends on how many output tokens a
contiguous allocator would have to reserve. This table gives the paged / reserved ratio:

| Platform | Trace | Reserve trace maximum | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|
| Edge-8GB | Code | 1.04 | 1.04 | 1.10 | 1.25 |
| Edge-8GB | Conversation | 1.14 | 1.36 | 1.83 | 2.74 |
| L4-24GB | Code | 1.07 | 1.07 | 1.17 | 1.41 |
| L4-24GB | Conversation | 1.27 | 1.64 | 2.40 | 4.07 |

If slots can be sized closely to real outputs, most of the gain comes from scheduling. If they must
be sized generously, paging becomes the larger factor on Conversation. It helps Code less, because
outputs there are short and prefill compute is the bottleneck.

![Division of the gain by reservation size](figures/fig5_reservation.png)

The gain has a price in per-token latency. The next table uses the lowest arrival rate tested for
each trace, where static batching comes closest to keeping up, although bursts still overload it.

| Platform | Trace | Req/s | TTFT static (s) | TTFT paged (s) | TPOT static (s) | TPOT paged (s) |
|---|---|---|---|---|---|---|
| Edge-8GB | Code | 0.05 | 83.99 | 7.44 | 0.059 | 0.280 |
| Edge-8GB | Conversation | 0.1 | 14.06 | 0.91 | 0.050 | 0.050 |
| L4-24GB | Code | 0.2 | 193.19 | 4.31 | 0.088 | 0.258 |
| L4-24GB | Conversation | 0.25 | 138.93 | 0.34 | 0.085 | 0.072 |

Continuous batching shortens the wait for the first token in every case. On Code it also raises the
time per token, because each admitted prompt is prefilled in one iteration that delays all running
sequences. A static batch is never interrupted.

![Normalized latency against arrival rate](figures/fig2_latency_vs_rate.png)

The efficiency factors are assumptions, so the offline comparison is repeated over a grid of them.
Across both traces the paged / static ratio then ranges over 2.32 to 4.29 (Edge-8GB) and 3.27 to 6.42 (L4-24GB).

As a check on the simulator, Little's law holds in all 576 simulations of the rate sweep, with a relative error of 6e-14.

### Copy-on-write prefix sharing

The traces contain no text, so this experiment prepends a synthetic system prompt to every
Conversation request. Sharing a 1,000-token prompt saves 53% of blocks at 64 concurrent sequences.
Throughput is offline, sharing relative to private copies. TTFT is the mean in modeled seconds, from
private to shared, at 0.30 req/s (Edge-8GB) and 0.75 req/s (L4-24GB).

| Prompt tokens | Blocks saved | Edge-8GB throughput | Edge-8GB TTFT | L4-24GB throughput | L4-24GB TTFT |
|---|---|---|---|---|---|
| 250 | 21.6% | 1.15 | 1.58 to 1.23 | 1.15 | 0.57 to 0.43 |
| 500 | 36.3% | 1.29 | 2.56 to 1.26 | 1.31 | 1.53 to 0.43 |
| 1,000 | 53.0% | 1.53 | 19.05 to 1.34 | 1.58 | 33.96 to 0.46 |
| 2,000 | 69.3% | 1.93 | 445.70 to 1.95 | 2.04 | 260.18 to 0.68 |

Two effects are combined: more sequences fit in memory, and shared tokens are prefilled once instead
of once per request. The largest TTFT values come from overload: with long private prompts the queue
keeps growing, and sharing brings the load back below capacity.

![Prefix sharing](figures/fig4_prefix_sharing.png)

## Reproducing the results

Python 3.10 or later is required. The report also needs a LaTeX installation with `pdflatex`.

```bash
make install     # editable install with the test tools
make test        # unit tests and the randomized allocator stress test
make reproduce   # download traces, run all experiments, write results/ and figures/
make audit       # check all reported numbers, then rerun everything and compare
make report      # build report/report.pdf
make lint        # ruff and mypy
```

`experiments/audit.py` ties the numbers in this file, the protocol and the report to `results/*.json`
and rejects any that are left over. It checks numbers, not their interpretation. A rerun is
byte-identical on the same machine and software. Elsewhere, attention rounding errors and figure
files can differ, and the audit then compares the values instead.

## Layout

| Path | Contents |
|---|---|
| `src/edgeinfer_kv/` | allocator, attention kernels, schedulers, simulator, traces, step-time model |
| `experiments/` | the three experiments, report macros and the audit |
| [`docs/THEORY.md`](docs/THEORY.md), [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | derivations; setup, assumptions, limitations |
| [`report/report.pdf`](report/report.pdf) | a short paper describing the study |

## Limitations

- Step times are analytical. Only decoding on one device was compared with published rates.
- Under overload the static queue grows with the window length, so its latency only shows saturation.
- Prompts are prefilled in one piece. Chunked prefill would reduce the per-token delay seen here.
- The shared prompts are synthetic. The traces neither confirm nor rule out shared prefixes.

## References

- W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention.* SOSP 2023.
- G.-I. Yu et al. *Orca: A Distributed Serving System for Transformer-Based Generative Models.* OSDI 2022.
- P. Patel et al. *Splitwise: Efficient Generative LLM Inference Using Phase Splitting.* ISCA 2024. Source of the traces (CC-BY-4.0).
- S. Williams, A. Waterman, D. Patterson. *Roofline: An Insightful Visual Performance Model for Multicore Architectures.* CACM, 2009.
- J. Ainslie et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023.
- A. Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI 2024.
- J. D. C. Little. *A Proof for the Queuing Formula: L = λW.* Operations Research, 1961.

## License

MIT. Copyright 2026 Abhijeet Joshi.

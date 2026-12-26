# EdgeInfer-KV

Paged virtual memory for the KV cache of large language models, with copy-on-write prefix
sharing and continuous batching, studied on memory-limited accelerators using production traces
from Microsoft Azure.

A language model server keeps the keys and values of every active sequence in GPU memory. Output
lengths are unknown in advance, so contiguous allocation has to reserve space for the worst case.
Paged allocation maps each sequence through a block table to fixed-size physical blocks, as an
operating system maps pages. This repository implements that mechanism, checks that attention over
scattered blocks matches attention over contiguous memory, and separates the benefit of scheduling
from that of paging.

## What runs and what is modeled

The allocator, the schedulers, the trace replay and the attention kernels are Python and NumPy code
that executes on a CPU. **GPU step durations are not measured.** They are computed with a Roofline
model from published memory bandwidth and compute rates, together with assumed efficiency factors.
Every latency and throughput below is therefore a simulation result in modeled seconds.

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

*Continuous, reserved* schedules at every iteration but reserves contiguous memory for the longest
possible output. It separates the gain from scheduling from the gain from paging. The table gives
output tokens per modeled second when all requests are available at the start.

| Platform | Trace | Static | Continuous, reserved | Continuous, paged | Reserved / static | Paged / reserved | Paged / static |
|---|---|---|---|---|---|---|---|
| Edge-8GB | Code | 6.4 | 15.7 | 16.3 | 2.46 [2.38, 2.54] | 1.04 [1.04, 1.05] | 2.56 [2.48, 2.64] |
| Edge-8GB | Conversation | 35.9 | 114.9 | 131.9 | 3.26 [2.95, 3.61] | 1.14 [1.12, 1.17] | 3.73 [3.40, 4.10] |
| L4-24GB | Code | 11.2 | 41.9 | 44.6 | 3.72 [3.62, 3.82] | 1.07 [1.05, 1.08] | 3.97 [3.87, 4.07] |
| L4-24GB | Conversation | 52.3 | 228.6 | 292.1 | 4.48 [3.93, 5.11] | 1.27 [1.23, 1.31] | 5.70 [5.08, 6.39] |

Most of the gain comes from scheduling. Paging adds a clear amount on Conversation, where outputs
are long, and little on Code, where outputs are short and prefill compute is the bottleneck.

The gain has a price in per-token latency. The next table uses the lowest arrival rate tested for
each trace, where static batching comes closest to keeping up, although bursts still overload it.

| Platform | Trace | Req/s | TTFT static (s) | TTFT paged (s) | TPOT static (s) | TPOT paged (s) |
|---|---|---|---|---|---|---|
| Edge-8GB | Code | 0.05 | 83.99 | 7.44 | 0.059 | 0.280 |
| Edge-8GB | Conversation | 0.1 | 14.06 | 0.91 | 0.050 | 0.050 |
| L4-24GB | Code | 0.2 | 193.19 | 4.31 | 0.088 | 0.258 |
| L4-24GB | Conversation | 0.25 | 138.93 | 0.34 | 0.085 | 0.072 |

Continuous batching shortens the wait for the first token in every case. On Code it also makes the
following tokens several times slower, because each admitted prompt is prefilled in one iteration
that delays all running sequences. Static batching never interrupts a batch and keeps the lower
time per token there.

![Normalized latency against arrival rate](figures/fig2_latency_vs_rate.png)

![Offline throughput and KV utilization](figures/fig3_offline_throughput.png)

The efficiency factors are assumptions, so the offline comparison is repeated over a grid of them.
The ratio of paged to static throughput changes in size but not in direction:

| Platform | Trace | Paged / static over the grid |
|---|---|---|
| Edge-8GB | Code | 2.32 to 2.91 |
| Edge-8GB | Conversation | 3.12 to 4.29 |
| L4-24GB | Code | 3.27 to 4.89 |
| L4-24GB | Conversation | 4.68 to 6.42 |

As a check on the simulator, Little's law holds in all 576 simulations with a relative error of 6e-14.

### Copy-on-write prefix sharing

The traces contain no text, so this experiment prepends a synthetic system prompt to every
Conversation request. Sharing a 1,000-token prompt saves 53% of blocks at 64 concurrent sequences.
A copy is made only if the prompt ends inside a block.

| Prompt tokens | Blocks saved | Copies | Throughput ratio, Edge-8GB | Throughput ratio, L4-24GB |
|---|---|---|---|---|
| 250 | 21.6% | 64 | 1.15 | 1.15 |
| 500 | 36.3% | 64 | 1.29 | 1.31 |
| 1,000 | 53.0% | 64 | 1.53 | 1.58 |
| 2,000 | 69.3% | 0 | 1.93 | 2.04 |

The throughput ratio compares sharing with private copies, offline. It combines two effects: more
sequences fit in memory, and the shared tokens are prefilled once instead of once per request.

![Prefix sharing](figures/fig4_prefix_sharing.png)

## Reproducing the results

Python 3.10 or later is required. The report also needs a LaTeX installation with `pdflatex`.

```bash
make install     # editable install with the test tools
make test        # unit tests and the randomized allocator stress test
make reproduce   # download traces, run all experiments, write results/ and figures/
make audit       # check all reported numbers, then rerun and compare byte for byte
make report      # build report/report.pdf
make lint        # ruff and mypy
```

Every number in this file and in the report is tied to `results/*.json`: `experiments/audit.py` fills
each claim from those files, requires it to appear in the text, and rejects any number left over.

## Layout

| Path | Contents |
|---|---|
| `src/edgeinfer_kv/paged_allocator.py` | block tables, reference counts, copy-on-write, invariant checker |
| `src/edgeinfer_kv/paged_attention.py` | block-wise attention and the contiguous reference |
| `src/edgeinfer_kv/scheduler.py` | static and continuous batching, preemption, prefix sharing |
| `src/edgeinfer_kv/simulator.py`, `traces.py` | event loop and metrics; trace loading and rescaling |
| `src/edgeinfer_kv/hardware.py` | device and model specifications, step-time model |
| `experiments/` | the three experiments, report macros and the audit |
| [`docs/THEORY.md`](docs/THEORY.md) | derivations: KV size, waste bounds, online softmax, step time |
| [`docs/PROTOCOL.md`](docs/PROTOCOL.md) | platforms, workloads, metrics, assumptions and limitations |
| [`report/report.pdf`](report/report.pdf) | a short paper describing the study |

## Limitations

- Step times are analytical and have not been calibrated against a device.
- Under overload the static queue grows with the window length, so its latency only shows saturation.
- Prompts are prefilled in one piece. Chunked prefill would reduce the per-token delay seen here.
- The shared prompts in the last experiment are synthetic. The Azure traces neither confirm nor
  rule out shared prefixes.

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

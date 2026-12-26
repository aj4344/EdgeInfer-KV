# Experimental protocol

## What is executed and what is modeled

| Component | Status |
|---|---|
| Block allocator, block tables, reference counts, copy-on-write | executed on CPU |
| Static and continuous schedulers, admission, preemption | executed on CPU |
| Discrete-event replay of the Azure traces | executed on CPU |
| Paged and contiguous attention kernels (NumPy) | executed on CPU |
| Duration of each engine iteration on a GPU | **computed** from published specifications |

All times and rates in Experiments 2 and 3 are outputs of the step-time model in
[THEORY.md](THEORY.md), Section 5. No GPU was used and none of them is a hardware measurement.

## Platforms

| | Edge-8GB | L4-24GB |
|---|---|---|
| Device | NVIDIA Jetson Orin Nano Super 8GB | NVIDIA L4 24GB |
| Memory capacity | 8 GiB, shared with the CPU | 24 GiB |
| Memory bandwidth (published) | 102 GB/s | 300 GB/s |
| Dense FP16 rate (published) | 17 TFLOP/s | 121 TFLOP/s |
| Model | Llama-3.2-3B, INT8 weights, FP16 KV | Llama-3.1-8B, FP16 weights, FP16 KV |
| Memory held back (assumption) | 2 GiB for the operating system and runtime | 10% for runtime buffers |

NVIDIA lists 242 TFLOP/s of FP16 for the L4 with sparsity and states that dense rates are half of
that; the dense value is used. Parameter counts are derived from layer shapes in
`hardware.py` and checked by the tests.

Assumed for both platforms: compute efficiency 0.5, memory efficiency 0.8, and 2 ms of overhead
per iteration. These are not calibrated against a device. Experiment 2 therefore repeats the main
comparison for compute efficiencies 0.25, 0.5 and 0.75 combined with memory efficiencies 0.6, 0.8
and 0.95.

## Workloads

- **Traces.** The full Azure Code and Conversation files, verified by checksum
  ([SOURCE.md](../datasets/azure/SOURCE.md)). Token counts are used unchanged.
- **Windows.** Eight disjoint windows of 1,000 consecutive requests per trace, with evenly spaced
  starting points. Each window is an independent run that starts empty and drains completely.
- **Arrival rates.** The original rates come from a service with many machines and would overload
  one device. All gaps in a window are multiplied by one constant to reach a target mean rate,
  which preserves order and burstiness. Edge-8GB: 0.05, 0.1, 0.15, 0.2, 0.3 req/s (Code) and 0.1,
  0.2, 0.3, 0.4, 0.5 (Conversation). L4-24GB: 0.2, 0.4, 0.6, 0.8, 1.0 (Code) and 0.25, 0.5, 0.75,
  1.0, 1.25 (Conversation).
- **Offline.** All requests of a window arrive at time zero. This measures capacity without
  depending on a choice of rate.
- **Shared prefix (Experiment 3).** A system prompt of 250, 500, 1000 or 2000 tokens is prepended
  to every Conversation request. This part of the workload is synthetic. The online rates are 0.3
  req/s (Edge-8GB) and 0.75 req/s (L4-24GB).

The rate grids, the window length and the device-independent settings below were fixed after a
pilot run on the first 500 requests of each trace, which overlap the first window. The
lowest-rate comparison was added after a first full run showed that static batching was already
saturated at the middle rates.

## Policies

Common settings: blocks of 16 tokens, at most 64 sequences per batch, first come first served.

- **Static.** A batch forms when the device is idle, is padded to its longest prompt, and holds
  its reservation until its longest member finishes. Two choices favor this baseline: the batch is
  sized with the true output lengths, and each request is counted as finished when its own last
  token appears, not when the batch ends.
- **Continuous, contiguous reservation.** Iteration-level scheduling, but a request is admitted
  only if its prompt plus the largest output in the trace (1,899 tokens for Code, 1,000 for
  Conversation) can be reserved. External fragmentation is ignored, which favors this policy.
- **Continuous, paged.** Blocks are allocated as tokens are produced. Admission keeps 1% of blocks
  free. When memory runs out the most recently admitted sequence is preempted and later
  recomputed. At most 16,384 prompt tokens are prefilled per iteration.

The middle policy separates the effect of iteration-level scheduling (against static) from the
effect of paging (against the reservation).

## Metrics

| Metric | Definition |
|---|---|
| Throughput | output tokens divided by the time from first arrival to last completion |
| TTFT | first output token time minus arrival time |
| TPOT | (last token time - first token time) / (output tokens - 1), averaged over requests |
| Normalized latency | (last token time - arrival time) / output tokens, averaged over requests |
| KV utilization | slots holding tokens of unfinished requests / slots claimed, weighted by time |
| Little's law error | relative difference between L and lambda x W |

Values are means over the eight windows with 95% Student-t intervals. Policies are compared on the
same windows: ratios are geometric means of per-window ratios, with intervals computed on the log
scale. Eight windows drawn from one hour of traffic describe variation within that hour, not
between days or services.

## Numerical check (Experiment 1)

Paged attention is compared with contiguous attention in the same precision, for 8 query heads,
8, 2 or 1 KV heads, head dimension 64, lengths from 1 to 4096 and block sizes 1, 7, 16 and 64.
Two sequences are written alternately so that blocks interleave, then one is forked and both copies
are extended. The largest absolute error must be below 1e-6 (float32) and 1e-12 (float64).

## Reproducibility

`make reproduce` downloads the traces and regenerates all outputs. `make audit` checks every number
in the README and the report against `results/*.json`, then repeats all experiments and requires
byte-identical JSON files, figures and macros. Byte identity holds for a fixed software
environment. A different NumPy, BLAS or Matplotlib build may change the attention errors, which
are rounding noise, and the encoding of figures.

## Limitations

1. Step times are analytical. Kernel launch costs, cache effects, thermal limits and the cost of
   following block tables during attention are not represented.
2. When static batching is overloaded its queue grows for as long as requests arrive, so its TTFT
   depends on the window length. Such values show saturation and are not steady-state latencies.
3. A prompt is prefilled in a single iteration, which delays all running sequences. Chunked
   prefill, as in Sarathi-Serve, would reduce this and is not implemented.
4. Preempted sequences are recomputed. Swapping to host memory is not modeled.
5. Prefix sharing assumes one system prompt known in advance. There is no prefix discovery and no
   eviction policy.
6. Each platform runs one model at one precision, on one device.

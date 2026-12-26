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
| Memory capacity (GiB) | 8 | 24 |
| Memory held back (GiB, assumption) | 2.0 | 2.4 |
| Memory bandwidth (GB/s, published) | 102 | 300 |
| Dense FP16 rate (TFLOP/s, published) | 17 | 121 |
| Model | Llama-3.2-3B (INT8 weights, FP16 KV) | Llama-3.1-8B (FP16 weights, FP16 KV) |

The Edge-8GB memory is shared with the CPU, so more of it is held back for the operating system.

NVIDIA lists 242 TFLOP/s of FP16 for the L4 with sparsity and states that dense rates are half of
that; the dense value is used. Parameter counts are derived from layer shapes in
`hardware.py` and checked by the tests.

Assumed for both platforms: compute efficiency 0.5, memory efficiency 0.8, and 2 ms of overhead
per iteration. These values were chosen, not fitted. Experiment 2 therefore repeats the main
comparison for compute efficiencies 0.25, 0.5 and 0.75 combined with memory efficiencies 0.6, 0.8
and 0.95.

### Comparison with published rates

NVIDIA publishes generation rates for INT4 models on the Jetson Orin Nano before and after its Super
update ([source](https://developer.nvidia.com/blog/nvidia-jetpack-6-2-brings-super-mode-to-nvidia-jetson-orin-nano-and-jetson-orin-nx-modules/)).
The table compares them with the step-time model in tokens per second. This check was added after the
efficiency factors had been set, and they were not changed.

| Device | Model | Published | Modeled | Difference |
|---|---|---|---|---|
| Orin Nano | Llama-3.2-3B | 27.7 | 31.7 | +14.5% |
| Orin Nano | Llama-3.1-8B | 14.0 | 14.1 | +0.6% |
| Orin Nano Super | Llama-3.2-3B | 43.1 | 46.1 | +7.1% |
| Orin Nano Super | Llama-3.1-8B | 19.1 | 20.8 | +8.9% |

The published rates use INT4 weights and the MLC runtime. Batch size and prompt length were not
established, so the comparison assumes one sequence and leaves out its KV reads. Decoding one sequence is limited by memory bandwidth, so this tests only that part of the
model. Compute-bound prefill, batching, INT8 and FP16 weights, and the L4 have no comparable check.

## Workloads

- **Traces.** The full Azure Code and Conversation files, verified by checksum
  ([SOURCE.md](../datasets/azure/SOURCE.md)). Token counts are used unchanged.
- **Windows.** 8 disjoint windows of 1,000 consecutive requests per trace, with evenly spaced
  starting points. Each window is an independent run that starts empty and drains completely.
- **Arrival rates.** The original rates come from a service with many machines and would overload
  one device. All gaps in a window are multiplied by one constant to reach a target mean rate,
  which preserves order and burstiness. The rates are listed below.
- **Offline.** All requests of a window arrive at time zero. This measures capacity without
  depending on a choice of rate.
- **Shared prefix (Experiment 3).** System prompts of 250, 500, 1000 and 2000 tokens are prepended
  to every Conversation request. This part of the workload is synthetic. The online rates are
  0.3 req/s (Edge-8GB) and 0.75 req/s (L4-24GB).

| Platform | Trace | Arrival rates (req/s) |
|---|---|---|
| Edge-8GB | Code | 0.05, 0.1, 0.15, 0.2 and 0.3 |
| Edge-8GB | Conversation | 0.1, 0.2, 0.3, 0.4 and 0.5 |
| L4-24GB | Code | 0.2, 0.4, 0.6, 0.8 and 1.0 |
| L4-24GB | Conversation | 0.25, 0.5, 0.75, 1.0 and 1.25 |

The rate grids, the window length and the device-independent settings below were fixed after a
pilot run on the first 500 requests of each trace, which overlap the first window. The
lowest-rate comparison was added after a first full run showed that static batching was already
saturated at the middle rates. The unpadded static policy and the larger reservations were added
after a later review showed that the original conclusion depended on both choices.

## Policies

Common settings: blocks of 16 tokens, at most 64 sequences per batch, first come first served.

- **Static.** A batch forms when the device is idle and holds its reservation until its longest
  member finishes. Prompts are padded to the longest one and finished members are still computed, as
  in a rectangular batch. Two choices favor this baseline: the batch is sized with the true output
  lengths, and each request is counted as finished when its own last token appears, not when the
  batch ends. Padding works against it.
- **Static, unpadded.** The same batches, charged only for real tokens of unfinished members. This is
  an idealized bound that shows how much of the gain over static batching is avoided padding.
- **Continuous, contiguous reservation.** Iteration-level scheduling, but a request is admitted
  only if its prompt plus a fixed number of output tokens can be reserved. The default is the largest
  output in the trace, 1,899 tokens for Code and 1,000 for Conversation. A real server does not know
  this value, so reservations of 2048, 4096 and 8192 output tokens are tested as well. External
  fragmentation is ignored, which favors this policy.
- **Continuous, paged.** Blocks are allocated as tokens are produced. Admission keeps 1% of blocks
  free. When memory runs out the most recently admitted sequence is preempted and later
  recomputed. At most 16,384 prompt tokens are prefilled per iteration.

The reservation policy separates the effect of iteration-level scheduling (against static) from the
effect of paging (paged against reserved). The split depends on the size of the reservation.

## Metrics

| Metric | Definition |
|---|---|
| Throughput | output tokens divided by the time from first arrival to last completion |
| TTFT | first output token time minus arrival time |
| TPOT | (last token time - first token time) / output tokens after the first, averaged over requests |
| Normalized latency | (last token time - arrival time) / output tokens, averaged over requests |
| KV utilization | slots holding tokens of unfinished requests / slots claimed, weighted by time |
| Little's law error | relative difference between L and lambda x W |

Values are means over the 8 windows with 95% Student-t intervals. Policies are compared on the
same windows: ratios are geometric means of per-window ratios, with intervals computed on the log
scale. The 8 windows drawn from about an hour of traffic describe variation within that hour, not
between days or services.

## Numerical check (Experiment 1)

Paged attention is compared with contiguous attention in the same precision, for 8 query heads,
8, 2 and 1 KV heads, head dimension 64, lengths 1, 17, 64, 255, 1024 and 4096, and
block sizes 1, 7, 16 and 64.
Two sequences are written alternately so that blocks interleave, then one is forked and both copies
are extended. The largest absolute error must be below 1e-06 (float32) and 1e-12 (float64).

## Reproducibility

`make reproduce` downloads the traces and regenerates all outputs. `make audit` checks the numbers
in the README, this file and the report against `results/*.json`, then repeats all experiments. The
numbers in THEORY.md are worked examples and are not audited.

On the machine and software recorded in `results/environment.json` the rerun is byte-identical. A
different processor, NumPy, BLAS or Matplotlib build may change the attention errors, which are
rounding noise, and the encoding of figures. The audit then requires every other value to agree to a
relative tolerance of 1e-8 and the attention errors to stay within their limits.

## Limitations

1. Step times are analytical and checked only against the published rates above. Kernel launch costs, cache effects, thermal limits and the cost of
   following block tables during attention are not represented.
2. When static batching is overloaded its queue grows for as long as requests arrive, so its TTFT
   depends on the window length. Such values show saturation and are not steady-state latencies.
3. A prompt is prefilled in a single iteration, which delays all running sequences. Chunked
   prefill, as in Sarathi-Serve, would reduce this and is not implemented.
4. Preempted sequences are recomputed. Swapping to host memory is not modeled.
5. Prefix sharing assumes one system prompt known in advance. There is no prefix discovery and no
   eviction policy.
6. Each platform runs one model at one precision, on one device.

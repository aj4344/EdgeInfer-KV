"""Model sizes against published values and sanity checks of the step-time equations."""

from dataclasses import replace

import pytest

from edgeinfer_kv.hardware import LLAMA_3_1_8B_FP16, LLAMA_3_2_3B_INT8, PLATFORMS, StepWork


def test_parameter_counts_match_the_architectures() -> None:
    assert LLAMA_3_1_8B_FP16.params == 8_030_261_248
    assert LLAMA_3_2_3B_INT8.params == 3_212_749_824


def test_kv_bytes_per_token() -> None:
    assert LLAMA_3_1_8B_FP16.kv_bytes_per_token == 2 * 32 * 8 * 128 * 2 == 128 * 1024
    assert LLAMA_3_2_3B_INT8.kv_bytes_per_token == 2 * 28 * 8 * 128 * 2 == 112 * 1024


@pytest.mark.parametrize("key", PLATFORMS)
def test_memory_budget(key: str) -> None:
    platform = PLATFORMS[key]
    hardware = platform.hardware
    total = platform.kv_budget_bytes + platform.model.weight_bytes + hardware.reserved_bytes
    assert platform.kv_budget_bytes > 0
    assert total == pytest.approx(hardware.memory_bytes)
    blocks = platform.num_blocks(16)
    used = blocks * 16 * platform.model.kv_bytes_per_token
    assert used <= platform.kv_budget_bytes < used + 16 * platform.model.kv_bytes_per_token


def test_model_that_does_not_fit_is_rejected() -> None:
    platform = replace(PLATFORMS["edge"], model=LLAMA_3_1_8B_FP16)
    with pytest.raises(ValueError, match="does not fit"):
        platform.num_blocks(16)


def test_step_work_counts_causal_pairs() -> None:
    work = StepWork()
    work.add(cached=3, new=4, count=2)
    assert work.attended_pairs == 2 * (4 + 5 + 6 + 7)
    assert (work.new_tokens, work.kv_read_tokens, work.kv_write_tokens) == (8, 6, 8)
    # Splitting a prompt into two parts attends to the same pairs as processing it whole.
    whole, split = StepWork(), StepWork()
    whole.add(cached=0, new=10)
    split.add(cached=0, new=6)
    split.add(cached=6, new=4)
    assert whole.attended_pairs == split.attended_pairs


@pytest.mark.parametrize("key", PLATFORMS)
def test_roofline_regimes(key: str) -> None:
    platform = PLATFORMS[key]
    decode, prefill = StepWork(), StepWork()
    decode.add(cached=1000, new=1)
    prefill.add(cached=0, new=2000)
    assert platform.memory_time(decode) > platform.compute_time(decode)
    assert platform.compute_time(prefill) > platform.memory_time(prefill)
    slowest = max(platform.compute_time(prefill), platform.memory_time(prefill))
    assert platform.step_time(prefill) == slowest + platform.hardware.overhead_s


def test_decode_time_by_hand() -> None:
    """One L4 decode step: matmul weights plus 1001 KV entries over 0.8 x 300 GB/s."""
    work = StepWork()
    work.add(cached=1000, new=1)
    layer = 4096 * (4096 + 1024 + 1024 + 4096) + 3 * 4096 * 14336
    weights = 2 * (32 * layer + 128256 * 4096)
    expected = (weights + 1001 * 131072) / (0.8 * 300e9) + 0.002
    assert PLATFORMS["l4"].step_time(work) == pytest.approx(expected, rel=1e-12)


def test_step_time_is_monotone_in_batch_size() -> None:
    platform = PLATFORMS["l4"]
    times = []
    for count in (1, 8, 64):
        work = StepWork()
        work.add(cached=500, new=1, count=count)
        times.append(platform.step_time(work))
    assert times == sorted(times)
    # Batching shares the weight traffic, so 64 sequences cost far less than 64 steps.
    assert times[-1] < 64 * times[0] / 10

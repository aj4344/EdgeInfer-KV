"""Paged attention must reproduce contiguous attention at the precision of its dtype."""

import numpy as np
import pytest

from edgeinfer_kv.paged_attention import Array, PagedKVStore, contiguous_attention

HEADS, HEAD_DIM = 8, 32
TOLERANCE = {"float32": 1e-6, "float64": 1e-12}


def random_arrays(
    rng: np.random.Generator, dtype: str, length: int, kv_heads: int
) -> tuple[Array, Array, Array]:
    shape = (length, kv_heads, HEAD_DIM)
    query = rng.standard_normal((HEADS, HEAD_DIM)).astype(dtype)
    keys = rng.standard_normal(shape).astype(dtype)
    values = rng.standard_normal(shape).astype(dtype)
    return query, keys, values


def shuffled_store(
    rng: np.random.Generator, dtype: str, length: int, block: int, kv_heads: int
) -> PagedKVStore:
    """A store whose free list is in random order, so blocks land at random addresses."""
    store = PagedKVStore(2 * (length // block + 2), block, kv_heads, HEAD_DIM, dtype)
    rng.shuffle(store.allocator._free)
    return store


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kv_heads", [8, 4, 2, 1])
@pytest.mark.parametrize("block", [1, 3, 16, 128])
def test_matches_contiguous_reference(dtype: str, kv_heads: int, block: int) -> None:
    rng = np.random.default_rng([block, kv_heads])
    for length in (1, block, block + 1, 200, 777):
        query, keys, values = random_arrays(rng, dtype, length, kv_heads)
        store = shuffled_store(rng, dtype, length, block, kv_heads)
        store.allocator.create(0)
        store.append(0, keys, values)
        output = store.attend(0, query)
        assert output.dtype == np.dtype(dtype)
        error = np.abs(output - contiguous_attention(query, keys, values)).max()
        assert error < TOLERANCE[dtype]


def test_result_does_not_depend_on_physical_placement() -> None:
    rng = np.random.default_rng(3)
    query, keys, values = random_arrays(rng, "float64", 300, 2)
    outputs = []
    for _ in range(5):
        store = shuffled_store(rng, "float64", 300, 16, 2)
        store.allocator.create(0)
        store.append(0, keys, values)
        outputs.append(store.attend(0, query))
    for output in outputs[1:]:
        np.testing.assert_array_equal(output, outputs[0])


def test_incremental_decoding_matches_reference_at_every_step() -> None:
    rng = np.random.default_rng(4)
    _, keys, values = random_arrays(rng, "float64", 60, 2)
    store = shuffled_store(rng, "float64", 60, 8, 2)
    store.allocator.create(0)
    for step in range(60):
        store.append(0, keys[step : step + 1], values[step : step + 1])
        query = rng.standard_normal((HEADS, HEAD_DIM))
        reference = contiguous_attention(query, keys[: step + 1], values[: step + 1])
        np.testing.assert_allclose(store.attend(0, query), reference, rtol=0, atol=1e-12)


def test_forked_sequences_diverge_without_interference() -> None:
    rng = np.random.default_rng(5)
    query, keys, values = random_arrays(rng, "float64", 45, 4)
    store = shuffled_store(rng, "float64", 200, 16, 4)
    store.allocator.create("parent")
    store.append("parent", keys[:37], values[:37])
    store.allocator.fork("parent", "child")
    before = store.attend("parent", query)
    store.append("child", keys[37:], values[37:])
    np.testing.assert_array_equal(store.attend("parent", query), before)
    reference = contiguous_attention(query, keys, values)
    np.testing.assert_allclose(store.attend("child", query), reference, rtol=0, atol=1e-12)
    assert store.allocator.cow_copies == 1


def test_large_scores_do_not_overflow() -> None:
    """exp(score) alone would overflow here; the running maximum keeps weights in [0, 1]."""
    rng = np.random.default_rng(6)
    query, keys, values = random_arrays(rng, "float64", 100, 8)
    query = query * 1e4
    store = shuffled_store(rng, "float64", 100, 16, 8)
    store.allocator.create(0)
    store.append(0, keys, values)
    output = store.attend(0, query)
    assert np.isfinite(output).all()
    reference = contiguous_attention(query, keys, values)
    np.testing.assert_allclose(output, reference, rtol=0, atol=1e-9)

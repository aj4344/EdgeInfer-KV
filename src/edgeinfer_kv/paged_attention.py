"""Numerical PagedAttention in NumPy: block-wise attention with an online softmax.

Keys and values live in physical blocks scattered over a preallocated pool. Attention visits
one block at a time and never assembles a contiguous copy. The result is compared with a
reference that attends over contiguous arrays.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any

import numpy as np
from numpy.typing import DTypeLike, NDArray
from scipy.special import softmax

from edgeinfer_kv.paged_allocator import PagedAllocator

Array = NDArray[np.floating[Any]]


class PagedKVStore:
    """Physical K/V storage of shape [blocks, block_size, kv_heads, head_dim]."""

    def __init__(
        self, num_blocks: int, block_size: int, kv_heads: int, head_dim: int, dtype: DTypeLike
    ) -> None:
        self.allocator = PagedAllocator(num_blocks, block_size)
        shape = (num_blocks, block_size, kv_heads, head_dim)
        self.keys: Array = np.zeros(shape, dtype=dtype)
        self.values: Array = np.zeros(shape, dtype=dtype)

    def append(self, seq: Hashable, keys: Array, values: Array) -> None:
        """Append [tokens, kv_heads, head_dim] arrays, honoring copy-on-write."""
        start = self.allocator.length(seq)
        copy = self.allocator.append(seq, len(keys))
        if copy is not None:
            self.keys[copy.dst] = self.keys[copy.src]
            self.values[copy.dst] = self.values[copy.src]
        done = 0
        while done < len(keys):
            block, offset = self.allocator.translate(seq, start + done)
            count = min(len(keys) - done, self.allocator.block_size - offset)
            self.keys[block, offset : offset + count] = keys[done : done + count]
            self.values[block, offset : offset + count] = values[done : done + count]
            done += count

    def attend(self, seq: Hashable, query: Array) -> Array:
        """Attention output for one query of shape [heads, head_dim].

        Per head the loop keeps the running maximum score m, the normalizer s and the
        accumulator o, both expressed relative to exp(m). A new block may raise m, in which
        case s and o are rescaled by exp(m_old - m_new) before the block is added.
        """
        kv_heads, head_dim = self.keys.shape[2:]
        grouped = query.reshape(kv_heads, -1, head_dim)
        scale = np.asarray(1.0 / np.sqrt(head_dim), dtype=query.dtype)
        m: Array = np.full((*grouped.shape[:2], 1), -np.inf, dtype=query.dtype)
        s: Array = np.zeros_like(m)
        o: Array = np.zeros_like(grouped)
        remaining = self.allocator.length(seq)
        for block in self.allocator.table(seq):
            count = min(remaining, self.allocator.block_size)
            keys = self.keys[block, :count].transpose(1, 2, 0)
            values = self.values[block, :count].transpose(1, 0, 2)
            scores = (grouped @ keys) * scale
            m_new = np.maximum(m, scores.max(axis=-1, keepdims=True))
            decay = np.exp(m - m_new)
            weights = np.exp(scores - m_new)
            s = s * decay + weights.sum(axis=-1, keepdims=True)
            o = o * decay + weights @ values
            m = m_new
            remaining -= count
        result: Array = (o / s).reshape(query.shape)
        return result


def contiguous_attention(query: Array, keys: Array, values: Array) -> Array:
    """Reference: softmax attention over contiguous [tokens, kv_heads, head_dim] arrays."""
    kv_heads, head_dim = keys.shape[1:]
    grouped = query.reshape(kv_heads, -1, head_dim)
    scale = np.asarray(1.0 / np.sqrt(head_dim), dtype=query.dtype)
    scores = (grouped @ keys.transpose(1, 2, 0)) * scale
    weights = softmax(scores, axis=-1)
    result: Array = (weights @ values.transpose(1, 0, 2)).reshape(query.shape)
    return result

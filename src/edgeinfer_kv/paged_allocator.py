"""Paged KV-cache allocator: block tables, reference counts and copy-on-write.

The analogy to virtual memory is direct. A sequence is an address space, a token position
is a virtual address, and the block table maps virtual to physical blocks. Blocks are shared
between sequences by reference count and copied only when a sharer writes to them.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import NamedTuple


class OutOfBlocksError(RuntimeError):
    """Raised when a request cannot be satisfied. The allocator state is left unchanged."""


class BlockCopy(NamedTuple):
    """Instruction to copy the contents of physical block `src` into `dst`."""

    src: int
    dst: int


class PagedAllocator:
    """Fixed pool of `num_blocks` physical blocks holding `block_size` tokens each."""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.stored_tokens = 0  # occupied token slots over distinct physical blocks
        self.cow_copies = 0
        self._free = list(range(num_blocks - 1, -1, -1))
        self._refs = [0] * num_blocks
        self._fill = [0] * num_blocks
        self._tables: dict[Hashable, list[int]] = {}
        self._lengths: dict[Hashable, int] = {}

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    def length(self, seq: Hashable) -> int:
        return self._lengths[seq]

    def table(self, seq: Hashable) -> tuple[int, ...]:
        return tuple(self._tables[seq])

    def translate(self, seq: Hashable, position: int) -> tuple[int, int]:
        """Map a token position to (physical block, offset)."""
        if not 0 <= position < self._lengths[seq]:
            raise IndexError(f"position {position} is not mapped")
        index, offset = divmod(position, self.block_size)
        return self._tables[seq][index], offset

    def create(self, seq: Hashable) -> None:
        if seq in self._tables:
            raise ValueError(f"sequence {seq!r} already exists")
        self._tables[seq] = []
        self._lengths[seq] = 0

    def fork(self, parent: Hashable, child: Hashable) -> None:
        """Create `child` sharing every block of `parent`, including a partial last block."""
        self.create(child)
        for block in self._tables[parent]:
            self._refs[block] += 1
        self._tables[child] = list(self._tables[parent])
        self._lengths[child] = self._lengths[parent]

    def _tail_needs_copy(self, seq: Hashable) -> bool:
        partial = self._lengths[seq] % self.block_size != 0
        return partial and self._refs[self._tables[seq][-1]] > 1

    def blocks_needed(self, seq: Hashable, tokens: int) -> int:
        """Free blocks consumed by appending `tokens`, counting a copy-on-write block."""
        if tokens == 0:
            return 0
        total = -(-(self._lengths[seq] + tokens) // self.block_size)
        return total - len(self._tables[seq]) + int(self._tail_needs_copy(seq))

    def append(self, seq: Hashable, tokens: int) -> BlockCopy | None:
        """Extend `seq` by `tokens` slots, atomically.

        Returns the copy the caller must perform before writing if the last block was shared
        and partially filled, otherwise None.
        """
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        if tokens == 0:
            return None
        if self.blocks_needed(seq, tokens) > len(self._free):
            raise OutOfBlocksError(f"sequence {seq!r} cannot grow by {tokens} tokens")
        table = self._tables[seq]
        length = self._lengths[seq]
        copy = None
        if self._tail_needs_copy(seq):
            src = table[-1]
            dst = self._take()
            self._refs[src] -= 1
            self._fill[dst] = self._fill[src]
            self.stored_tokens += self._fill[src]
            table[-1] = dst
            copy = BlockCopy(src, dst)
            self.cow_copies += 1
        remaining = tokens
        while remaining:
            offset = length % self.block_size
            if offset == 0:
                table.append(self._take())
            written = min(remaining, self.block_size - offset)
            self._fill[table[-1]] = offset + written
            length += written
            remaining -= written
        self._lengths[seq] = length
        self.stored_tokens += tokens
        return copy

    def _take(self) -> int:
        block = self._free.pop()
        self._refs[block] = 1
        return block

    def free(self, seq: Hashable) -> None:
        """Drop `seq`; blocks whose reference count reaches zero return to the free list."""
        del self._lengths[seq]
        for block in self._tables.pop(seq):
            self._refs[block] -= 1
            if self._refs[block] == 0:
                self.stored_tokens -= self._fill[block]
                self._fill[block] = 0
                self._free.append(block)

    def check_invariants(self) -> None:
        """Recompute all bookkeeping from the block tables and compare. Raises on mismatch."""
        refs = [0] * self.num_blocks
        fill = [0] * self.num_blocks
        for seq, table in self._tables.items():
            length = self._lengths[seq]
            _require(len(table) == -(-length // self.block_size), "table size matches length")
            _require(len(set(table)) == len(table), "no block is mapped twice by one sequence")
            for index, block in enumerate(table):
                expected = min(self.block_size, length - index * self.block_size)
                _require(refs[block] == 0 or fill[block] == expected, "sharers agree on fill")
                refs[block] += 1
                fill[block] = expected
        _require(refs == self._refs, "reference counts equal the number of mappings")
        _require(fill == self._fill, "fill levels match sequence lengths")
        _require(sum(fill) == self.stored_tokens, "stored token counter is exact")
        free = set(self._free)
        _require(len(free) == len(self._free), "free list has no duplicates")
        unmapped = {block for block, count in enumerate(refs) if count == 0}
        _require(free == unmapped, "free blocks are exactly the unmapped blocks")


def _require(condition: bool, invariant: str) -> None:
    if not condition:
        raise AssertionError(f"allocator invariant violated: {invariant}")

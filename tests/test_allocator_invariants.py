"""Randomized and directed tests of the paged allocator."""

import numpy as np
import pytest

from edgeinfer_kv.paged_allocator import BlockCopy, OutOfBlocksError, PagedAllocator

STEPS = 5000


class ShadowMemory:
    """Token-level model: writes unique values through the allocator and reads them back."""

    def __init__(self, blocks: int, block_size: int) -> None:
        self.allocator = PagedAllocator(blocks, block_size)
        self.physical = np.full((blocks, block_size), -1, dtype=np.int64)
        self.logical: dict[int, list[int]] = {}
        self.next_token = 0

    def append(self, seq: int, count: int) -> None:
        start = self.allocator.length(seq)
        copy = self.allocator.append(seq, count)
        if copy is not None:
            self.physical[copy.dst] = self.physical[copy.src]
        for position in range(start, start + count):
            self.physical[self.allocator.translate(seq, position)] = self.next_token
            self.logical[seq].append(self.next_token)
            self.next_token += 1

    def verify(self) -> None:
        """Every sequence reads back exactly what it wrote, so no sharer was corrupted."""
        self.allocator.check_invariants()
        for seq, expected in self.logical.items():
            blocks = self.physical[list(self.allocator.table(seq))].reshape(-1)
            assert blocks[: len(expected)].tolist() == expected


@pytest.mark.parametrize("block_size", [1, 4, 16])
def test_randomized_stress(block_size: int) -> None:
    rng = np.random.default_rng(block_size)
    memory = ShadowMemory(blocks=64, block_size=block_size)
    allocator = memory.allocator
    created = refused = 0
    for _ in range(STEPS):
        live = list(memory.logical)
        action = rng.choice(["create", "append", "fork", "free"], p=[0.15, 0.5, 0.2, 0.15])
        if action == "create" or not live:
            allocator.create(created)
            memory.logical[created] = []
            created += 1
        else:
            seq = int(rng.choice(live))
            if action == "append":
                count = int(rng.integers(0, 4 * block_size + 1))
                state = (allocator.table(seq), allocator.length(seq), allocator.free_blocks)
                if allocator.blocks_needed(seq, count) <= allocator.free_blocks:
                    memory.append(seq, count)
                else:
                    with pytest.raises(OutOfBlocksError):
                        allocator.append(seq, count)
                    after = (allocator.table(seq), allocator.length(seq), allocator.free_blocks)
                    assert after == state
                    refused += 1
            elif action == "fork":
                allocator.fork(seq, created)
                memory.logical[created] = list(memory.logical[seq])
                created += 1
            else:
                allocator.free(seq)
                del memory.logical[seq]
        memory.verify()
    assert refused > 0, "the test must exercise memory exhaustion"
    if block_size > 1:
        assert allocator.cow_copies > 0, "the test must exercise copy-on-write"
    for seq in list(memory.logical):
        allocator.free(seq)
    allocator.check_invariants()
    assert allocator.free_blocks == allocator.num_blocks
    assert allocator.stored_tokens == 0


def test_copy_on_write_only_for_shared_partial_block() -> None:
    allocator = PagedAllocator(num_blocks=8, block_size=4)
    allocator.create("parent")
    allocator.append("parent", 6)
    allocator.fork("parent", "child")
    assert allocator.used_blocks == 2
    full, partial = allocator.table("parent")
    copy = allocator.append("child", 1)
    assert isinstance(copy, BlockCopy)
    assert copy.src == partial
    assert allocator.table("child") == (full, copy.dst)
    # The parent is now the only owner of its last block and may write in place.
    assert allocator.append("parent", 1) is None
    assert allocator.stored_tokens == 4 + 3 + 3


def test_fork_at_block_boundary_needs_no_copy() -> None:
    allocator = PagedAllocator(num_blocks=8, block_size=4)
    allocator.create("parent")
    allocator.append("parent", 8)
    allocator.fork("parent", "child")
    assert allocator.append("child", 1) is None
    assert allocator.cow_copies == 0
    assert allocator.used_blocks == 3


def test_shared_blocks_outlive_the_parent() -> None:
    allocator = PagedAllocator(num_blocks=4, block_size=4)
    allocator.create("parent")
    allocator.append("parent", 7)
    allocator.fork("parent", "child")
    allocator.free("parent")
    allocator.check_invariants()
    assert allocator.used_blocks == 2
    allocator.free("child")
    assert allocator.free_blocks == 4


def test_checker_detects_corruption() -> None:
    allocator = PagedAllocator(num_blocks=4, block_size=4)
    allocator.create("a")
    allocator.append("a", 5)
    allocator._refs[allocator.table("a")[0]] += 1
    with pytest.raises(AssertionError, match="reference counts"):
        allocator.check_invariants()


def test_misuse_is_rejected() -> None:
    allocator = PagedAllocator(num_blocks=2, block_size=4)
    allocator.create("a")
    allocator.append("a", 3)
    with pytest.raises(ValueError, match="already exists"):
        allocator.create("a")
    with pytest.raises(IndexError):
        allocator.translate("a", 3)
    with pytest.raises(ValueError, match="non-negative"):
        allocator.append("a", -1)
    with pytest.raises(ValueError, match="positive"):
        PagedAllocator(0, 4)

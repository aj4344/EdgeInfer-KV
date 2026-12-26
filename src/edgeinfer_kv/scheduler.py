"""Request schedulers: static batching and continuous (iteration-level) batching.

A scheduler owns the waiting queue, the running set and KV memory. The simulator calls
`plan` to obtain the work of the next iteration and `commit` once its duration is known.

Token accounting follows real decoders. Prefilling a prompt samples the first output token,
and each later token first writes the KV entry of its predecessor. A request with p prompt
and g output tokens therefore needs p + g - 1 cached tokens when it finishes.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

from edgeinfer_kv.hardware import StepWork
from edgeinfer_kv.paged_allocator import OutOfBlocksError, PagedAllocator


@dataclass
class Request:
    rid: int
    arrival: float
    prompt: int
    output: int
    generated: int = 0
    first_token: float = -1.0
    finish: float = -1.0
    preemptions: int = 0

    def emit(self, now: float) -> None:
        """Record one output token at time `now`."""
        if self.generated == 0:
            self.first_token = now
        self.generated += 1
        if self.generated == self.output:
            self.finish = now

    @property
    def done(self) -> bool:
        return self.generated >= self.output


class Scheduler(Protocol):
    capacity_tokens: int

    def submit(self, request: Request) -> None: ...

    def has_work(self) -> bool: ...

    def in_system(self) -> int: ...

    def plan(self) -> StepWork: ...

    def commit(self, now: float) -> None: ...

    def memory(self) -> tuple[int, int]:
        """(slots holding KV of unfinished requests, slots claimed) during the current step."""
        ...

    def batch_size(self) -> int: ...


class StaticBatcher:
    """Request-level batching with left-padded prompts and contiguous reservations.

    A batch forms from the head of the queue when the device is idle and holds its memory
    until its longest member finishes. Reservations use the true output lengths, which a
    deployed system would not know.

    With `padded` (the usual rectangular batch) every member costs as much as the longest prompt
    and is computed until the batch ends. Without it, only real tokens of unfinished members are
    charged. Batch formation and memory use are the same in both cases.
    """

    def __init__(self, capacity_tokens: int, max_batch: int, padded: bool = True) -> None:
        self.capacity_tokens = capacity_tokens
        self.max_batch = max_batch
        self.padded = padded
        self.waiting: deque[Request] = deque()
        self.batch: list[Request] = []
        self.padded_prompt = 0
        self.steps_done = 0
        self.steps_total = 0

    def submit(self, request: Request) -> None:
        if request.prompt + request.output - 1 > self.capacity_tokens:
            raise ValueError(f"request {request.rid} exceeds KV capacity")
        self.waiting.append(request)

    def has_work(self) -> bool:
        return bool(self.waiting or self.batch)

    def in_system(self) -> int:
        return len(self.waiting) + sum(not r.done for r in self.batch)

    def _form_batch(self) -> None:
        longest_prompt = longest_output = 0
        while self.waiting and len(self.batch) < self.max_batch:
            head = self.waiting[0]
            prompt = max(longest_prompt, head.prompt)
            output = max(longest_output, head.output)
            if (len(self.batch) + 1) * (prompt + output - 1) > self.capacity_tokens:
                break
            longest_prompt, longest_output = prompt, output
            self.batch.append(self.waiting.popleft())
        self.padded_prompt = longest_prompt
        self.steps_total = longest_output
        self.steps_done = 0

    def plan(self) -> StepWork:
        if not self.batch:
            self._form_batch()
        work = StepWork()
        if not self.padded:
            for request in self.batch:
                if request.generated == 0:
                    work.add(cached=0, new=request.prompt)
                elif not request.done:
                    work.add(cached=request.prompt + request.generated - 1, new=1)
        elif self.steps_done == 0:
            work.add(cached=0, new=self.padded_prompt, count=len(self.batch))
        else:
            cached = self.padded_prompt + self.steps_done - 1
            work.add(cached=cached, new=1, count=len(self.batch))
        return work

    def commit(self, now: float) -> None:
        for request in self.batch:
            if not request.done:
                request.emit(now)
        self.steps_done += 1
        if self.steps_done == self.steps_total:
            self.batch = []

    def memory(self) -> tuple[int, int]:
        live = sum(r.prompt + r.generated for r in self.batch if not r.done)
        claimed = len(self.batch) * (self.padded_prompt + self.steps_total - 1)
        return live, claimed

    def batch_size(self) -> int:
        return sum(not r.done for r in self.batch)


class ContinuousBatcher:
    """Iteration-level batching over the paged allocator, first come first served.

    Every iteration advances all running sequences by one token and prefills newly admitted
    ones. If a running sequence cannot grow, the most recently admitted sequence is preempted:
    its blocks are freed and it is recomputed later.

    `reserve_output` switches to worst-case contiguous reservation: a request is admitted only
    if prompt + reserve_output tokens can be set aside, which isolates the benefit of paging
    from that of iteration-level scheduling. `shared_prefix` tokens at the start of every
    prompt are stored once and mapped copy-on-write when it is positive.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        max_batch: int,
        max_prefill_tokens: int,
        watermark: float,
        reserve_output: int | None = None,
        shared_prefix: int = 0,
    ) -> None:
        self.allocator = PagedAllocator(num_blocks, block_size)
        self.capacity_tokens = num_blocks * block_size
        self.max_batch = max_batch
        self.max_prefill_tokens = max_prefill_tokens
        self.watermark_blocks = int(watermark * num_blocks)
        self.reserve_output = reserve_output
        self.shared_prefix = shared_prefix
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.peak_blocks = 0
        self._prefix_loaded = False

    def _blocks(self, tokens: int) -> int:
        return -(-tokens // self.allocator.block_size)

    def _reservation(self, request: Request) -> int:
        assert self.reserve_output is not None
        return self._blocks(request.prompt + self.reserve_output - 1)

    def submit(self, request: Request) -> None:
        if self.reserve_output is not None:
            if request.output > self.reserve_output:
                raise ValueError(f"request {request.rid} exceeds the output reservation")
            worst = self._reservation(request)
        else:
            # A pinned prefix with a partial last block can cost one extra (copied) block.
            spare = 1 if self.shared_prefix else 0
            worst = self._blocks(request.prompt + request.output - 1) + spare
        if worst > self.allocator.num_blocks:
            raise ValueError(f"request {request.rid} exceeds KV capacity")
        if self.shared_prefix and request.prompt <= self.shared_prefix:
            raise ValueError("prompts must extend the shared prefix")
        self.waiting.append(request)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def in_system(self) -> int:
        return len(self.waiting) + len(self.running)

    def _preempt_last(self) -> None:
        victim = self.running.pop()
        self.allocator.free(victim.rid)
        victim.preemptions += 1
        self.waiting.appendleft(victim)

    def _grow_running(self, work: StepWork) -> bool:
        """Give each running sequence one more slot. Returns True if any was preempted."""
        preempted = False
        index = 0
        while index < len(self.running):
            rid = self.running[index].rid
            cached = self.allocator.length(rid)
            try:
                self.allocator.append(rid, 1)
            except OutOfBlocksError:
                self._preempt_last()
                preempted = True
                continue
            work.add(cached=cached, new=1)
            index += 1
        return preempted

    def _fits(self, request: Request, tokens: int) -> bool:
        if self.reserve_output is not None:
            claimed = sum(self._reservation(r) for r in self.running)
            return claimed + self._reservation(request) <= self.allocator.num_blocks
        # Cached prefix blocks are free of charge except a partial last one, which is copied.
        cached = self.shared_prefix // self.allocator.block_size
        needed = self._blocks(tokens) - (cached if self._prefix_loaded else 0)
        spare = self.watermark_blocks if self.running else 0
        return needed + spare <= self.allocator.free_blocks

    def _admit(self, work: StepWork) -> None:
        prefilled = 0
        while self.waiting and len(self.running) < self.max_batch:
            request = self.waiting[0]
            tokens = request.prompt + request.generated
            fresh = tokens - (self.shared_prefix if self._prefix_loaded else 0)
            if prefilled and prefilled + fresh > self.max_prefill_tokens:
                break
            if not self._fits(request, tokens):
                break
            if self.shared_prefix and not self._prefix_loaded:
                self.allocator.create("prefix")
                self.allocator.append("prefix", self.shared_prefix)
                self._prefix_loaded = True
            if self._prefix_loaded:
                self.allocator.fork("prefix", request.rid)
            else:
                self.allocator.create(request.rid)
            self.allocator.append(request.rid, tokens - self.allocator.length(request.rid))
            work.add(cached=tokens - fresh, new=fresh)
            prefilled += fresh
            self.running.append(self.waiting.popleft())

    def plan(self) -> StepWork:
        work = StepWork()
        preempted = self._grow_running(work)
        if not preempted:
            self._admit(work)
        self.peak_blocks = max(self.peak_blocks, self.allocator.used_blocks)
        return work

    def commit(self, now: float) -> None:
        for request in self.running:
            request.emit(now)
            if request.done:
                self.allocator.free(request.rid)
        self.running = [r for r in self.running if not r.done]

    def memory(self) -> tuple[int, int]:
        if self.reserve_output is not None:
            claimed = sum(self._reservation(r) for r in self.running)
        else:
            claimed = self.allocator.used_blocks
        return self.allocator.stored_tokens, claimed * self.allocator.block_size

    def batch_size(self) -> int:
        return len(self.running)

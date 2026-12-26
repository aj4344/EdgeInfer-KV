"""Model and accelerator specifications with an analytical (Roofline) step-time model.

Peak compute and memory bandwidth are published figures. The efficiency factors, reserved
memory and per-iteration overhead are modeling assumptions. Durations produced here are
estimates from equations, not measurements taken on a physical device.
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = 1024**3


@dataclass(frozen=True)
class ModelSpec:
    """Decoder-only transformer with grouped-query attention and a gated MLP."""

    name: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    tied_embeddings: bool
    weight_bytes_per_param: float
    kv_bytes_per_element: int = 2

    @property
    def layer_matmul_params(self) -> int:
        """Parameters used in matrix products in one layer (norm gains excluded)."""
        q_and_o = 2 * self.hidden * self.heads * self.head_dim
        k_and_v = 2 * self.hidden * self.kv_heads * self.head_dim
        return q_and_o + k_and_v + 3 * self.hidden * self.ffn

    @property
    def params(self) -> int:
        """Exact parameter count, including norm gains and embeddings."""
        embeddings = self.vocab * self.hidden * (1 if self.tied_embeddings else 2)
        norms = 2 * self.hidden * self.layers + self.hidden
        return self.layers * self.layer_matmul_params + norms + embeddings

    @property
    def weight_bytes(self) -> float:
        return self.params * self.weight_bytes_per_param

    @property
    def weight_bytes_read(self) -> float:
        """Weight traffic of one iteration: every layer once, plus the output projection."""
        matmul = self.layers * self.layer_matmul_params + self.vocab * self.hidden
        return matmul * self.weight_bytes_per_param

    @property
    def kv_bytes_per_token(self) -> int:
        """2 (K and V) x layers x KV heads x head dimension x bytes per element."""
        return 2 * self.layers * self.kv_heads * self.head_dim * self.kv_bytes_per_element


@dataclass(frozen=True)
class HardwareSpec:
    """Published peak rates together with explicit derating assumptions."""

    name: str
    device: str
    memory_bytes: int
    reserved_bytes: int
    bandwidth: float  # bytes/s, published
    peak_flops: float  # dense FP16 FLOP/s, published
    compute_efficiency: float = 0.5  # assumption
    memory_efficiency: float = 0.8  # assumption
    overhead_s: float = 0.002  # assumption, per iteration


@dataclass
class StepWork:
    """Work of one engine iteration, accumulated over the sequences it advances."""

    new_tokens: int = 0
    attended_pairs: int = 0
    kv_read_tokens: int = 0
    kv_write_tokens: int = 0
    sampled: int = 0

    def add(self, cached: int, new: int, count: int = 1) -> None:
        """Add `count` sequences that each process `new` tokens after `cached` cached ones."""
        self.new_tokens += count * new
        self.attended_pairs += count * (new * cached + new * (new + 1) // 2)
        self.kv_read_tokens += count * cached
        self.kv_write_tokens += count * new
        self.sampled += count


@dataclass(frozen=True)
class Platform:
    """A model deployed on a device: KV memory budget and iteration time."""

    hardware: HardwareSpec
    model: ModelSpec

    @property
    def kv_budget_bytes(self) -> float:
        budget = self.hardware.memory_bytes - self.hardware.reserved_bytes - self.model.weight_bytes
        if budget <= 0:
            raise ValueError(f"{self.model.name} does not fit on {self.hardware.name}")
        return budget

    def num_blocks(self, block_size: int) -> int:
        return int(self.kv_budget_bytes // (block_size * self.model.kv_bytes_per_token))

    def flops(self, work: StepWork) -> float:
        """Dense products (2 per parameter), attention (4 per head-dim per pair), logits."""
        m = self.model
        dense = 2.0 * m.layers * m.layer_matmul_params * work.new_tokens
        attention = 4.0 * m.layers * m.heads * m.head_dim * work.attended_pairs
        logits = 2.0 * m.hidden * m.vocab * work.sampled
        return dense + attention + logits

    def traffic_bytes(self, work: StepWork) -> float:
        kv = (work.kv_read_tokens + work.kv_write_tokens) * self.model.kv_bytes_per_token
        return self.model.weight_bytes_read + kv

    def compute_time(self, work: StepWork) -> float:
        return self.flops(work) / (self.hardware.compute_efficiency * self.hardware.peak_flops)

    def memory_time(self, work: StepWork) -> float:
        return self.traffic_bytes(work) / (
            self.hardware.memory_efficiency * self.hardware.bandwidth
        )

    def step_time(self, work: StepWork) -> float:
        """Roofline estimate: the slower of compute and memory, plus a fixed overhead."""
        return max(self.compute_time(work), self.memory_time(work)) + self.hardware.overhead_s


LLAMA_3_2_3B_INT8 = ModelSpec(
    name="Llama-3.2-3B (INT8 weights, FP16 KV)",
    layers=28,
    hidden=3072,
    heads=24,
    kv_heads=8,
    head_dim=128,
    ffn=8192,
    vocab=128256,
    tied_embeddings=True,
    weight_bytes_per_param=1.0,
)

LLAMA_3_1_8B_FP16 = ModelSpec(
    name="Llama-3.1-8B (FP16 weights, FP16 KV)",
    layers=32,
    hidden=4096,
    heads=32,
    kv_heads=8,
    head_dim=128,
    ffn=14336,
    vocab=128256,
    tied_embeddings=False,
    weight_bytes_per_param=2.0,
)

EDGE_8GB = HardwareSpec(
    name="Edge-8GB",
    device="NVIDIA Jetson Orin Nano Super 8GB",
    memory_bytes=8 * GIB,
    reserved_bytes=2 * GIB,  # assumption: operating system and runtime share this memory
    bandwidth=102e9,
    peak_flops=17e12,
)

L4_24GB = HardwareSpec(
    name="L4-24GB",
    device="NVIDIA L4 24GB",
    memory_bytes=24 * GIB,
    reserved_bytes=24 * GIB // 10,  # assumption: 10% held back for runtime buffers
    bandwidth=300e9,
    peak_flops=121e12,
)

PLATFORMS: dict[str, Platform] = {
    "edge": Platform(EDGE_8GB, LLAMA_3_2_3B_INT8),
    "l4": Platform(L4_24GB, LLAMA_3_1_8B_FP16),
}

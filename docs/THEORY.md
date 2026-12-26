# Theory

Notation: a sequence holds *n* cached tokens, blocks hold *B* tokens, and a model has *L*
layers, *H* query heads, *H*<sub>kv</sub> key/value heads, head dimension *d* and *b* bytes per
cached element.

## 1. KV-cache size

Each layer stores one key and one value vector per KV head and token, so one token occupies

    kv_bytes = 2 * L * H_kv * d * b.

Grouped-query attention reduces this by a factor *H* / *H*<sub>kv</sub> relative to one KV head
per query head. With *b* = 2 (FP16):

| Model | L | H | H_kv | d | Bytes per token |
|---|---|---|---|---|---|
| Llama-3.2-3B | 28 | 24 | 8 | 128 | 114,688 (112 KiB) |
| Llama-3.1-8B | 32 | 32 | 8 | 128 | 131,072 (128 KiB) |

## 2. Fragmentation

**Paged allocation.** A sequence of *n* ≥ 1 tokens uses ceil(*n*/*B*) blocks. Its waste is

    W(n) = B * ceil(n/B) - n = (-n) mod B,   so   0 <= W(n) <= B - 1.

Only the last block can be partly empty, so waste per sequence is bounded by a constant that
does not depend on *n*. Memory utilization satisfies n / (n + W) >= n / (n + B - 1). Any free
block can serve any sequence, so there is no external fragmentation.

If *n* mod *B* is uniform, then E[W] = (*B* - 1)/2 and the aggregate wasted fraction is
approximately ((*B* - 1)/2) / (E[*n*] + (*B* - 1)/2). Experiment 1 compares this estimate with
the Azure traces. It is an approximation: real lengths need not have uniform remainders.

**Contiguous reservation.** If the output length is unknown, a contiguous slot must hold
*p* + *G* - 1 tokens, where *p* is the prompt length and *G* the largest permitted output. A
request that stops after *g* tokens wastes *G* - *g* slots, which grows with *G* and is not
bounded by any allocator parameter.

**Static batching.** A batch of *k* left-padded requests holds k * (max *p* + max *g* - 1) slots
until its longest member finishes. Waste comes from padding, from output that is reserved but
not yet produced, and from members that have finished but whose slots are not released.

## 3. Copy-on-write prefix sharing

Let *k* sequences share a prefix of *S* tokens and append private parts of u_1, ..., u_k ≥ 1
tokens. Without sharing they use

    M_private = sum_i ceil((S + u_i) / B)

blocks. With sharing, the prefix is stored once, in ceil(*S*/*B*) blocks. The floor(*S*/*B*) full
blocks are never written again and remain shared. If *S* is not a multiple of *B*, the partial
last block is copied by each sequence on its first append. Hence

    M_shared = ceil(S/B) + sum_i ( ceil((S + u_i)/B) - floor(S/B) ),
    M_private - M_shared = k * floor(S/B) - ceil(S/B).

For *k* = 1 the difference is 0 when *B* divides *S* and -1 otherwise: the pinned prefix costs one
extra block and nothing is gained. For *k* ≥ 2 and *S* ≥ *B* the difference is never negative.

**Isolation.** Appending writes only at position *n*. If *n* mod *B* = 0 the write goes to a newly
allocated block with reference count 1. Otherwise it goes to the last block, which is first
copied if its reference count exceeds 1. No write therefore reaches a block with more than one
owner, and no sequence can observe a write made by another. Full blocks are immutable, so at
most one copy is made per fork. `check_invariants` verifies the bookkeeping behind this argument:

1. every block's reference count equals the number of tables that map it;
2. the free list is exactly the set of unmapped blocks, without duplicates;
3. a table of a sequence of length *n* has ceil(*n*/*B*) distinct entries;
4. sequences that share a block agree on how many of its slots are filled.

## 4. Online softmax over blocks

For one query and head let s_i be the scaled scores and v_i the values, split into blocks
B_1, ..., B_J. Define over the first *j* blocks

    m_j = max s_i,   z_j = sum exp(s_i - m_j),   o_j = sum exp(s_i - m_j) * v_i.

**Claim.** Starting from m_0 = -inf, z_0 = 0, o_0 = 0, the update

    m_j = max(m_{j-1}, max_{i in B_j} s_i)
    z_j = z_{j-1} * exp(m_{j-1} - m_j) + sum_{i in B_j} exp(s_i - m_j)
    o_j = o_{j-1} * exp(m_{j-1} - m_j) + sum_{i in B_j} exp(s_i - m_j) * v_i

maintains the definitions, and o_J / z_J equals softmax attention over all tokens.

**Proof.** The statement for m_j is immediate. Assume it holds for z_{j-1}. Then

    z_{j-1} * exp(m_{j-1} - m_j) = sum_{i in B_1..B_{j-1}} exp(s_i - m_{j-1} + m_{j-1} - m_j)
                                 = sum_{i in B_1..B_{j-1}} exp(s_i - m_j),

and adding the terms of B_j gives z_j. The argument for o_j is identical. For *j* = 1 the decay
factor is exp(-inf) = 0 and the previous terms vanish. After the last block,

    o_J / z_J = sum exp(s_i - m_J) v_i / sum exp(s_i - m_J) = sum exp(s_i) v_i / sum exp(s_i),

because exp(-m_J) cancels. ∎

Every exponent is at most 0, so weights lie in [0, 1] and cannot overflow, and z_j ≥ 1, so the
division is well conditioned. The result is exact in real arithmetic. In floating point the
order of additions differs from the contiguous version, which leaves rounding differences.
Physical block addresses never enter the arithmetic, so placement cannot change the result.

## 5. Step-time model

One iteration advances a set of sequences. A sequence with *c* cached tokens that processes *t*
new ones attends to

    pairs(c, t) = sum_{i=1..t} (c + i) = t*c + t*(t + 1)/2

query/key pairs per head. This covers prefill (*c* = 0, or *c* = *S* after a shared prefix) and
decoding (*t* = 1). Summing over sequences gives T new tokens, P pairs, R cached tokens read and
q sampled tokens.

**Compute.** A matrix-vector product costs two operations per parameter. For each head and pair
the inner product and the weighted sum of values cost 2*d* operations each:

    F = 2 * N_mat * T + 4 * L * H * d * P + 2 * D * V * q,

where N_mat counts the attention and MLP matrix parameters, *D* is the hidden size and *V* the
vocabulary size. Logits are computed only for sampled positions.

**Memory traffic.** Each matrix is streamed once per iteration, cached entries are read and new
ones written:

    Q = weight_bytes_read + (R + T) * kv_bytes.

**Duration.** With peak rates F_peak and W_peak and efficiency factors e_c and e_m,

    t_step = max( F / (e_c * F_peak), Q / (e_m * W_peak) ) + t_0.

This is the Roofline model applied to a whole iteration. Decoding is limited by bandwidth: the
weights are read once whatever the batch size, so larger batches spread that cost over more
tokens. Prefill is limited by compute, and batching prompts does not make it cheaper per token.

## 6. Little's law on a finite horizon

Let N(t) be the number of requests in the system and suppose it is empty before 0 and after *T*.
Each of the *n* requests contributes its sojourn time W_i to the integral of N(t), hence

    integral of N(t) dt = sum_i W_i,   or   L = (n / T) * mean(W) = lambda * W,

exactly, with no assumption about arrivals or service order. The simulator accumulates the
left side in its event loop and computes the right side from request timestamps, so agreement
checks the simulator's bookkeeping. It says nothing about the realism of the step-time model.

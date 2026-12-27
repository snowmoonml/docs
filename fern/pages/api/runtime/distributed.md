---
title: "CUDA process groups and distributed training"
---

```lua
sm.distributed.unique_id()
sm.distributed.init(options)
ProcessGroup:replicate(model)
ProcessGroup:shard(model)
ProcessGroup:all_reduce(value, options)
ProcessGroup:all_gather(value)
ProcessGroup:all_to_all(value)
ProcessGroup:reduce_scatter(value, options)
ProcessGroup:gather(value, options)
ProcessGroup:send(value, peer)
ProcessGroup:recv(peer, shape, options)
ProcessGroup:barrier()
ProcessGroup:broadcast(value, options)
ProcessGroup:context_parallel(options)
ProcessGroup:close()
ProcessGroup:abort()
ContextParallel:rank()
ContextParallel:size()
ContextParallel:partition()
ContextParallel:attention(query, key, value, options)
Replica:sync_gradients()
ShardedModule:parameters()
ShardedModule:named_parameters()
ShardedModule:backward(fn, ...)
ShardedModule:evaluate(fn, ...)
ShardedModule:state_dict()
ShardedModule:global_state_dict()
ShardedModule:prepare_load_state_dict(state)
ShardedModule:load_state_dict(state)
ShardedModule:global_optimizer_state_dict(optimizer)
ShardedModule:prepare_load_optimizer_state_dict(optimizer, state)
ShardedModule:load_optimizer_state_dict(optimizer, state)
ShardedModule:publish_global_checkpoint(path, optimizer, options)
ShardedModule:load_global_checkpoint(path, optimizer)
```

Run one LuaJIT process per GPU and set each process's
`CUDA_VISIBLE_DEVICES` before initialization. Install NCCL 2.19 or newer.
Rank zero creates an ID with `unique_id()` and shares it through your job
launcher. Every process calls `init({ id = id, rank = rank, size = size })`
using zero-based ranks.

| Method | Training contract |
| --- | --- |
| `all_reduce` | Reduces a contiguous CUDA tensor in place across ranks inside `sm.no_grad`; `options.op` is `sum` (default), `average`, `product`, `max`, or `min` for float32/float64/int32/int64/bfloat16 tensors. Bumps the tensor version after the collective. |
| `all_gather` | Gathers equal-shaped contiguous CUDA tensors from every rank into a new tensor with a leading rank dimension `{size, ...shape}` inside `sm.no_grad`; preserves dtype and returns a fresh tensor. |
| `all_to_all` | Exchanges contiguous CUDA chunks whose leading dimension equals the group size inside `sm.no_grad`: rank `r` sends input chunk `p` to rank `p` and returns a new rank-major tensor whose chunk `p` is rank `p`'s chunk `r`. Preserves dtype and shape. |
| `reduce_scatter` | Reduces chunks of a contiguous CUDA tensor whose leading dimension equals the group size inside `sm.no_grad`; `options.op` is `sum` (default), `average`, or `product`. Returns a new local tensor containing rank `r`'s reduced chunk with the leading dimension removed. |
| `gather` | Gathers equal-shaped contiguous CUDA tensors from every rank inside `sm.no_grad`; `options.root` (default `0`) receives a new rank-major tensor `{size, ...shape}` while other ranks return `nil`. |
| `send` / `recv` | Point-to-point transfer of contiguous CUDA tensor data between distinct ranks inside `sm.no_grad`. `send` returns the input tensor; `recv(peer, shape, options)` allocates a new CUDA tensor with `options.dtype` (default `float32`). Matching sends/receives must agree on element count and dtype. |
| `barrier` | Synchronizes all ranks inside `sm.no_grad` with an internal control collective and returns the process group. |
| `broadcast` | Broadcasts a contiguous CUDA tensor from `options.root` (default `0`) in place inside `sm.no_grad`; supports any contiguous writable CUDA dtype and bumps the tensor version. |
| `replicate` | Broadcasts model parameters and persistent buffers from rank zero. Every worker keeps a full model and optimizer. Call `sync_gradients` after local backward and before clipping or stepping. Gradients are averaged across ranks. |
| `shard` | Partitions parameters and optimizer state across ranks. Give the optimizer `sharded:parameters()`. Pass a loss callback and local batch to `sharded:backward`. The callback receives the materialized model. Full weights, activations, and temporary gradients still need to fit during the call. `global_state_dict()` gathers full parameters/buffers with a topology-independent schema for resharding through `load_state_dict`; rank-sharded `state_dict()` remains strict about rank/world size. `global_optimizer_state_dict(optimizer)` gathers optimizer state tables keyed by parameter name with full-length tensors, and `prepare_load_optimizer_state_dict`/`load_optimizer_state_dict` slice them into rank-local shards for another topology; scalar optimizer fields are preserved and supported tensor fields must match the parameter shard shape (elementwise optimizers such as AdamW). |
| `context_parallel` | Creates a sequence-parallel attention object for CUDA tensor shards along the time axis. `mode = "ring"` (default) uses point-to-point ring exchanges and online-softmax merging; `mode = "all_gather"` gathers full K/V with a reduce-scatter backward. `partition = "contiguous"` (default) assigns one contiguous shard per rank in rank order; `partition = "zigzag"` assigns each rank the two equal halves `r` and `2 * size - 1 - r` packed consecutively along local time for balanced causal work. Zigzag partitions require even local time and work in both `ring` and `all_gather` modes. |

Use identical collective ordering on every rank. With disjoint equally
weighted batches, `replica:sync_gradients()` averages local mean gradients to
the global mean. For unequal local active-target counts, normalize each rank's
mean loss by `world_size * local_denominator / global_denominator` before
backward (or accumulate unnormalized `cross_entropy(reduction = "parts")`
numerator gradients and scale after synchronization); ranks with zero active
targets still participate in the same collectives. An all-masked update
(`zero_grad()` followed by `sync_gradients()` on all ranks) leaves gradients
absent and skips the optimizer update by common agreement. A launcher should
stop the remaining workers when a rank fails. Close on successful completion
and abort on errors. A sharded checkpoint is rank-specific. Save one file per
rank at the same completed update and restore into the same rank, world size,
and model schema.

Call `publish_global_checkpoint` and `load_global_checkpoint` on every rank.
Publication writes one atomic checkpoint from rank zero. During restore every
rank must read the same saved checkpoint. Both components must pass validation
on every rank before any rank applies its prepared state. If an error occurs
during application, restart from a fresh process.

Global optimizer snapshots identify group membership by parameter name.
When the world size changes, each rank rebuilds its local group counts from
the shards it owns. Keep group order, learning rates, and other group
settings consistent across ranks. Legacy snapshots without named group
membership still use their recorded group counts during restore.

The two-GPU verification command is `make test-cuda-distributed`. Context
parallel verification is `make test-cuda-context-parallel` (set
`SNOWMOON_CP_RANKS=4` and expose four GPUs to exercise four-way ring rotation).
The Stage 4 benchmark `benchmarks/stage4/context_parallel.lua` supports both
`SNOWMOON_CP_MODE=ring` (default) and `SNOWMOON_CP_MODE=all_gather`, along with
`SNOWMOON_CP_PARTITION=contiguous|zigzag`, and reports `mode=` and
`partition=` in each result line. `local_score_bytes` is the logical size of
one dense score tensor for the selected implementation. The zigzag all-gather
mode uses global query and key lengths for that estimate. The CUDA allocator
counters report allocated and reserved bytes before the timed steps and
their measured peaks across those steps.
Set `SNOWMOON_CP_WARMUP` and `SNOWMOON_CP_UPDATES` to control the warmup
and timed optimizer updates (defaults 3 and 15). Each context starts with
a fresh model and optimizer. The median `collective_wait_ms` measures host
wall time inside explicit NCCL waits and ring exchanges. It can include
earlier work on the same stream.

## Context-parallel attention

`local cp = group:context_parallel({ mode = "ring" })` returns a context
parallel object. `cp:attention(query, key, value, options)` takes local
`[batch, heads, local_time, depth]` query and `[batch, kv_heads, local_time,
depth]` key/value tensors. With `partition = "contiguous"` (default), equal
contiguous time shards are assigned in rank order. With `partition = "zigzag"`,
the local time axis must be even: rank `r` packs the global chunk `r` followed
by chunk `2 * size - 1 - r` (each `local_time / 2` tokens), balancing causal
attention work across head and tail ranks. Zigzag requires the local query,
key, value, and `document_ids` shards in that same local order, and is
available in both ring and all-gather modes. `cp:rank()`, `cp:size()`, and
`cp:partition()` report the shard coordinates and partition. GQA
(`heads % kv_heads == 0`) is supported. `options` accepts `causal` (default `true`), `scale` (default
`1 / sqrt(depth)`), `window_size` (positive exact integer; requires causal
attention), `sink_tokens` (non-negative exact integer; requires
`window_size`), `document_ids` (local `[batch, local_time]`
int32/int64 CUDA tensor of non-negative exact document IDs), `dropout`
(attention-weight dropout probability in `[0, 1)`) and `seed` (unsigned
32-bit integer required when `dropout > 0`), and
`attention_mask` (a global mask matching the input dtype and CUDA device
with shape `[time, time]`, `[batch, time, time]`, or
`[batch, head_dim, time, time]` where `time` is the full global sequence
length and `head_dim` is `1` (shared) or the number of query heads; zero marks
allowed positions and nonzero blocks them), and `attention_bias` (also accepted
as `bias`) — an additive global score bias with the same dtype/device and
broadcastable shapes as the mask, added to scores before masking. Biases may be
constant or require gradients. Differentiable biases return a rank-local
gradient contribution for the rank's local query rows (reducing across
broadcast batch/head axes when the bias is shared); sum/all-reduce the bias
gradient across context-parallel ranks together with the replicated model
gradient reduction before the optimizer step. Per-head masks and biases are
reshaped to `[batch, kv_heads, groups, time, time]` for GQA in ring mode and
passed directly to SDPA in all-gather mode. The user mask is composed with causal,
sliding-window, sink, and document masks per block; in ring mode only the
relevant local/remote query/key block is sliced, while all-gather mode slices
the local query rows.
`document_ids` are all-gathered across ranks in global time order (the
collective uses NCCL int32/int64 support; zigzag ranks are reordered into
original global order before masking) and composed with causal/window/sink
masks per block; ID `0` marks rows blocked from every key (zero output and
`-inf` LSE, including across ring merging). Mask boundaries may cross rank
shards. Both `mode = "ring"` and `mode = "all_gather"` support `float32` and
`float64` for contiguous shards. Zigzag ring mode supports causal/non-causal
attention, explicit scale, windows/sinks, user masks, document IDs,
differentiable biases, and deterministic dropout; bias gradients scatter back
to global query/key positions so the returned rank-local global bias gradient
matches the contiguous path.

Ring attention exchanges each rank's key/value block around the ring, applies
causal/scope block masking, and merges block outputs with online log-sum-exp
statistics. With `window_size`/`sink_tokens`, each ring block builds a global
query/key-position mask; partial or fully masked rows contribute zero output
and `-inf` log-sum-exp without producing NaNs. Its custom backward recomputes
blocks and rotates key/value gradients around the ring so each owner receives
the full summed gradient. The all-gather mode uses a differentiable all-gather
and reduce-scatter backward around `scaled_dot_product_attention` and forwards
the same scope options. For zigzag shards, all-gather mode reorders the local
query, key, and value shards into global time order before running full
`scaled_dot_product_attention` (with global user masks, document masks, biases,
window/sink, and dropout) and selects the rank's local zigzag query rows; its
custom backward reorders full gradients into zigzag rank blocks before
reduce-scatter so query/key/value gradients match the contiguous path. Ranks
check local validation status, mode, partition, shapes, and dtypes before
exchanging attention tensors. Supply document IDs on every
rank when using document masking, with the same integer dtype. Both modes
are eager-only and first-order distributed paths (JIT,
`sm.vmap`, JVP, and higher-order reverse mode are not supported).

The Llama example accepts `model(ids, { context_parallel = cp })` for local
time slices and uses the local rank's global RoPE position offset (or explicit
local `position_ids`); for `partition = "zigzag"` it builds the two-half local
RoPE positions automatically. It also accepts `document_ids` shaped `[batch, local_time]`
to apply the context-parallel document mask and a global `attention_mask`
(shape `[batch, global_time, global_time]` or a shared 2D/4D equivalent);
`document_ids` requires `context_parallel`. Neither can be combined with
`caches`. Model parameters are replicated across the context parallel
ranks; call `replica:sync_gradients()` after local backward and before
optimizer steps, exactly as in data-parallel training. For example, shard a
`[batch, global_time]` sequence into equal contiguous local slices per rank and
compute a local cross-entropy loss. Averaging local mean-loss gradients
yields the global mean gradient when each rank has the same effective loss
denominator. For uneven supervision, use a shared global denominator as
described above. Run context-parallel backward on every rank when the global
denominator is positive so each rank participates in the gradient exchanges.

Attention-weight dropout applies deterministic masks: all-gather mode forwards
`dropout`/`seed` to SDPA over the local query rows and full key sequence, while
ring mode uses a deterministic per-key-block seed (`seed + block` modulo
`2^32`) applied after each block softmax before online merge, with backward
recomputing the same masks. The seed is rank-local. The same seed and tensor
shape reuse mask positions across query ranks in all-gather mode and for the
same key block in ring mode. Derive distinct per-rank seeds when training
with dropout and preserve that derivation for restart. Replay is defined for
the same mode and topology. Current scope
limits: attention bias is an eager first-order differentiable additive tensor
(gradients are local query-row contributions), a fused ring CUDA kernel is not
implemented, and context-parallel attention remains an `O(local_time^2)`
per-block correctness-first path. Document IDs are gathered
once per attention call (each Llama layer performs an all-gather of the small
ID tensor), so large layer counts add collective overhead; ID masking is
Lua/tensor-built per block rather than fused. With
`window_size`/`sink_tokens`, ring mode builds per-block masks from global
positions in Lua/tensor operations, so scope-enabled ring attention is slower
than the unmasked path. The per-block score tensor is `O(local_time^2)` per
rank and ring exchange is orchestrated from Lua, so this is a
correctness-first context-parallel implementation rather than a fused 128k
production kernel. Reproducible tests cover two- and four-rank ring and
all-gather parity with causal, noncausal, scale, sliding-window, sink, user
attention-mask, attention-bias, and document-ID options, GQA, float32/float64 gradients, a
256-local-token (512–1024 global-token) attention case, integrated Llama
training steps including global attention masks, and zigzag partition parity
in both ring and all-gather modes for causal/non-causal, scope, user-mask,
bias-gradient, document-ID, dropout, and Llama training/document cases.
[Training examples and limitations](https://github.com/snowmoonml/snowmoonml/blob/main/DESIGN.md#cuda-data-parallel-training)

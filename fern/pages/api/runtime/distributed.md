---
title: "CUDA process groups and distributed training"
---

```lua
sm.distributed.unique_id()
sm.distributed.init(options)
ProcessGroup:replicate(model)
ProcessGroup:shard(model)
ProcessGroup:context_parallel(options)
ProcessGroup:close()
ProcessGroup:abort()
ContextParallel:rank()
ContextParallel:size()
ContextParallel:attention(query, key, value, options)
Replica:sync_gradients()
ShardedModule:parameters()
ShardedModule:named_parameters()
ShardedModule:backward(fn, ...)
ShardedModule:evaluate(fn, ...)
ShardedModule:state_dict()
ShardedModule:prepare_load_state_dict(state)
ShardedModule:load_state_dict(state)
```

Run one LuaJIT process per GPU and set each process's
`CUDA_VISIBLE_DEVICES` before initialization. Install NCCL 2.19 or newer.
Rank zero creates an ID with `unique_id()` and shares it through your job
launcher. Every process calls `init({ id = id, rank = rank, size = size })`
using zero-based ranks.

| Method | Training contract |
| --- | --- |
| `replicate` | Broadcasts model parameters and persistent buffers from rank zero. Every worker keeps a full model and optimizer. Call `sync_gradients` after local backward and before clipping or stepping. Gradients are averaged across ranks. |
| `shard` | Partitions parameters and optimizer state across ranks. Give the optimizer `sharded:parameters()`. Pass a loss callback and local batch to `sharded:backward`. The callback receives the materialized model. Full weights, activations, and temporary gradients still need to fit during the call. |
| `context_parallel` | Creates a sequence-parallel attention object for contiguous CUDA tensor shards along the time axis. `mode = "ring"` (default) uses point-to-point ring exchanges and online-softmax merging; `mode = "all_gather"` gathers full K/V with a reduce-scatter backward. |

Use disjoint, equally weighted batches and identical collective ordering.
A launcher should stop the remaining workers when a rank fails. Close on
successful completion and abort on errors. A sharded checkpoint is
rank-specific. Save one file per rank at the same completed update and
restore into the same rank, world size, and model schema.

The two-GPU verification command is `make test-cuda-distributed`. Context
parallel verification is `make test-cuda-context-parallel` (set
`SNOWMOON_CP_RANKS=4` and expose four GPUs to exercise four-way ring rotation).

## Context-parallel attention

`local cp = group:context_parallel({ mode = "ring" })` returns a context
parallel object. `cp:attention(query, key, value, options)` takes local
`[batch, heads, local_time, depth]` query and `[batch, kv_heads, local_time,
depth]` key/value tensors. Equal contiguous time shards are assigned in rank
order; `cp:rank()` and `cp:size()` report the shard coordinates. GQA
(`heads % kv_heads == 0`) is supported. `options` accepts `causal` (default `true`), `scale` (default
`1 / sqrt(depth)`), `window_size` (positive exact integer; requires causal
attention), `sink_tokens` (non-negative exact integer; requires
`window_size`), and `document_ids` (local `[batch, local_time]` int32/int64
CUDA tensor of non-negative exact document IDs). `document_ids` are all-gathered
across ranks in time order (the collective uses NCCL int32/int64 support) and
composed with causal/window/sink masks per block; ID `0` marks rows blocked from
every key (zero output and `-inf` LSE, including across ring merging). Mask
boundaries may cross rank shards. `mode = "ring"` supports `float32` and
`float64`; `mode = "all_gather"` supports `float32`.

Ring attention exchanges each rank's key/value block around the ring, applies
causal/scope block masking, and merges block outputs with online log-sum-exp
statistics. With `window_size`/`sink_tokens`, each ring block builds a global
query/key-position mask; partial or fully masked rows contribute zero output
and `-inf` log-sum-exp without producing NaNs. Its custom backward recomputes
blocks and rotates key/value gradients around the ring so each owner receives
the full summed gradient. The all-gather mode uses a differentiable all-gather
and reduce-scatter backward around `scaled_dot_product_attention` and forwards
the same scope options. Both are eager-only and first-order distributed paths
(JIT, `sm.vmap`, JVP, and higher-order reverse mode are not supported).

The Llama example accepts `model(ids, { context_parallel = cp })` for local
time slices and uses the local rank's global RoPE position offset (or explicit
local `position_ids`). It also accepts `document_ids` shaped `[batch, local_time]`
to apply the context-parallel document mask; `document_ids` requires
`context_parallel` and cannot be combined with `caches` or `attention_mask`. Model parameters are replicated across the context parallel
ranks; call `replica:sync_gradients()` after local backward and before
optimizer steps, exactly as in data-parallel training. For example, shard a
`[batch, global_time]` sequence into equal contiguous local slices per rank and
compute a local cross-entropy loss; averaging local mean-token losses over the
context parallel group yields the global token mean gradient.

Current scope limits: no general user attention masks/bias/dropout, zigzag/
head-tail load balancing, or fused ring CUDA kernel. Document IDs are gathered
once per attention call (each Llama layer performs an all-gather of the small
ID tensor), so large layer counts add collective overhead; ID masking is
Lua/tensor-built per block rather than fused. With
`window_size`/`sink_tokens`, ring mode builds per-block masks from global
positions in Lua/tensor operations, so scope-enabled ring attention is slower
than the unmasked path. The per-block score tensor is `O(local_time^2)` per
rank and ring exchange is orchestrated from Lua, so this is a
correctness-first context-parallel implementation rather than a fused 128k
production kernel. Reproducible tests cover two- and four-rank ring and
all-gather parity with causal, noncausal, scale, sliding-window and sink
options, GQA, float32/float64 gradients, a 256-local-token (512–1024
global-token) attention case, and integrated Llama training steps.
[Training examples and limitations](https://github.com/snowmoonml/snowmoonml/blob/main/DESIGN.md#cuda-data-parallel-training)

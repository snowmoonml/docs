---
title: "CUDA process groups and distributed training"
---

```lua
sm.distributed.unique_id()
sm.distributed.init(options)
ProcessGroup:replicate(model)
ProcessGroup:shard(model)
ProcessGroup:close()
ProcessGroup:abort()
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

Use disjoint, equally weighted batches and identical collective ordering.
A launcher should stop the remaining workers when a rank fails. Close on
successful completion and abort on errors. A sharded checkpoint is
rank-specific. Save one file per rank at the same completed update and
restore into the same rank, world size, and model schema.

The two-GPU verification command is `make test-cuda-distributed`.
[Training examples and limitations](https://github.com/snowmoonml/snowmoonml/blob/main/DESIGN.md#cuda-data-parallel-training)

---
title: "Parallel loading and prefetch"
---

```lua
local loader = sm.data.prefetch(source, {
    map = "project.load_batch",
    map_id = "decode-v1",
    workers = 2,
})
Prefetch:reset()
Prefetch:state_dict()
Prefetch:prepare_load_state_dict(state)
Prefetch:load_state_dict(state)
local inputs, targets = loader()
loader:close()
```

Wraps a checkpointable source loader. The source emits a batch of
descriptors or records, and a worker maps each batch in a separate LuaJIT
process. Heavy I/O and collation belong in the worker mapping function.
On macOS and Linux, multiple workers can prepare batches while the main
process trains. Batches are delivered in source order.

| Option | Default | Meaning |
| --- | --- | --- |
| `map` | Required | Lua module name. The module must return a function that takes the source batch arguments. |
| `map_id` | The module name | Stable mapping recipe identity. Change it when the mapping semantics change. |
| `workers` | `1` | Number of workers. Each worker has at most one batch in flight. |
| `max_batch_bytes` | 64 MiB | Maximum encoded size for each worker request or result. |
| `timeout_ms` | Unlimited | Maximum socket wait for worker I/O. |
| `runner` | Current LuaJIT executable | Worker executable when automatic detection is unavailable. |

Inputs and outputs can contain CPU tensors and plain checkpoint data.
Tensor values cross the worker boundary in contiguous form. Transfer
inputs to CUDA in the training process. The first mapping result must
be non-nil. Additional return positions can contain nil.

## Restart and lifecycle

Save the prefetch loader alongside the model and optimizer. Its
`state_dict()` contains the source cursor after the last delivered batch.
Loading a checkpoint discards queued work and regenerates future batches.
You can change the worker count on resume. Keep the mapping reproducible
from its inputs and use explicit keys for randomized augmentation.

The loader owns advancement of the source while in use. A failed batch
raises an error without advancing the saved cursor. Call again to retry.
Workers stop when the loader reaches EOF or when you call `close()`.
`loader:reset()` stops active workers, restores the source to the loader's
initial checkpoint state, clears queued work, and makes the first batch
available again without reading ahead. It is also valid after EOF or a failed
batch; a closed loader rejects it.

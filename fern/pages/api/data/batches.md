---
title: "sm.data.batches"
---

```lua
sm.data.batches(source, options)
BatchIterator:next()
BatchIterator:reset()
BatchIterator:state_dict()
BatchIterator:prepare_load_state_dict(saved)
BatchIterator:load_state_dict(saved)
```

Creates an iterator over one pass of an indexed dataset. Define `source.size` as a non-negative integer and `source:get_batch(indices)` as a function that accepts a dense array of one-based indices. The function returns batch values in the requested order. It must return a non-`nil` first value. The source handles the batch layout, decoding, and device placement.

| Option | Default | Behavior |
| --- | --- | --- |
| `batch_size` | `1` | Maximum number of examples per batch. |
| `seed` | omitted | With an integer seed between 1 and 2147483646, shuffle without replacement. By default, read in index order. |
| `drop_last` | `false` | With `true`, omit the final partial batch. |

Shuffled iteration uses memory proportional to the number of samples for the index order. Create a new iterator for each epoch and supply the epoch's seed when shuffling.

```lua
local loader = sm.data.batches(dataset, { batch_size = 128, seed = 9138 })
for inputs, targets in loader do
    train_step(inputs, targets)
end
```

## Iterator methods

`loader:next()` yields all the values returned by `get_batch`. Calling `loader()` does the same. Both return `nil` at the end. A raised reader error or a `nil` first batch value leaves the cursor at the same batch. `loader:reset()` clears the consumed position and returns the iterator, preserving sequential or deterministic shuffled order; it does not call `get_batch`.

## Checkpointing

Implement `source:fingerprint()` to return a nonempty string that identifies dataset content, sample order, and decoding. A matching fingerprint assumes that the reader returns the same values for the same sample indices. Exact continuation also requires saving any separate training state that affects the next update.

`loader:state_dict()` returns a plain table containing the version, sampling algorithm, fingerprint, source size, batch size, `drop_last`, optional seed, and the number of samples consumed. `loader:prepare_load_state_dict(saved)` validates these fields and returns a function that applies the cursor. `loader:load_state_dict(saved)` validates and applies it immediately. Restoring a cursor fetches no batches.

Save after an optimizer update and recreate the source and loader with matching settings before resuming. [Checkpoint API](/api/checkpoint/)

```lua
sm.checkpoint.save("run.chk", { model = model, optimizer = optimizer, data = loader })
```

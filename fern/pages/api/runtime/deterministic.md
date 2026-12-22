---
title: "sm.cuda.deterministic"
---

```lua
sm.cuda.deterministic(fn, ...)
sm.cuda.is_deterministic()
```

`deterministic` calls `fn` with the supplied arguments and returns its
results. The setting is scoped to the current Lua coroutine and restored
when the call returns or raises. `is_deterministic` returns a boolean.

```lua
sm.cuda.deterministic(function()
    optimizer:zero_grad()
    local loss = loss_fn(model(inputs), targets)
    loss:backward()
    optimizer:step()
end)
```

CUDA `scatter_add` and backward through `gather` use input-order accumulation
for repeated destinations. The ordered path needs extra GPU storage
for destination and update lists. Custom operators and custom gradient
callbacks on CUDA raise an error naming the operation. The scope applies
to JIT replay as well as eager execution.

Use identical inputs, random generator state, software, CUDA toolkit, GPU
configuration, and precision settings when comparing results byte for byte.
Record the setting with the training recipe and enter the scope again after
restoring a checkpoint.

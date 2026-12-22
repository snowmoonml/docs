---
title: "Gradient clipping"
---

```lua
sm.optim.clip_grad_norm_(parameters, max_norm)
sm.optim.clip_by_global_norm(gradients, max_norm)
```

Both functions compute a single L2 norm across the supplied gradients and
scale them down when it exceeds `max_norm`. Call after accumulating all
microbatches for the update.

## Parameters

- `parameters` is a dense array of FP32 leaf tensors. `clip_grad_norm_` reads
  and modifies their `.grad` buffers. It skips missing gradients and counts
  repeated parameter objects once. Active gradients must have separate
  storage from one another and from the supplied parameters.
- `gradients` is a dense array of FP32 gradient tensors or `false` in skipped
  slots. `clip_by_global_norm` leaves the input tensors intact.
- `max_norm` is a finite non-negative Lua number.

## Returns

`clip_grad_norm_` returns the norm before clipping. `clip_by_global_norm`
returns a new array and then the norm. The new array reuses unchanged
tensors and contains detached copies for scaled gradients. The norm is a
Lua number, including on CUDA, and is zero when there are no gradient values.

Both functions require eager execution and raise an error for a non-finite
norm before writing any gradient. Pass a functional result to
[`Optimizer:step_with_grads`](/api/optim/step-with-grads).

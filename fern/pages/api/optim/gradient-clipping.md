---
title: "Gradient clipping"
---

```lua
sm.optim.clip_grad_norm_(parameters, max_norm)
sm.optim.clip_by_global_norm(gradients, max_norm)
sm.optim.clip_grad_value_(parameters, clip_value)
sm.optim.clip_by_global_value(gradients, clip_value)
sm.optim.zero_grad(parameters)
sm.optim.grad_norm(parameters)
```

Both functions compute a single gradient norm across the supplied gradients
(default L2; `norm_type` may also be `1`, `math.huge`, or a positive finite
p-norm) and scale them down when it exceeds `max_norm`. Non-L2 p-norms use a
max-scaled accumulation to avoid finite-input overflow, and NaN/infinite inputs
always fail with a non-finite gradient norm error, including infinite norm.
Call after accumulating all microbatches for the update.

`sm.optim.zero_grad(parameters)` clears `.grad` on a dense array of
FP32/FP64/BF16 leaf tensors in eager mode. It validates leaf tensors without
modifying unrelated objects. `sm.optim.grad_norm(parameters)` computes the same
total L2 gradient norm without modifying gradients or parameters.

## Parameters

- `parameters` is a dense array of FP32, FP64, or BF16 leaf tensors.
  `clip_grad_norm_` reads and modifies their `.grad` buffers. It skips missing
  gradients and counts repeated parameter objects once. Active gradients must
  have separate storage from one another and from the supplied parameters.
  FP64 parameters require FP64 gradients; FP32/BF16 parameters use FP32
  gradients.
- `gradients` is a dense array of FP32 or FP64 gradient tensors (or `false` in
  skipped slots). `clip_by_global_norm` leaves the input tensors intact and
  returns scaled gradients preserving each input dtype.
- `max_norm` is a finite non-negative Lua number. `clip_grad_value_` and
  `clip_by_global_value` use `clip_value` as the finite non-negative element
  bound; the functional form returns a new array preserving `false` slots
  without mutating input gradients. `clip_grad_value_` clips
  each element in place to `[-clip_value, clip_value]` (preserving NaN values),
  returns `nil`, and requires eager execution.

## Returns

`clip_grad_norm_` returns the norm before clipping. `clip_by_global_norm`
returns a new array and then the norm. The new array reuses unchanged
tensors and contains detached copies for scaled gradients. The norm is a
Lua number, including on CUDA, and is zero when there are no gradient values.
FP64 gradients use double-precision accumulation on CPU and CUDA, including
non-L2 max-scaled p-norms and the finite-value checks.

Both functions require eager execution and raise an error for a non-finite
norm before writing any gradient. Pass a functional result to
[`Optimizer:step_with_grads`](/api/optim/step-with-grads).

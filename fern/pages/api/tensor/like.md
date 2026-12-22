---
title: "Tensor like constructors"
---

```lua
sm.zeros_like(input, options)
sm.ones_like(input, options)
sm.full_like(input, value, options)
sm.rand_like(input, source, options)
sm.randn_like(input, source, options)
```

Creates a tensor with the input shape, device, and dtype unless `options` overrides them.

## Parameters

- `input` — any tensor; only its metadata is used, except that random constructors require a floating dtype.
- `value` — fill value for `full_like`, validated like `sm.full`.
- `source` — random generator or immutable key for `rand_like` and `randn_like`.
- `options` — optional table with `dtype`, `device`, and boolean `requires_grad`.

## Returns

A new contiguous tensor. `zeros_like`, `ones_like`, and `full_like` support gradient tracking when `requires_grad = true` and the dtype is floating. `rand_like` and `randn_like` sample float32 values and cast to the requested floating dtype; integer inputs need an explicit floating `dtype`. Random draws reproduce from the same generator state or key. Constructors are eager and cannot be used inside `sm.jit` capture.

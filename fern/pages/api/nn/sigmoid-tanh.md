---
title: "Sigmoid and Tanh modules"
---

```lua
sm.nn.Sigmoid()
sm.nn.sigmoid(input)
sm.nn.Tanh()
sm.nn.tanh(input)
```

Wraps the elementwise sigmoid and hyperbolic tangent functions in parameter-free modules.

## Returns

Each module preserves the input shape, dtype, and device. The functional forms are equivalent to the `sm.sigmoid` and `sm.tanh` registry operations and support autograd and JIT tracing.

---
title: "Pairwise distance"
---

```lua
sm.nn.pairwise_distance(input1, input2, options)
sm.pairwise_distance(input1, input2, options)
Tensor:pairwise_distance(input2, options)
sm.nn.functional.pairwise_distance(input1, input2, options)
sm.nn.PairwiseDistance(options)
```

Computes the `p`-norm (`p = 1`, `2`, or `math.huge`) of
`input1 - input2 + eps` along the final axis, with `eps` defaulting to
`1e-6` and optional `keepdim`. Supports matching float32/float64/BF16 tensors,
broadcasting through subtraction, and autograd.

`sm.nn.PairwiseDistance(options)` constructs a stateless callable module with the
same `p`, `eps`, and `keepdim` options; forward takes `(input1, input2)` and
delegates to `sm.nn.pairwise_distance`.

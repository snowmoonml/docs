---
title: "Randomized ReLU"
---

```lua
sm.nn.RReLU(options)
sm.nn.rrelu(input, options)
sm.nn.functional.rrelu(input, options)
sm.rrelu(input, options)
Tensor:rrelu(options)
```

`RReLU` uses a random negative slope uniformly drawn from
`[lower, upper]` during training and the average `(lower + upper) / 2` in
evaluation. Options accept `lower` (default `1/8`), `upper` (default `1/3`),
and `seed`/`generator` for reproducible slopes. The functional helper defaults
to evaluation mode unless `training = true`; it supports float32, float64, and
BF16 inputs with matching integer-valued gradients for positive inputs.

---
title: "Weight initializers"
---

```lua
sm.nn.init.calculate_gain(nonlinearity, negative_slope)
sm.nn.init.xavier_uniform(shape, options)
sm.nn.init.xavier_uniform_(tensor, options)
sm.nn.init.xavier_normal(shape, options)
sm.nn.init.xavier_normal_(tensor, options)
sm.nn.init.kaiming_uniform(shape, options)
sm.nn.init.kaiming_uniform_(tensor, options)
sm.nn.init.kaiming_normal(shape, options)
sm.nn.init.kaiming_normal_(tensor, options)
sm.nn.init.orthogonal(shape, options)
sm.nn.init.orthogonal_(tensor, options)
sm.nn.init.uniform_(tensor, options)
sm.nn.init.normal_(tensor, options)
sm.nn.init.constant_(tensor, value)
sm.nn.init.zeros_(tensor)
sm.nn.init.ones_(tensor)
sm.nn.init.trunc_normal_(tensor, options)
```

```lua
local init = sm.nn.init
local weight = init.xavier_uniform({ 32, 64 }, { seed = 17, requires_grad = true })
local layer = sm.nn.Linear(64, 32, { weight = weight })
init.kaiming_normal_(layer.weight, { source = sm.random.generator(31) })
```

## Initializers

| Function | Scale |
| --- | --- |
| `xavier_uniform(shape, options)` | Uniform bound `gain * sqrt(6 / (fan_in + fan_out))`. |
| `xavier_normal(shape, options)` | Normal standard deviation `gain * sqrt(2 / (fan_in + fan_out))`. |
| `kaiming_uniform(shape, options)` | Uniform bound `gain * sqrt(3 / fan)`. |
| `kaiming_normal(shape, options)` | Normal standard deviation `gain / sqrt(fan)`. |
| `orthogonal(shape, options)` | A semi-orthogonal matrix scaled by `gain`, then reshaped to the requested shape. |

Each function has an in-place variant such as
`xavier_uniform_(tensor, options)`. In-place initialization runs under
`no_grad`, returns the same tensor, and preserves its device, dtype, and
gradient setting. It increments the storage version.

Additional in-place initializers mirror PyTorch and HuggingFace model setup:
`uniform_(tensor, { low = 0, high = 1, ... })`,
`normal_(tensor, { mean = 0, std = 1, ... })`,
`constant_(tensor, value)`, `zeros_(tensor)`, `ones_(tensor)`, and
`trunc_normal_(tensor, { mean = 0, std = 1, a = -2, b = 2, ... })`.
`trunc_normal_` uses rejection sampling with a bounded retry count (1000)
and replaces only out-of-range draws, so keyed sources derive subkeys per
attempt. All require floating input tensors and validate writable storage
and version checks.

## Common options

- `seed` produces a repeatable draw. Alternatively pass an immutable key
  or a mutable generator as `source` (or via the `generator` alias accepted
  by the random initializers). The generator position advances when used to
  draw values. Save its state for exact restart.
- `gain` defaults to 1 for Xavier and orthogonal, and to the square root of
  2 for Kaiming. `init.calculate_gain(nonlinearity, negative_slope)`
  computes a gain for `linear`, `sigmoid`, `tanh`, `relu`, `leaky_relu`, or
  `selu`. The slope applies only to `leaky_relu` and defaults to `0.01`.
- When creating a tensor, `device` defaults to `"cpu"`, `dtype` defaults to
  `"float32"`, and `requires_grad` defaults to `false`. `"float64"` and
  `"bfloat16"` storage are also supported. Initializers are eager APIs and
  preserve the target dtype for in-place calls.

## Fans and orthogonal layout

Xavier and Kaiming use the first axis for outputs, the second for inputs,
and the remaining dimensions as the receptive field. Use the one-based
`in_axis` and `out_axis` options for different weight layouts. Override
`fan_in` or `fan_out` directly for grouped or custom operators. Kaiming
uses `mode = "fan_in"` by default and accepts `"fan_out"`.

Orthogonal initialization treats `row_axis` as the row dimension and
flattens the other axes. The default row axis is 1. CPU QR is shared by
both CPU and CUDA results, with OpenBLAS LAPACK used when available.
Normal initializers use the selected device's normal sampler, which can
differ slightly between CPU and CUDA.

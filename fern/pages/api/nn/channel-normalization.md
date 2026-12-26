---
title: "BatchNorm, GroupNorm, and InstanceNorm"
---

```lua
sm.nn.BatchNorm(channels, options)
sm.nn.BatchNorm1d(channels, options)
sm.nn.BatchNorm2d(channels, options)
sm.nn.BatchNorm3d(channels, options)
sm.nn.GroupNorm(channels, options)
sm.nn.InstanceNorm(channels, options)
sm.nn.InstanceNorm1d(channels, options)
sm.nn.InstanceNorm2d(channels, options)
sm.nn.InstanceNorm3d(channels, options)
sm.nn.group_norm(input, options)
sm.nn.instance_norm(input, options)
```

`BatchNorm` normalizes the last axis. Training requires at least two
values per channel and uses batch statistics. Evaluation uses persistent
running mean and variance (`float32` buffers for float32/bfloat16 layers and
`float64` buffers for `dtype = "float64"` layers). BatchNorm accepts
`float32`, `float64`, and `bfloat16` inputs and parameters; float64 uses the
differentiable composition path and preserves output, gradient, and running
statistics dtype, while bfloat16 keeps FP32 running statistics and
gradients. Set training or evaluation mode before calling the layer. Options
include `epsilon` (default `1e-5`), `momentum` (default `0.1`), `affine`
(default true), `device`, and `dtype`. Momentum is the weight of the new
batch statistic. The training output uses population variance and the
running buffer update uses sample variance. The functional
`sm.nn.batch_norm` accepts matching float64 running statistics and casts
supplied low-precision weights/bias as needed.

`GroupNorm` computes per-example population statistics over spatial
positions and channels in each group. Set `groups` to a divisor of the
channel count. `InstanceNorm` uses one group per channel. Both default
to the last channel axis. Specify `axis = 2` for channels-first tensors.
GroupNorm enables affine parameters by default. InstanceNorm enables
them with `affine = true`. The functional forms use only supplied
`weight` and `bias` tensors. Use `epsilon` to change the default of
`1e-5`. `GroupNorm` and `InstanceNorm` accept `float32`, `float64`, and
`bfloat16` inputs and weights; float64 uses the differentiable composition
path preserving output and gradient dtype.


Rank-specific `BatchNorm1d/2d/3d` and `InstanceNorm1d/2d/3d` validate input
rank before normalization: 1D BatchNorm accepts rank 2 or 3, 2D rank 4, 3D
rank 5; InstanceNorm1d/2d/3d require rank 3/4/5 respectively.

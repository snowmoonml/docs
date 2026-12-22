---
title: "BatchNorm, GroupNorm, and InstanceNorm"
---

```lua
sm.nn.BatchNorm(channels, options)
sm.nn.GroupNorm(channels, options)
sm.nn.InstanceNorm(channels, options)
sm.nn.group_norm(input, options)
sm.nn.instance_norm(input, options)
```

`BatchNorm` normalizes the last axis. Training requires at least two
values per channel and uses batch statistics. Evaluation uses persistent
FP32 running mean and variance. Set training or evaluation mode before
calling the layer. Options include `epsilon` (default `1e-5`), `momentum`
(default `0.1`), `affine` (default true), and `device`. Momentum is the
weight of the new batch statistic. The training output uses population
variance and the running buffer update uses sample variance.

`GroupNorm` computes per-example population statistics over spatial
positions and channels in each group. Set `groups` to a divisor of the
channel count. `InstanceNorm` uses one group per channel. Both default
to the last channel axis. Specify `axis = 2` for channels-first tensors.
GroupNorm enables affine parameters by default. InstanceNorm enables
them with `affine = true`. The functional forms use only supplied
`weight` and `bias` tensors. Use `epsilon` to change the default of
`1e-5`.

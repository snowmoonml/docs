---
title: "Top-level normalization functions and Tensor methods"
---

```lua
sm.layer_norm(input, options)
Tensor:layer_norm(options)
sm.group_norm(input, options)
Tensor:group_norm(options)
sm.instance_norm(input, options)
Tensor:instance_norm(options)
sm.rms_norm(input, options)
Tensor:rms_norm(options)
sm.local_response_norm(input, options)
Tensor:local_response_norm(options)
sm.nn.batch_norm(input, options)
sm.batch_norm(input, options)
sm.nn.functional.batch_norm(input, options)
Tensor:batch_norm(options)
```

These top-level helpers forward to `sm.nn.layer_norm`,
`sm.nn.group_norm`, `sm.nn.instance_norm`, `sm.nn.rms_norm`, and
`sm.nn.local_response_norm`, with matching Tensor methods and the same option
validation, gradients, JIT behavior, and BF16 fallback contracts.


`batch_norm(input, options)` supports eval/training modes, optional
weight/bias, running_mean/running_var (updated in place during training),
`momentum`, and `epsilon`; evaluation requires running statistics.

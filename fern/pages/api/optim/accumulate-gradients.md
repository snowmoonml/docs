---
title: "sm.optim.accumulate_gradients"
---

```lua
sm.optim.accumulate_gradients(parameters, batches, objective)
```

Accumulates a weighted effective batch across microbatches without
changing parameter `.grad` fields. Provide unique FP32 leaf parameters
on one device, a batch iterator function, and an objective called once
per batch. The objective returns a scalar loss sum and a nonnegative
weight, such as the count from a loss with `reduction = "parts"`.

Returns the mean loss as a Lua number, a parameter-ordered array of
mean gradients, and total weight. A missing gradient uses `false`.
With zero total weight, returns `0, nil, 0`. Pass the array to
[`Optimizer:step_with_grads`](/api/optim/step-with-grads) when it is present.

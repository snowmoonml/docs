---
title: "sm.nn.gelu_linear"
---

```lua
sm.nn.gelu_linear(input, weight, bias)
sm.nn.relu_linear(input, weight, bias)
sm.nn.silu_linear(input, weight, bias)
```

Applies exact GELU, ReLU, or SiLU followed by a linear projection with optional bias.

## Parameters

Weight has shape `{out_features, in_features}`. The input's final extent is `in_features`. The optional bias broadcasts over the output.

## Returns

The projection. Eligible FP32 matrix inputs can replay the activation in backward without repeating the forward matrix product.

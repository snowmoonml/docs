---
title: "sm.nn.Bilinear"
---

```lua
sm.nn.Bilinear(in1_features, in2_features, out_features, options)
sm.nn.bilinear(input1, input2, weight, bias)
```

Computes `y = x1ᵀ W x2 + b` over matching leading batch dimensions. Weight has
shape `{out_features, in1_features, in2_features}` and optional bias has shape
`{out_features}`. Supports float32, float64, and bfloat16 inputs/weights and
`options.dtype = "float64"` module construction with uniform initialization,
supplied leaf parameters, and autograd through all operands; float64 preserves
output and gradient dtype.

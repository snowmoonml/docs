---
title: "QuantizedLinear"
---

```lua
sm.nn.QuantizedLinear(in_features, out_features, options)
sm.nn.quantize_linear(weight, options)
QuantizedLinear:dequantize_weight()
QuantizedLinear:packed_weight_bytes()
```

Weight-only INT8 or INT4 Linear inference on CPU and CUDA. `quantize_linear`
packs a dense `{out_features, in_features}` weight. Set `bits` to 8 or 4.
INT8 defaults to one FP32 scale per output row and INT4 defaults to a
scale per 64 consecutive features. Use `group_size` to choose the
group width. You can supply an optional bias tensor.

The packed module accepts FP32 activations and widens narrow floating inputs
to FP32. It returns FP32. Build an empty
module with `QuantizedLinear` to load matching packed buffers from a
checkpoint. Specify the same `bits`, `group_size`, and bias presence.
`dequantize_weight` returns a dense FP32 reconstruction.
`packed_weight_bytes` counts packed weight and scale storage in bytes.

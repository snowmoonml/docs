---
title: "Fused linear activations, resize2d, RoPE, CTC, and quantization top-level helpers"
---

```lua
sm.gelu_linear(...)
sm.relu_linear(...)
sm.silu_linear(...)
sm.resize2d(input, size, options)
Tensor:resize2d(size, options)
sm.rope(input, tables, options)
sm.rope_tables(positions, options)
sm.ctc_decode(logits, lengths, blank, count_blanks)
sm.quantize_linear(weight, options)
sm.count_parameters(model, trainable)
```

These top-level functions forward to the corresponding `sm.nn.*` helpers,
preserving validation, gradients, BF16 handling, and option contracts.
`Tensor:resize2d` binds the receiver as the input image.

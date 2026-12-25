---
title: "Rounding and remainder"
---

```lua
sm.floor(input)
Tensor:floor()
sm.ceil(input)
Tensor:ceil()
sm.trunc(input)
Tensor:trunc()
sm.round(input)
Tensor:round()
sm.remainder(input, divisor)
Tensor:remainder(divisor)
sm.fmod(input, divisor)
Tensor:fmod(divisor)
sm.frac(input)
Tensor:frac()
```

`floor`, `ceil`, `trunc`, and `round` operate on floating-point tensors;
`round` uses round-half-to-even. BF16 inputs promote to FP32 and round the
result back to BF16. NaN, infinities, and values with magnitude at least
`2^52` pass through unchanged.

`remainder(input, divisor)` computes `input - floor(input / divisor) * divisor`
with broadcasting against a scalar or same-dtype/same-device tensor divisor
and supports gradients through both tensor operands.


`fmod` uses truncation toward zero (`input - trunc(input / divisor) * divisor`)
with the same scalar/tensor divisor validation and BF16 fallback as
`remainder`. `frac` returns the fractional part `input - trunc(input)`.

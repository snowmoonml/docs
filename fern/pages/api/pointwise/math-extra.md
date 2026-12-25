---
title: "Angles, xlogy, heaviside, and copysign"
---

```lua
sm.deg2rad(input)
Tensor:deg2rad()
sm.rad2deg(input)
Tensor:rad2deg()
sm.xlogy(input, other)
Tensor:xlogy(other)
sm.heaviside(input, values)
Tensor:heaviside(values)
sm.copysign(input, other)
Tensor:copysign(other)
```

`deg2rad`/`rad2deg` convert angles elementwise. `xlogy` returns zero when
`input == 0` and `input * log(other)` otherwise, avoiding NaN gradients in
the zero branch. `heaviside` returns 1 for positive inputs, 0 for negative
inputs, and the supplied `values` (scalar or tensor) at zero. `copysign`
copies the sign of `other`, including negative zero, onto the magnitude of
`input`. BF16 inputs promote to FP32 and round results back to BF16.

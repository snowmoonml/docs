---
title: "Trigonometric functions"
---

```lua
sm.sin(input)
Tensor:sin()
sm.cos(input)
Tensor:cos()
sm.tan(input)
Tensor:tan()
sm.asin(input)
Tensor:asin()
sm.acos(input)
Tensor:acos()
sm.sin_(input)
Tensor:sin_()
sm.cos_(input)
Tensor:cos_()
sm.tan_(input)
Tensor:tan_()
sm.asin_(input)
Tensor:asin_()
sm.acos_(input)
Tensor:acos_()
sm.atan(input)
Tensor:atan()
sm.sinh(input)
Tensor:sinh()
sm.cosh(input)
Tensor:cosh()
sm.asinh(input)
Tensor:asinh()
sm.acosh(input)
Tensor:acosh()
sm.atan_(input)
Tensor:atan_()
sm.sinh_(input)
Tensor:sinh_()
sm.cosh_(input)
Tensor:cosh_()
sm.asinh_(input)
Tensor:asinh_()
sm.acosh_(input)
Tensor:acosh_()
sm.atan2(input, other)
Tensor:atan2(other)
sm.atan2_(input, other)
Tensor:atan2_(other)
sm.atanh(input)
Tensor:atanh()
sm.atanh_(input)
Tensor:atanh_()
sm.erfc(input)
Tensor:erfc()
sm.erfc_(input)
Tensor:erfc_()
sm.cbrt(input)
Tensor:cbrt()
sm.cbrt_(input)
Tensor:cbrt_()
sm.exp2(input)
Tensor:exp2()
sm.exp2_(input)
Tensor:exp2_()
sm.sinc(input)
Tensor:sinc()
sm.sinc_(input)
Tensor:sinc_()
sm.fmax(input, other)
Tensor:fmax(other)
sm.fmax_(input, other)
Tensor:fmax_(other)
sm.fmin(input, other)
Tensor:fmin(other)
sm.fmin_(input, other)
Tensor:fmin_(other)
```

Elementwise sine, cosine, tangent, arcsine, arccosine, arctangent, hyperbolic sine/cosine, and inverse hyperbolic sine/cosine for float32 and
float64 tensors, with autograd and CPU/CUDA elementwise dispatch. Gradients use
the standard derivative formulas (`cos`, `-sin`, `1 + tan^2`, and
`±1 / sqrt(1 - x^2)`, `1 / (1 + x^2)`, `cosh`, `sinh`, `1 / sqrt(1 + x^2)`, `1 / sqrt(x^2 - 1)`). Each function also has an eager in-place form
(`sm.sin_`, `sm.cos_`, etc.) and matching Tensor method.


Additional elementwise primitives: two-argument `atan2` (inverse tangent of
`input / other`), complementary error function `erfc`, cube root `cbrt`, base-2
exponential `exp2`, and normalized sinc `sinc(x) = sin(pi*x)/(pi*x)` with
`sinc(0) = 1`, plus inverse hyperbolic tangent `atanh`. All have matching Tensor methods, eager in-place variants, and
autograd derivatives.


`fmax`/`fmin` select the NaN-ignoring maximum/minimum of two operands, with
eager in-place `fmax_`/`fmin_` variants and autograd routing to the selected
operand (ties split evenly).

---
title: "Element size, storage offset, nbytes, and in-place fills"
---

```lua
sm.element_size(input)
Tensor:element_size()
sm.storage_offset(input)
Tensor:storage_offset()
sm.nbytes(input)
Tensor:nbytes()
sm.fill_(input, value)
Tensor:fill_(value)
sm.zero_(input)
Tensor:zero_()
sm.nan_to_num_(input, options)
Tensor:nan_to_num_(options)
sm.clamp_(input, minimum, maximum)
Tensor:clamp_(minimum, maximum)
sm.remainder_(input, divisor)
Tensor:remainder_(divisor)
sm.fmod_(input, divisor)
Tensor:fmod_(divisor)
sm.clamp_min_(input, minimum)
Tensor:clamp_min_(minimum)
sm.clamp_max_(input, maximum)
Tensor:clamp_max_(maximum)
sm.masked_fill_(input, mask, value)
Tensor:masked_fill_(mask, value)
sm.masked_scatter_(input, mask, source)
Tensor:masked_scatter_(mask, source)
sm.logical_not_(input)
Tensor:logical_not_()
sm.square_(input)
Tensor:square_()
sm.rsqrt_(input)
Tensor:rsqrt_()
sm.floor_(input)
Tensor:floor_()
sm.ceil_(input)
Tensor:ceil_()
sm.trunc_(input)
Tensor:trunc_()
sm.round_(input)
Tensor:round_()
sm.frac_(input)
Tensor:frac_()
sm.log2_(input)
Tensor:log2_()
sm.log10_(input)
Tensor:log10_()
sm.reciprocal_(input)
Tensor:reciprocal_()
sm.deg2rad_(input)
Tensor:deg2rad_()
sm.rad2deg_(input)
Tensor:rad2deg_()
sm.copysign_(input, other)
Tensor:copysign_(other)
sm.heaviside_(input, values)
Tensor:heaviside_(values)
sm.xlogy_(input, other)
Tensor:xlogy_(other)
sm.logical_and_(input, other)
Tensor:logical_and_(other)
sm.logical_or_(input, other)
Tensor:logical_or_(other)
sm.logical_xor_(input, other)
Tensor:logical_xor_(other)
sm.hypot_(input, other)
Tensor:hypot_(other)
sm.lerp_(start, finish, weight)
Tensor:lerp_(finish, weight)
sm.addcmul_(input, tensor1, tensor2, value)
Tensor:addcmul_(tensor1, tensor2, value)
sm.addcdiv_(input, tensor1, tensor2, value)
Tensor:addcdiv_(tensor1, tensor2, value)
sm.sign_(input)
Tensor:sign_()
sm.normalize_(input, options)
Tensor:normalize_(options)
sm.tril_(input, diagonal)
Tensor:tril_(diagonal)
sm.triu_(input, diagonal)
Tensor:triu_(diagonal)
```

`element_size` returns the storage byte width of the tensor dtype, `nbytes`
returns `numel * element_size`, and `storage_offset` returns the element offset
into the underlying storage (matching `sm.offset`). `fill_` writes a scalar
number or boolean into the tensor in place (including views) and returns the
same tensor; `zero_` fills with zero. Both in-place operations require eager
execution and preserve dtype/device.


`nan_to_num_`, `clamp_`, `remainder_`, and `fmod_` compute the corresponding
out-of-place transform and write it back into the same tensor in place,
returning that tensor. They require eager execution and preserve dtype/device.


`clamp_min_` and `clamp_max_` apply one-sided in-place clamping; `clamp` and
its in-place variants support BF16 promotion/rounding in addition to FP32/FP64.


`masked_fill_`, `masked_scatter_`, `logical_not_`, `square_`, and `rsqrt_` are
in-place variants of their functional counterparts, preserving view semantics,
dtype/device, and BF16 promotion/rounding.


`floor_`, `ceil_`, `trunc_`, `round_`, and `frac_` compute the corresponding
rounding transform and write it back in place, with BF16 promotion/rounding.


`log2_`, `log10_`, `reciprocal_`, `deg2rad_`, and `rad2deg_` provide eager
in-place forms of their elementwise transforms, preserving dtype/device and
BF16 promotion/rounding.


`copysign_`, `heaviside_`, `xlogy_`, `logical_and_`, and `logical_or_` are
eager in-place forms of their binary transforms; result shape must match the
receiver shape (scalar or same-shape operands).


`logical_xor_`, `hypot_`, `lerp_`, `addcmul_`, and `addcdiv_` provide eager
in-place forms; `hypot` also promotes BF16 operands to FP32 and rounds back.


`sign_`, `normalize_`, `tril_`, and `triu_` provide eager in-place forms of
their transforms; `normalize_` supports the same `axis`, `p`, and `epsilon`
options as `sm.normalize`. `index_fill_` writes indexed values in place.

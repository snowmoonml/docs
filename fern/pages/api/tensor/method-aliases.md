---
title: "Tensor method aliases"
---

```lua
Tensor:isin(test_elements, options)
Tensor:amin(axes, keepdim)
Tensor:amax(axes, keepdim)
Tensor:absolute()
Tensor:multiply(other)
Tensor:subtract(other)
Tensor:divide(other)
Tensor:true_divide(other)
Tensor:negative()
Tensor:power(exponent)
Tensor:equal(other)
Tensor:not_equal(other)
Tensor:greater(other)
Tensor:greater_equal(other)
Tensor:less(other)
Tensor:less_equal(other)
Tensor:rcp()
Tensor:broadcast_to(shape)
Tensor:cat(others, axis, options)
Tensor:concatenate(others, axis, options)
Tensor:is_bool()
Tensor:is_integer()
Tensor:is_floating_point()
Tensor:is_cpu()
Tensor:is_cuda()
Tensor:is_contiguous()
Tensor:size()
Tensor:dim()
Tensor:ndim()
Tensor:stride(axis)
Tensor:offset()
Tensor:bernoulli(source)
sm.itemsize(input)
Tensor:itemsize()
sm.is_same_size(input, other)
Tensor:is_same_size(other)
```

These Tensor methods forward to the corresponding top-level operations:
`sm.isin`, `sm.amin`, `sm.amax`, `sm.abs`, `sm.mul`, `sm.sub`, `sm.div`,
and `sm.pow`, preserving broadcasting, dtype rules, and autograd behavior.


The comparison methods bind `sm.eq`, `sm.ne`, `sm.gt`, `sm.ge`, `sm.lt`, and
`sm.le`; `rcp` binds `sm.reciprocal` and `broadcast_to` binds `sm.expand`.
`cat` and `concatenate` prepend the receiver to a dense array of tensors and
forward to `sm.concat` with the supplied axis and options.


The metadata predicates forward to `sm.is_bool`, `sm.is_integer`,
`sm.is_floating_point`, `sm.is_cpu`, `sm.is_cuda`, and `sm.is_contiguous`.


`size`, `dim`, `ndim`, `stride`, and `offset` expose tensor layout metadata;
`bernoulli` samples a boolean tensor from input probabilities using an
explicit generator or random key.


`itemsize` aliases `element_size`; `is_same_size` compares logical tensor shapes.

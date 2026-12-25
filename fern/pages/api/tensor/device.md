---
title: "Tensor:device"
---

```lua
Tensor:device()
sm.device(input)
sm.is_cpu(input)
sm.is_cuda(input)
```

Returns the device name, either `cpu` or `cuda`.


`sm.device(input)` is the top-level functional form. Returns the device name string for a tensor.


`sm.is_cpu(input)` and `sm.is_cuda(input)` report whether the tensor is on CPU
or CUDA respectively.

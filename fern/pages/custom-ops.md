---
title: Extend autograd
description: Supply a custom backward rule or register a device-specific operator.
---

## Supply a backward rule

Use `sm.custom_gradient(forward, backward, jvp)` when your forward uses Snowmoon operations and you want to provide its derivative. The forward function returns one floating-point tensor with fresh storage and an optional table of saved values.

```lua
local sm = require("snowmoon")
local square = sm.custom_gradient(
    function(x)
        return x * x, { input = x }
    end,
    function(saved, dy)
        return 2 * saved.input * dy
    end
)

local x = sm.tensor({3}, {}, { requires_grad = true })
square(x):backward()
print(x.grad:get()) -- 6
```

Pass differentiable tensors as arguments. Return one backward result per forward argument and use an explicit `nil` for an argument without a contribution. Gradient tensors use FP32 and match the input's shape and device. Treat saved tensors and their views as read-only.

Add the optional `jvp(saved, output, tangent1, ..., tangentN)` callback to support `sm.jvp`. It receives one tangent or `nil` per forward argument and returns the output tangent with matching metadata. Forward callbacks run without recording tangents; saved values, outputs, and input tangents are write-protected inside the rule, the rule receives a shallow copy of the saved table, and rules written with Snowmoon operations preserve the active reverse tape for outer differentiation; a missing `jvp` raises an explicit error when an active tangent reaches the call. Backward callbacks written with Snowmoon operations also preserve reverse recording, so nested reverse mode and forward-over-reverse Hessian-vector products differentiate through the callback; opaque Lua-only computations inside callbacks act as constants.

## Register a device-specific operator

Use `sm.register_op("package::name", specification)` to dispatch a named operator to CPU or CUDA implementations. The implementation receives a context that manages allocation and native pointers. Operators are functional by default. Declare mutations and output aliases in the specification if the operator writes to an input or returns a view of it. Add an optional `jvp` field with the same callback contract to enable forward-mode differentiation; inputs, saved values, outputs, and input tangents are write-protected inside the rule and the rule receives a shallow copy of the saved table. Rules and backward callbacks written with Snowmoon operations preserve the active tape for outer higher-order differentiation, while mutating operators remain unavailable inside `sm.jvp`.

See the [registered-operator contract and kernel example](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#register-a-named-operator) before implementing a native operator. Verify its forward output and gradients on each device you support.

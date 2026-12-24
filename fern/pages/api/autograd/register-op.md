---
title: "sm.register_op"
---

```lua
sm.register_op(name, specification)
```

Registers an eager named operator and returns a callable that dispatches by input device.

## Parameters

`name` has the form `package::name`. `specification.forward` maps CPU and CUDA device names to callbacks taking `(context, ...)`. Optional fields include `backward`, `jvp(saved, output, tangent1, ..., tangentN)`, `mutates`, `aliases`, and `cuda_kernels`. `jvp` is required when an active forward-mode tangent reaches the operator; inputs, saved values, outputs, and input tangents are write-protected inside the rule, the rule receives a shallow copy of the saved table, and rules and backward callbacks written with Snowmoon operations preserve the active tape for outer higher-order differentiation. Mutating operators are rejected inside `sm.jvp`.

## Returns

An eager callable. See the [kernel and context contract](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#register-a-named-operator).

## Errors

Raises for duplicate or invalid names, a missing device implementation, an invalid or missing `jvp` rule for active tangents, undeclared aliases, mismatched output tangents, or writes that violate the mutation declaration.

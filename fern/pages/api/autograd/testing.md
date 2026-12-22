---
title: "Check custom operators and gradients"
---

```lua
sm.testing.opcheck(operator, inputs, options)
sm.testing.gradcheck(fn, inputs, options)
```

Both helpers return `true` on success and raise on failure. They run on
the supplied device using isolated tensor copies and preserve the
caller's input values and gradients. Functions should be deterministic
for the supplied inputs and avoid side effects outside those tensors.

## Operator contract

Pass the callable returned by [`sm.register_op`](/api/autograd/register-op).
`opcheck` exercises eager dispatch and validates declared aliasing,
undeclared mutation, and the backward registration and result metadata
when a rule is present. Set `backward = false` to check just the forward
contract or `backward = true` to require the backward path.

## Numerical gradients

`gradcheck` compares the full first-order Jacobian of a function returning
one FP32 tensor against central finite differences. It also checks the
result of a zero upstream gradient. Choose small, smooth input cases
because each output element requires a backward pass. Dense argument
arrays may contain scalar settings and integer index tensors.

| Option | Default | Behavior |
| --- | --- | --- |
| `argnums` | All FP32 tensor arguments | One-based argument positions to perturb. Each must have independent, nonoverlapping storage. |
| `eps` | `0.002` | Perturbation scale, multiplied by `max(1, abs(input_value))`. |
| `atol` | `0.001` | Absolute error allowance. |
| `rtol` | `0.003` | Relative error allowance, scaled by the magnitude of the numerical estimate. |

```lua
local x = sm.tensor({ 0.2, -0.5, 0.75 })
sm.testing.gradcheck(function(value) return value * value end, { x })
```

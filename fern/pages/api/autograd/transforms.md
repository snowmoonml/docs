---
title: "Value and gradient, JVP, and vmap"
---

```lua
sm.value_and_grad(fn, options)
sm.jvp(fn, primals, tangents)
sm.vmap(fn, options)
```

`value_and_grad` returns a callable. A call returns the scalar loss and a
dense array of gradients, without accumulating into tensor `.grad` fields.
By default it differentiates all tensor arguments. Set `argnums` to one
one-based position or a nonempty list of distinct positions. Unused
differentiated inputs yield zero gradients. Set `has_aux = true` to return
the objective's second result as the third return.

`jvp` returns the primal result and its directional derivative from one
evaluation. Give matching lists of inputs and tangent tensors. Active
tangents match the primal's shape, device, and floating dtype. Use `false`
for fixed inputs. Multiple tensor results return two lists in return order.
Unsupported forward derivative rules raise when an active tangent reaches
them.

`vmap` returns a callable that lowers supported operations over a batch.
Use `in_axes` and `out_axes` to select one-based mapped axes, with axis 1
as the default. An input entry of `false` shares the input across examples.
If all inputs are shared, set `axis_size`. A result with `out_axes = false`
must be independent of mapped inputs. Mapped inputs must share a batch length.

```lua
local sm = require("snowmoon")
local x = sm.tensor({2, 3})
local f = sm.value_and_grad(function(t) return (t * t):sum() end)
local loss, grads = f(x)
print(loss:get(), grads[1]:get(2))
```

```text
13	6
```

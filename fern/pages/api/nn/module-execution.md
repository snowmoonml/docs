---
title: "Module mode, traversal, and buffer updates"
---

```lua
Module:train(mode)
Module:eval()
Module:training_mode()
Module:call(options, ...)
Module:named_modules()
Module:update_buffer(name, value)
Module:apply(fn)
Module:zero_grad()
Module:add_module(name, child)
Module:to(device)
```

`train` and `eval` set the mode recursively and return the module.
`training_mode` returns the resolved boolean or `nil` if the mode has
never been set. `call({ training = false }, ...)` overrides the mode for
one invocation and its descendants. Gradient recording is controlled
independently by [`sm.no_grad`](/api/autograd/no-grad).

`named_modules` yields module paths and child modules, including the root
at the empty path. `update_buffer` copies into a named registered buffer
while preserving its identity. The replacement must match the buffer's
metadata. Within JIT, use it from a compiled module.

`apply(fn)` calls `fn(module)` for the root and every descendant in traversal
order and returns the root, matching the common initialization pattern
`model:apply(function(module) ... end)`. `zero_grad()` clears the `grad`
field of every unique parameter and returns the module. `add_module(name,
child)` is an alias for `register_module`. Child modules registered under
numeric names can also be read with numeric `Module[index]` indexing.

`Module:to(device)` moves every registered parameter and buffer together to
`"cpu"`, `"cuda"`, `"metal"`, or `"rocm"` in eager mode and returns the
module. Shared/tied tensors remain one shared destination tensor. Build
optimizers and attach LoRA adapters after moving, since existing external
tensor references are not rewritten.

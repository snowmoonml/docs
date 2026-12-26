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
Module:remove_parameter(name)
Module:remove_buffer(name)
Module:remove_module(name)
Module:num_children()
Module:buffers()
Module:num_buffers()
Module:num_modules()
Module:has_submodule(name)
Module:has_module(name)
Module:named_trainable_parameters()
Module:num_trainable_parameters()
Module:to(device, dtype)
Module:to(options)
Module:cpu()
Module:cuda()
Module:float()
Module:double()
Module:bfloat16()
Module:half()
```

`train` and `eval` set the mode recursively and return the module.
`training_mode` returns the resolved boolean or `nil` if the mode has
never been set. `call({ training = false }, ...)` overrides the mode for
one invocation and its descendants. Gradient recording is controlled
independently by [`sm.no_grad`](/api/autograd/no-grad). Modules whose mode
is already set can be called inside `sm.vmap` (for example an
`eval()`-mode `BatchNorm` applied per mapped example), because mode reads
are allowed during `sm.vmap` and ONNX export capture; `Module:call` mode
overrides remain eager-only.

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

`Module:to(target, dtype)` converts every registered parameter and buffer in
eager mode and returns the module. `target` can be a device string (`"cpu"`,
`"cuda"`, `"metal"`, or `"rocm"`), a floating dtype string (`"float32"`,
`"float64"`, `"float16"`, or `"bfloat16"`), or an options table with `device`
and/or `dtype`. Non-floating buffers keep their dtype. Shared/tied tensors
remain one shared destination tensor and preserve gradient tracking. Build
optimizers and attach LoRA adapters after moving, since existing external
tensor references are not rewritten.
`Module:cpu()` and `Module:cuda()` are shorthand forms of `Module:to("cpu")`
and `Module:to("cuda")`; `Module:float()`, `Module:double()`,
`Module:bfloat16()`, and `Module:half()` cast parameters and floating buffers
to `float32`, `float64`, `bfloat16`, and `float16` respectively. Invalid
devices, non-floating dtype targets, and unknown option keys raise errors.


`remove_parameter`, `remove_buffer`, and `remove_module` detach a named member
and return its previous value (or `nil` when absent).


`num_children()` counts unique immediate child modules.


`buffers()` returns unique registered buffers; `num_buffers` counts them;
`num_modules` counts reachable modules including the root; `has_submodule`
checks dotted submodule existence.


`named_trainable_parameters` iterates unique parameters with gradient tracking;
`num_trainable_parameters` counts their elements.


`has_module` is an alias for `has_submodule`.

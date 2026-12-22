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

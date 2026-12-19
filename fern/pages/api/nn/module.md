---
title: "sm.nn.Module"
---

```lua
sm.nn.Module(forward, parameters, children)
```

Creates a callable module. Calling `model(...)` invokes `forward(model, ...)`.

## Parameters

`forward` is required. `parameters` and `children` are optional dense arrays of Tensor objects and Module objects.

## Returns

A Module. The constructor lists register positional parameters and child modules. For stable names, call `register_parameter` or `register_module`. Use `register_buffer` for named tensors outside the parameter list.

## Methods

[Module:forward](/api/nn/module-forward) · [Module:parameters](/api/nn/module-parameters) · [Module:named_parameters](/api/nn/module-named-parameters) · [Module:register_parameter](/api/nn/module-register-parameter) · [Module:register_module](/api/nn/module-register-module) · [Module:register_buffer](/api/nn/module-register-buffer) · [Module:named_buffers](/api/nn/module-named-buffers)

[Module:state_dict](/api/nn/module-state-dict) · [Module:state_view](/api/nn/module-state-view) · [Module:load_state_dict](/api/nn/module-load-state-dict)

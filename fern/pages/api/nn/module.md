---
title: "sm.nn.Module"
---

```lua
sm.nn.Module(forward, parameters, children)
sm.nn.Sequential(...)
sm.nn.Flatten(start_axis, end_axis)
```

Creates a callable module. Calling `model(...)` invokes `forward(model, ...)`.

## Parameters

`forward` is required. `parameters` and `children` are optional dense arrays of Tensor objects and Module objects.

## Returns

A Module. The constructor lists register positional parameters and child modules. For stable names, call `register_parameter` or `register_module`. Use `register_buffer` for named tensors outside the parameter list.

## Methods

[Module:forward](/api/nn/module-forward) · [Module:parameters](/api/nn/module-parameters) · [Module:named_parameters](/api/nn/module-named-parameters) · [Module:register_parameter](/api/nn/module-register-parameter) · [Module:register_module](/api/nn/module-register-module) · [Module:register_buffer](/api/nn/module-register-buffer) · [Module:named_buffers](/api/nn/module-named-buffers)

[Module:state_dict](/api/nn/module-state-dict) · [Module:state_view](/api/nn/module-state-view) · [Module:load_state_dict](/api/nn/module-load-state-dict)

## Containers and flattening

`sm.nn.Sequential(...)` accepts module arguments positionally or as one dense
array. Each layer receives the previous output. Children are registered as
`"1"`, `"2"`, and so on, so their parameters appear in `state_dict` and
`named_parameters` in order. An empty sequential module is the identity.

`sm.nn.Flatten(start_axis, end_axis)` packs the dimensions from `start_axis`
through `end_axis` into one. Axes are one-based; negative end axes count from
the right. The defaults flatten every dimension after the batch axis.
Non-contiguous inputs are packed with a contiguous copy, and gradients flow
through the copy and reshape. When the default is used on a rank-one or scalar
input, the input is returned unchanged.

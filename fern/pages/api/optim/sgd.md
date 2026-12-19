---
title: "sm.optim.SGD"
---

```lua
sm.optim.SGD(parameters, options)
```

Creates an optimizer applying `parameter -= lr * gradient`.

## Parameters

`parameters` is a dense array of FP32 leaf tensors or of [parameter groups](/api/optim/parameter-groups). A flat tensor list ignores duplicate entries. `options.lr` defaults to `0.01`.

## Returns

An [Optimizer](/api/optim/step).

---
title: "sm.nn.Flatten"
---

```lua
sm.nn.Flatten(start_axis, end_axis)
```

Flattens an inclusive one-based axis range into a single extent. The defaults keep the batch axis and flatten every dimension after it (`start_axis = 2`, `end_axis = last`); negative axes count from the right.

## Returns

A parameter-free Module. Non-contiguous inputs are packed before reshaping and gradients flow through the copy. When the default is used on a rank-one or scalar input, the input is returned unchanged. The underlying functional form is `sm.flatten`.

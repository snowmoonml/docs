---
title: "Dropout"
---

## Module

```lua
local layer = sm.nn.Dropout(probability, options)
local layer1d = sm.nn.Dropout1d(probability, options)
local layer2d = sm.nn.Dropout2d(probability, options)
local layer3d = sm.nn.Dropout3d(probability, options)
local output = layer(input, source)
sm.nn.dropout(input, probability, source)
```

The module starts in training mode. In training it zeroes selected
elements and scales survivors by `1 / (1 - probability)`. In evaluation it
returns the original tensor. Use `layer:eval()`, `layer:train()`, or
`layer:call({ training = false }, input)`. `sm.no_grad` controls gradient
recording independently.

- `probability` is the drop probability in `[0, 1)` and defaults to `0.5`.
- `options.seed` initializes the layer's Philox generator. Pass
  `options.generator` instead to share an existing Snowmoon generator.
- `source` optionally supplies a generator or immutable random key for the
  current forward. Reusing an immutable key repeats the mask.
- `input` is an FP32 or BF16 tensor on CPU or CUDA. The output has the same
  shape, device, and dtype.

Save `layer.generator:state_dict()` alongside the training checkpoint to
resume the stream. Evaluation, empty tensors, zero probability, and backward
leave the generator position unchanged.

## Functional operator

```lua
sm.nn.dropout(input, probability, source)
```

The functional operator always applies dropout. A generator or immutable
random key supports FP32 and BF16. Use an immutable key inside `sm.jit` or
`sm.remat`. Passing an unsigned 32-bit integer selects the original FP32
seeded operator. Both forms reuse the forward mask in backward.


`sm.nn.Dropout1d` and `sm.nn.Dropout2d` apply channel-wise spatial dropout for
channels-last `{batch, time, channels}` and
`{batch, height, width, channels}` tensors respectively. A shared random mask
drops entire channels across spatial positions and scales survivors by
`1 / (1 - probability)` in training mode; evaluation returns the input. Both
accept the same probability/options validation and preserve FP32/BF16 dtype
behavior.


`sm.nn.Dropout3d` applies channel-wise spatial dropout to channels-last
`{batch, depth, height, width, channels}` tensors using the same mask/eval
semantics.

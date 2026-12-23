---
title: Neural networks and optimizers
description: Look up layer signatures, tensor shapes, and optimizer defaults.
---

Use `local sm = require("snowmoon")` and `local nn = sm.nn`. In the shapes below,
`B` is the batch size and `...` represents leading dimensions.

## Linear

`nn.Linear(input_features, output_features, seed, device, use_bias)`

Applies a matrix multiply and an optional bias along the last axis.

| | Shape |
| --- | --- |
| Input | `{..., input_features}` |
| Output | `{..., output_features}` |
| Weight | `{output_features, input_features}` |
| Bias | `{output_features}` when enabled |

The device defaults to CPU. The optional seed controls initialization.
The bias starts at zero. Pass `false` as the fifth argument to omit it.

```lua
local sm = require("snowmoon")
local layer = sm.nn.Linear(3, 2, 17)
local x = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
local shape = layer(x):shape()
print(shape[1], shape[2]) -- 2  2
```

## Other layers

| Constructor | Input and output |
| --- | --- |
| `nn.Module(forward, parameters, children)` | Calls `forward(self, ...)`. Register owned tensors and child modules in the two optional lists. `model:parameters()` walks those lists and returns each shared parameter once. |
| `nn.ReLU()` | Preserves shape and maps negative values to zero. |
| `nn.LayerNorm(width, epsilon, device, use_bias)` | Preserves shape and normalizes over the last axis, whose size must equal `width`. Epsilon defaults to `1e-5`. Bias is enabled by default. |
| `nn.Embedding(classes, width, seed, device, options)` | Appends a feature axis of size `width` to the index shape. IDs range from `1` to `classes`. Set `options.padding_index = 0` to make zero an allowed padding ID with a zero output. |
| `nn.Conv1d(in_channels, out_channels, width, options)` | Channels-last input `{B, time, in_channels}` and output `{B, output_time, out_channels}`. |
| `nn.Conv2d(in_channels, out_channels, kernel, options)` | Channels-last input `{B, height, width, in_channels}` and output `{B, output_height, output_width, out_channels}`. |
| `nn.LSTM` / `nn.GRU` | Batch-first `{B, T, input_features}` sequence; supports `num_layers`, `bidirectional`, and inter-layer `dropout`. |
| `nn.TransformerEncoderLayer` / `nn.TransformerEncoder` | Batch-first Transformer encoder block or cloned stack with masks, padding masks, pre/post norm, and optional output norm. |
| `nn.TransformerDecoderLayer` / `nn.TransformerDecoder` | Causal decoder block or cloned stack with self-attention, cross-attention, masks, and optional output norm. |

For an end-to-end example, see [Build a model from layers](/models). For
spatial options, see the [convolution guide](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#two-dimensional-convolution).

## Cross-entropy loss

`nn.cross_entropy(logits, targets)` returns the scalar mean loss. Pass raw
logits of shape `{B, classes}` and `int32` or `int64` targets of shape `{B}` on the same
device. Each target is a class ID in `1..classes`. Create targets with
[`sm.indices`](/api/tensor/indices).

## Optimizers

| Constructor | Settings and defaults |
| --- | --- |
| `sm.optim.SGD(parameters, options)` | `lr = 0.01` |
| `sm.optim.Adam(parameters, options)` | `lr = 0.001`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, coupled `weight_decay = 0` |
| `sm.optim.AdamW(parameters, options)` | `lr = 0.001`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, decoupled `weight_decay = 0.01` |
| `sm.optim.Adamax(parameters, options)` | `lr = 0.002`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, `weight_decay = 0` |
| `sm.optim.NAdam(parameters, options)` | `lr = 0.002`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`, `momentum_decay = 0.004` |
| `sm.optim.Adadelta(parameters, options)` | `lr = 1.0`, `rho = 0.9`, `eps = 1e-6`, `weight_decay = 0` |
| `sm.optim.LBFGS(parameters, options)` | `lr = 1`, `max_iter = 20`, `history_size = 100`, optional `line_search_fn = "strong_wolfe"`; `step(closure)` |

| Method | Behavior |
| --- | --- |
| `optimizer:zero_grad()` | Clears the parameters' `.grad` fields. |
| `optimizer:step([learning_rate])` | Updates parameters that have gradients. An optional rate applies to that update. |
| `optimizer:parameters()` | Returns the optimizer's parameters in order. |
| `optimizer:state_dict()` | Returns settings and per-parameter state. |
| `optimizer:load_state_dict(state)` | Restores state into an optimizer with matching settings and parameter order. |

Save the weights and training progress alongside optimizer state for
[checkpoint resume](/checkpoints).

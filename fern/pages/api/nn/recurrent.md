---
title: "LSTM and GRU layers and cells"
---

```lua
sm.nn.RNN(input_features, hidden_features, options)
sm.nn.RNNCell(input_features, hidden_features, options)
sm.nn.LSTM(input_features, hidden_features, options)
sm.nn.LSTMCell(input_features, hidden_features, options)
sm.nn.GRU(input_features, hidden_features, options)
sm.nn.GRUCell(input_features, hidden_features, options)
```

Sequence layers read `{batch, time, input_features}` tensors in FP32 or FP64 (and BF16 with FP32 computation/gradients via `dtype = "bfloat16"`) and return
`{batch, time, hidden_features * directions}` followed by the final state.
`directions` is `2` when `bidirectional = true` and `1` otherwise. LSTM returns
both hidden and cell state; GRU returns hidden state. For a single-layer,
unidirectional layer (`num_layers = 1`, `bidirectional = false`) each state has
shape `{batch, hidden_features}`. Stacked or bidirectional layers use shape
`{num_layers * directions, batch, hidden_features}`, ordered forward then
reverse for each layer. Omit initial states to use zeros, or pass states from
an earlier call. Use `detach()` on a state to cut gradient flow at a chunk
boundary. A zero-length chunk returns an empty sequence and preserves the
state values.

Cells take a single `{batch, input_features}` step and return updated states.
The sequence-layer options are `seed`, `device`, `dtype` (`"float32"`, `"float64"`, or `"bfloat16"`, default `"float32"`), `bias` (default true),
`num_layers` (positive integer, default `1`), `bidirectional` (boolean, default
`false`), and `dropout` (number in `[0, 1)`, default `0`). Dropout is applied to
the output of each layer before the next layer, except after the final layer,
and is active only in training mode. It has no effect in a single-layer stack.
Cells accept only `seed`, `device`, `dtype`, and `bias`. Float64 inputs, weights, and states preserve float64 outputs and gradients on CPU/CUDA; BF16 keeps FP32 parameters/gradients.

Stacked and bidirectional layers register child layers as `layer1`,
`layer1_reverse`, `layer2`, and so on; state dictionaries therefore contain
paths such as `layer1.weight_ih`, `layer1_reverse.weight_hh`, and
`layer2.bias_ih`. Unidirectional stacks can be split across time chunks exactly
by carrying states. In a bidirectional layer the forward and reverse states
represent opposite sequence endpoints, so carrying states between chunks is not
equivalent to processing the whole sequence in one call.

```lua
local sm = require("snowmoon")
local lstm = sm.nn.LSTM(8, 12, { seed = 17, num_layers = 2, bidirectional = true })
local input = sm.randn({ 4, 6, 8 }, sm.random.generator(1))
local output, hidden, cell = lstm(input)
assert(output:shape()[3] == 24 and hidden:shape()[1] == 4 and cell:shape()[1] == 4)
```


`RNN` and `RNNCell` are vanilla tanh recurrent layers with the same bias,
dtype, stacked, and bidirectional options as LSTM/GRU. Under CUDA
activation-storage autocast (`sm.autocast({ activations = ... })`), recurrent
layers compute in FP32 internally and cast output sequences and hidden/cell
states to the selected storage dtype while keeping parameter and input
gradients in FP32; narrow BF16/FP16 inputs are promoted to FP32 for computation
and cast back to the input storage dtype. Internal gate arithmetic stays wide
so recurrent backward remains differentiable and numerically stable.

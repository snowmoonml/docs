---
title: "LSTM and GRU layers and cells"
---

```lua
sm.nn.LSTM(input_features, hidden_features, options)
sm.nn.LSTMCell(input_features, hidden_features, options)
sm.nn.GRU(input_features, hidden_features, options)
sm.nn.GRUCell(input_features, hidden_features, options)
```

Sequence layers read FP32 `{batch, time, input_features}` and return
`{batch, time, hidden_features}` followed by the final state. LSTM returns
both hidden and cell state. GRU returns hidden state. Each state has shape
`{batch, hidden_features}`. Omit initial states to use zeros, or pass the
state from an earlier chunk. Use `detach()` on a state to cut gradient flow
at a chunk boundary. A zero-length chunk returns the supplied initial state
with an empty sequence.

Cells take a single `{batch, input_features}` step and return updated
states. The options are `seed`, `device`, and `bias`, which defaults to true.

---
title: "sm.cuda.graph"
---

```lua
sm.cuda.graph(fn, example_inputs)
CudaGraph:replay(...)
CudaGraph:replay_into(outputs, ...)
CudaGraph:node_count()
CudaGraph:close()
```

Captures a fixed-signature CUDA inference region. Supply a dense list of
tensor examples. Capture supports eligible pointwise operations, views,
casts, reductions, softmax, packed Linear projections, 2D/3D max/avg/adaptive
pooling primitives, and `unfold3d`/`fold3d` volume windows. Inputs on replay
must match the example shapes, dtypes, and device.

`replay` stages new input values into captured buffers and returns
independent result tensors. `replay_into` copies into the caller's output
tensor array. Capture again after replacing a captured constant tensor or
changing an input signature. Updates to a constant's existing storage are
visible to the graph. `node_count` reports the captured native graph node
count. `close` waits for queued replays before releasing resources.

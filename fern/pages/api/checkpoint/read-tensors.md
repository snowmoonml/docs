---
title: "sm.checkpoint.read_tensors"
---

```lua
sm.checkpoint.read_tensors(path, options)
```

Reads one Safetensors file or a sharded Safetensors index (`*.safetensors.index.json`) for a model conversion or inspection.

## Parameters

- `path` is the file or shard index to read. For a shard index, tensor names are
  validated against each shard header and the returned metadata includes the
  index's `total_size` plus user metadata.
- Set `options.float16 = "float32"` to widen stored F16 values to FP32. F16 NaNs become quiet FP32 NaNs. The reader rejects F16 by default.

## Returns

Two tables. The first maps tensor names to CPU tensors, and the second contains string metadata and is empty when the file has none. Supported encodings are F32, BF16, I32, and I64. The reader validates the header and payload ranges before allocating tensors.

## Example

```lua
local tensors = sm.checkpoint.read_tensors("external.safetensors")
model:load_state_dict({
    weight = tensors.kernel:transpose(1, 2),
    bias = tensors.bias,
})
```

This example maps a dense layer that stores its kernel in input-by-output order to Snowmoon's output-by-input layout.

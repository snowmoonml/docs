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
- `options.device` selects the returned tensor device (`"cpu"` default or `"cuda"` when available); sharded reads materialize all tensors on that device after validating the index/shards.
- `options.dtype` casts every floating-point returned tensor to a floating dtype (`"float32"`, `"float64"`, `"float16"`, or `"bfloat16"`); non-floating tensors keep their stored dtype. The option validates before reading and composes with `float16 = "float32"` and `device`.
- `options.mmap = true` maps the file or each shard in the index and returns
  read-only zero-copy CPU tensor views when a native tensor's payload offset is
  aligned for its dtype. With `device = "cuda"`, an aligned native payload
  whose dtype matches the requested dtype copies directly from the mapping
  into writable device storage. Unaligned payloads and encodings that need
  conversion use the regular copy path. Each zero-copy CPU view
  retains the mapping after the source file is closed, atomically replaced, or
  removed. The mapping releases when the last view or alias is collected.
  Treat mapped file contents as immutable and use atomic replacement for
  updates. Writes to a read-only tensor raise. The same option is available
  on `read_tensor` and `with_tensors`.

## Returns

Two tables. The first maps tensor names to tensors on `options.device` (CPU by default), and the second contains string metadata and is empty when the file has none. Supported encodings are F32, F64, F16 (with `float16 = "float32"`), BF16, I32, I64, BOOL, and widened import encodings U8/I8/I16/U16 (returned as `int32`), U32 (returned as `int64`), and F8_E4M3/F8_E5M2 (decoded to `float32`, preserving signed zero, infinities for E5M2, and NaNs; E4M3FN has no infinities and marks exponent 15/mantissa 7 as NaN). The reader validates the header and payload ranges before allocating tensors.

## Example

```lua
local tensors = sm.checkpoint.read_tensors("external.safetensors")
model:load_state_dict({
    weight = tensors.kernel:transpose(1, 2),
    bias = tensors.bias,
})
```

This example maps a dense layer that stores its kernel in input-by-output order to Snowmoon's output-by-input layout.

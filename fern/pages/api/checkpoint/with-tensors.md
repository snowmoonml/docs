---
title: "sm.checkpoint.with_tensors"
---

```lua
sm.checkpoint.with_tensors(path, fn, options)
```

Validates a single Safetensors file or the shard headers in a Safetensors
index, then calls `fn(read, names, metadata)`. The reader closes when the
callback returns or raises. The function returns the callback's first result.

`names` contains the tensor names in sorted order. `metadata` contains the
file's string metadata, or the index metadata for a sharded checkpoint. Use
`read(name, tensor_options)` inside the callback in any order. Returned tensors
remain usable afterward. Use the same tensor object wherever the model ties a
weight.

| Tensor option | Behavior |
| --- | --- |
| `shape` | Validates the named tensor's exact shape before reading its payload. |
| `source_dtype` | Validates the decoded dtype (`"bfloat16"`, `"float16"`, `"int32"`, `"float32"`, ...) or the raw Safetensors encoding tag (such as `"U8"` or `"F8_E4M3"`). |
| `dtype` | Selects the returned dtype. Defaults to the decoded file dtype. A floating tensor can be converted to another floating dtype. |
| `device` | Selects `"cpu"` or `"cuda"`. Defaults to `"cpu"`. |

Set the outer `options.mmap = true` to map the file or its shards before
calling `fn`. An aligned native CPU tensor can be a read-only zero-copy view.
Its storage stays mapped while the tensor or any of its aliases is live.
Clone the view to get writable storage. Set the outer
`options.float16 = "float32"` to enable F16 decoding.
For `read(name, { device = "cuda" })`, an aligned native payload with a matching
dtype copies directly from the mapping into writable device storage.
U8/I8/I16/U16 decode to `int32`, U32 decodes to `int64`, and F8_E4M3/F8_E5M2
decode to `float32`; widened integer tensors keep their canonical integer dtype
unless a floating conversion is requested.
Tensors start with gradient tracking disabled. Use writable storage for
parameters, then call `requires_grad_()` before constructing the optimizer.

```lua
local sm = require("snowmoon")
sm.checkpoint.write_tensors("demo.safetensors", {
    ["projection.weight"] = sm.tensor({ 2, 3 }, { 1, 2 }),
})
local layer = sm.checkpoint.with_tensors("demo.safetensors", function(read)
    local weight = read("projection.weight", { shape = { 1, 2 }, dtype = "float32" })
    return sm.nn.Linear(2, 1, { weight = weight, bias = false })
end)
print(layer(sm.tensor({ 4, 5 })):get(1))
```

```text
23
```

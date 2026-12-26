---
title: "sm.checkpoint.with_tensors"
---

```lua
sm.checkpoint.with_tensors(path, fn, options)
```

Opens a single Safetensors file, validates its header, and calls
`fn(read, names, metadata)`. The file closes when the callback returns or
raises. The function returns the callback's first result.

`names` contains the tensor names in sorted order. `metadata` contains the
file's string metadata. The callback can read tensors in any order with
`read(name, tensor_options)`. Each call materializes the requested tensor,
which remains usable after the file closes. Use the same tensor object
wherever the model ties a weight.

| Tensor option | Behavior |
| --- | --- |
| `shape` | Validates the named tensor's exact shape before reading its payload. |
| `source_dtype` | Validates the decoded dtype (`"bfloat16"`, `"float16"`, `"int32"`, `"float32"`, ...) or the raw Safetensors encoding tag (such as `"U8"` or `"F8_E4M3"`). |
| `dtype` | Selects the returned dtype. Defaults to the decoded file dtype. Conversions are available between FP32 and BF16. |
| `device` | Selects `"cpu"` or `"cuda"`. Defaults to `"cpu"`. |

Pass `{ float16 = "float32" }` as the outer `options` to enable F16 decoding.
U8/I8/I16/U16 decode to `int32`, U32 decodes to `int64`, and F8_E4M3/F8_E5M2
decode to `float32`; widened integer tensors keep their canonical integer dtype
unless a floating conversion is requested.
The reader returns tensors that start with gradient tracking disabled. Mark
trainable parameters with `requires_grad_()` before constructing the optimizer.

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

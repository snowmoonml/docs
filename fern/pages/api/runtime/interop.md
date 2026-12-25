---
title: "DLPack and ONNX interoperability"
---

```lua
sm.to_dlpack(tensor, options)
sm.from_dlpack(handle_or_pointer, options)
DLPackHandle:take()
DLPackHandle:close()
sm.export_onnx(path, forward, example_inputs, options)
```

`to_dlpack` creates an independent CPU snapshot for a native consumer in
the same process. The default ABI is versioned. Use `legacy = true` for
the original managed tensor ABI. `take` transfers ownership to the
consumer, which must invoke the deleter. Call `close` to release an
untransferred handle.

`from_dlpack` consumes a managed tensor on success and copies by default.
Choose `device = "cpu"` or `"cuda"` to select the destination. Use
`copy = false` only for a read-only CPU view. Keep all aliases read-only
for the lifetime of shared storage.

`export_onnx` writes an opset 18 inference graph with embedded weights. Use
an evaluation-mode module or a forward function and fixed-shape example
tensors. Options include `input_names`, `output_names`, and
`overwrite = true`. Supported floating dtypes are `float32`, `float64`,
`float16`, and `bfloat16`, alongside `int32`, `int64`, and `bool` storage.
The lowering covers elementwise arithmetic/activations (including `sin`, `cos`,
`tan`, inverse/hyperbolic trig ops, `erfc`, `exp2`, and NaN-aware
`fmax`/`fmin` via `IsNaN`+`Max`/`Min`+`Where`), comparisons/`where`,
casts, views/transposes/reshape/expand/unsqueeze/select/slice/concat/stack,
gather/embedding lookups, reductions, softmax, `Pad` (constant fill), `CumSum`,
and SiLU. Consequently C2 composites such as `tril`/`triu`, `roll`, `flip`,
`repeat_interleave`, `index_select`, `searchsorted`, and `one_hot` lower
through their primitive graph and export with deterministic bytes; dynamic or
host-value-dependent operations such as `masked_select` and `bincount` raise
their eager-only capture errors. Unsupported operations and tensor-data-dependent
Lua branches raise before the file is published. Exported graphs were validated
with ONNX 1.24 `checker.check_model` and matched `ReferenceEvaluator` outputs
exactly for the C2 composite and float64 fixture cases.

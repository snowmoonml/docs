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
the same process. The default ABI is versioned (flags = `IS_COPIED`). Use
`legacy = true` for the original managed tensor ABI. `take` transfers ownership
to the consumer, which must invoke the deleter. Call `close` to release an
untransferred handle.

`from_dlpack` consumes a managed tensor on success and copies by default.
Choose `device = "cpu"` or `"cuda"` to select the destination. Use
`copy = false` for a zero-copy CPU or CUDA view; the requested target device
must match the DLPack tensor device, and CUDA zero-copy import checks the active
device and synchronizes before exposing shared storage. Versioned `flags` are
honored: `READ_ONLY` (bit 0) produces a read-only Snowmoon view, `IS_COPIED`
(bit 1) is accepted, and `IS_SUBBYTE_TYPE_PADDED` (bit 2) is rejected because
sub-byte packed types are unsupported; higher flag bits are rejected as well.
Versioned zero-copy pointers without `READ_ONLY` expose writable aliases, while
legacy pointers remain read-only. Keep all aliases valid for the lifetime of
shared storage.

`export_onnx` writes an opset 18 inference graph with embedded weights. Use
an evaluation-mode module or a forward function and fixed-shape example
tensors. Options include `input_names`, `output_names`, and
`overwrite = true`. Supported floating dtypes are `float32`, `float64`,
`float16`, and `bfloat16`, alongside `int32`, `int64`, and `bool` storage.
The lowering covers elementwise arithmetic/activations (including `sin`, `cos`,
`tan`, inverse/hyperbolic trig ops, `erfc`, `exp2`, `expm1` via `Exp`+`Sub`,
`log1p` via `Add`+`Log`, floating predicates `isnan`/`isinf`/`isfinite` via
`IsNaN`/`IsInf`/`Or`+`Not`, `logaddexp` via `Max`+`Abs`/`Exp`/`Log`,
`fmax`/`fmin` via `IsNaN`+`Max`/`Min`+`Where`, and `atan2` via opset-18
`Atan` plus quadrant `Less`/`Where`/`And`/`Not` selection), comparisons/`where`
(with explicit result casts), `cbrt` via `Sign`+`Abs`+`Pow`+`Mul`, `sinc` via
`Sin`+`Div`+`Equal`+`Where`, `binary_cross_entropy_elements` via
`Softplus`+`Neg`+`Mul`/`Add`, casts, views/transposes/reshape/expand/
`Squeeze`/`Unsqueeze`/select/slice/concat/stack, channels-last 2D/3D pooling
with NCHW/NCDHW transposes (`pool2d` supports `ceil_mode`, including average
pool clipped-denominator behavior via explicit zero padding for
`count_include_pad`; `pool3d` rejects `divisor_override` and average dilation
in opset 18; `adaptive_pool3d` lowers exactly-divisible grids via
`AveragePool`/`MaxPool` and non-divisible grids up to 4096 output cells via
per-cell `Slice`+`ReduceMean`/`ReduceMax`+`Concat`), `unfold1d`/`unfold2d`/
`unfold3d` via zero `Pad` + `Slice`/`Unsqueeze`/`Concat`, `fold2d`/`fold3d`
via `Slice`/`Reshape`/`Transpose`+`ScatterElements`, reflection/replication/
circular padding, `order_indices` via multi-output `TopK` (enabling
`topk`/`sort`/`argsort`/`kthvalue` export), `attention_scope_mask` constant
masks, eval-mode `Module:training_mode()` reads for ONNX export
(BatchNorm/Dropout/Transformer eval export), `resize_axis_lookup` constant
tables (nearest/bilinear `resize2d` and `nn.Upsample`), rectangular `bilinear`,
`depthwise2d` via NHWC/NCHW transposes and grouped `Conv`, `quantized_linear`
via export-time dequantization of constant packed weights/scales (nonconstant
buffers raise explicitly), `scatter`/`scatter_add` via `ScatterElements` and
one-based-to-zero-based index conversion, fixed-capacity `nonzero_fixed` via
`NonZero`+`Transpose`/`Shape`+`Slice`+`Pad`/`Concat`/`Reshape`,
`embedding_bag`/`weighted_embedding_bag` via gathered rows, a static bag
membership matrix and `MatMul`/`ReduceSum`, gather/embedding lookups including
zero-padding rows, `reduce-min`/`reduce-max` backed `all`/`any`,
`argmax`/`argmin` via `ArgMax`/`ArgMin` plus one-based shift and optional
`int32` casts, `attention_document_mask` (dynamic document-ID equality/nonzero
and causal masking) and `attention_position_mask` (dynamic key positions with
window/sink bounds) via comparison/logical graphs, `rope_tables` via cast/reshape/
`MatMul`/`Cos`/`Sin`/`Concat` frequency tables (including linear scaling and
YaRN path) enabling explicit-position Llama export, `gather_nd`/`scatter_nd`
through traceable gather/scatter graphs, traceable `index_fill` plus
`index_add`/`index_copy` scatter graphs, fixed-length `bincount` via
`one_hot`/`CumSum`/`ReduceSum`, `select_class` via reshape + `GatherElements` (enabling
CrossEntropyLoss/NLLLoss/MultiMarginLoss export), `cross_entropy_targets`
ignore/mask indicators via `Equal`/`Not`/`Where` (enabling ignore-index and
masked loss export), `var`/`std` via `ReduceMean`/`ReduceSum`/`Sqrt` with
axis/keepdim/correction semantics, reductions, softmax, `Pad` (constant fill),
`CumSum`, and SiLU.
Recurrent default states lower to static zero initializers for
`RNN`/`GRU`/`LSTM` and cells. Linalg lowerings cover `diag`/`diag_embed`,
partial-pivoting `lu`, traceable `qr` (`mode="r"`, reduced and complete),
`det`/`inv`/`slogdet`/`pinv`/`matrix_rank`/`matrix_norm`/`vector_norm`/`cross`,
`cholesky`, `solve`, `lstsq`, `svd`, `eigh`, `cholesky_solve`, traceable
`cholesky_inverse` (factor-derived identity), explicit-scaling
`matrix_exp`, `cond`, `lu_solve`, `diagflat`, `cov`/`corrcoef` (including
weighted captures), and `block_diag`; also covered are `cummax`/`cummin`,
Transformer encoder/decoder layers, functional `embedding` (including
zero-padding), functional fold/unfold forms, Llama decoder forward (tiny
fixture with embedded weights, including explicit `position_ids` through
`rope_tables`), TinyStories GPT-Neo forward, tiny GPT-2 forward, and additional
normalization/pooling/convolution module exports. Consequently C2 composites
such as `tril`/`triu`, `roll`, `flip`, `repeat_interleave`, `index_select`,
`searchsorted`, and `one_hot` lower through their primitive graph.

Dynamic or host-value-dependent operations such as `masked_select` and
`bincount` without `options.length` raise eager-only capture errors. Unsupported operations and
tensor-data-dependent Lua branches raise before the file is published; failed
exports preserve an existing target and deterministic exports produce identical
bytes.

## Local external validation

`tests/jit/onnx_export_test.lua` can write each exported graph with its input
and output binary tensors and `manifest.json`. Run:

```sh
make test-onnx-external
# or with a specific Python environment:
make test-onnx-external ONNX_PYTHON=/path/to/python
```

The target requires Python `onnx` and `numpy` (validated with ONNX 1.24.0 and
NumPy 2.5.5; the engine itself remains Python-free). It invokes
`tests/jit/onnx_validate.py`, which runs `onnx.checker.check_model(...,
full_check=True)` and executes every graph with
`onnx.reference.ReferenceEvaluator`, comparing integer/bool outputs exactly
and floating outputs with dtype-appropriate tolerances. All 92 graphs in the
export fixture suite pass checker and reference execution (maximum observed
float absolute error `3.81e-6`). The release suite runs the same validation
when Python `onnx`/`numpy` are available and otherwise prints a skip notice.
Validation is still separate from the C++ ONNX Runtime SmolLM2 check documented
in the benchmark README; the local script provides independent schema and
reference-runtime feedback for each lowering.

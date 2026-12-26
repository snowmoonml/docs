---
title: "LoRA adapter layers"
---

```lua
sm.nn.lora.attach(model, options)
sm.nn.lora.merge(model)
sm.nn.lora.unmerge(model)
sm.nn.lora.parameters(model)
sm.checkpoint.save_adapter(path, model, options)
sm.checkpoint.load_adapter(path, model)
```

Load your base model's weights before attaching adapters. Select exact
module paths or `targets = "all-linear"`. For a single Linear layer,
omit targets. Set `rank` and optionally `alpha`, `dropout`, `dtype`
(`"float32"`, `"float64"`, or `"bfloat16"`), and a random seed or generator. Attach before building the optimizer or JIT
function. Base parameters are frozen. Train the adapter parameters
returned by `sm.nn.lora.parameters`.

The adapter file stores factor matrices and settings in Snowmoon's
Safetensors layout. Load it against the same base weights. Save a full
training checkpoint separately to restore optimizer and RNG state.


`sm.nn.lora.merge(model)` folds every attached adapter into its base Linear
weight and skips the adapter path during forward calls; it returns the model.
Float64 adapters and target weights preserve FP64 outputs, gradients, and
merge arithmetic; BF16 adapters keep FP32 gradients. Targets sharing the same
base weight are rejected because one merged weight cannot preserve distinct
adapters. Adapter factors remain attached, and
`sm.nn.lora.unmerge(model)` subtracts the stored merge delta and restores the
adapter path. Merging an already merged adapter or unmerging an unmerged one is
rejected. `load_adapter`/restore refuses attached merged adapters; unmerge
first. BF16 base weights are adjusted in FP32 and cast back to BF16, so decode
rounding is possible. Merge/unmerge are eager-only and cannot be traced by
`sm.jit` or `sm.remat`.

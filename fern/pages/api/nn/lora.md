---
title: "LoRA adapter layers"
---

```lua
sm.nn.lora.attach(model, options)
sm.nn.lora.parameters(model)
sm.checkpoint.save_adapter(path, model, options)
sm.checkpoint.load_adapter(path, model)
```

Load your base model's weights before attaching adapters. Select exact
module paths or `targets = "all-linear"`. For a single Linear layer,
omit targets. Set `rank` and optionally `alpha`, `dropout`, and a
random seed or generator. Attach before building the optimizer or JIT
function. Base parameters are frozen. Train the adapter parameters
returned by `sm.nn.lora.parameters`.

The adapter file stores factor matrices and settings in Snowmoon's
Safetensors layout. Load it against the same base weights. Save a full
training checkpoint separately to restore optimizer and RNG state.

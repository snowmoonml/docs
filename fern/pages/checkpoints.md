---
title: Save and resume training
description: Save model and optimizer state together and resume from a fresh process.
---

## Save your own training loop

Save after an optimizer update. Give each component a stable name, and rebuild the same model and optimizer before loading in a fresh process.

```lua
local sm = require("snowmoon")
local model = sm.nn.Module(function(self) return self.weight end)
    :register_parameter("weight", sm.zeros({}, { requires_grad = true }))
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.01 })
local rng = sm.random.generator(42)
local components = { model = model, optimizer = optimizer, rng = rng }

if arg[1] == "resume" then
    sm.checkpoint.load("run.chk", components)
end

optimizer:zero_grad()
local target = sm.rand({}, rng)
local error = model() - target
local loss = error * error
loss:backward()
optimizer:step()

local output = arg[1] == "resume" and "continued.chk" or "run.chk"
sm.checkpoint.save(output, components)
```

Save this as `checkpoint.lua` and run it in a directory where both output names are available.

```sh
snowmoon run checkpoint.lua
snowmoon run checkpoint.lua resume
```

For a real dataset, also save the completed update and next sample or batch position. A custom component uses `state_dict()` to save its state and `prepare_load_state_dict(saved)` to validate it and return a function that applies it. Loading validates all components before applying the prepared state. An existing output requires `{ overwrite = true }` as the third argument to `save`.

## Resume the Shakespeare example

On a CUDA host, run these commands from the engine checkout. Choose new checkpoint filenames if you have run the commands before.

```sh
sh examples/tiny_gpt/fetch_shakespeare.sh build/tiny-shakespeare.txt
snowmoon run examples/tiny_gpt/shakespeare_char.lua \
  --device cuda --steps 4 --microbatch 8 --checkpoint build/first.chk
snowmoon run examples/tiny_gpt/shakespeare_char.lua \
  --resume build/first.chk --steps 8 --checkpoint build/continued.chk
```

`--steps 8` is the total update target. Resume reads the resolved recipe embedded in the checkpoint. Keep the same corpus contents, model settings, and microbatch size. The example also writes a readable `.settings.lua` export. Reproducibility depends on the runtime, hardware, and operations used.

See the [engine checkpoint guide](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#save-and-resume-a-training-run) for the custom-component contract.

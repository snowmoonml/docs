---
title: Save and resume training
description: Save model and optimizer state together and resume from a fresh process.
---

## Choose what to save

| Goal | API |
| --- | --- |
| Inspect the tensors a model currently uses | [`model:state_view()`](/api/nn/module-state-view) |
| Copy model state in memory | [`model:state_dict()`](/api/nn/module-state-dict) |
| Save a model to disk for later evaluation | `sm.checkpoint.save("model.chk", { model = model })` |
| Continue a training run | Save the model, optimizer, data position, and any RNG or progress state the next update depends on. |

Save between completed optimizer updates. Give each component a stable name and supply the same component names when you load. Rebuild the model architecture, optimizer groups, and loader settings first. [Checkpoint API](/api/checkpoint/save)

## Resume a small classifier

This CPU example trains for one pass over seven examples in three batches. The indexed loader uses a fixed shuffle and saves its position. Two separate processes can train the first two updates and the final update.

```lua
local sm = require("snowmoon")
local output, stop, resume = arg[1], tonumber(arg[2]), arg[3]
assert(output and stop and stop >= 1 and stop <= 3 and stop % 1 == 0,
    "usage: checkpoint.lua OUTPUT STOP_UPDATE [RESUME_FROM]")

local training_rows = {
    {-2, -1, 1}, {-1, -2, 1}, {-2, 0, 1},
    {1, 2, 2}, {2, 1, 2}, {1, 0, 2}, {2, 2, 2},
}
local function pack(rows, ids)
    local features, labels = {}, {}
    for i, id in ipairs(ids) do
        local row = rows[id]
        features[2 * i - 1], features[2 * i] = row[1], row[2]
        labels[i] = row[3]
    end
    return sm.tensor(features, {#ids, 2}), sm.indices(labels), ids
end

local dataset = { size = #training_rows }
function dataset:get_batch(ids)
    return pack(training_rows, ids)
end
function dataset:fingerprint()
    return "checkpoint-tutorial-rows"
end

local batch_size = 3
local loader = sm.data.batches(dataset, {batch_size = batch_size, seed = 42})
local model = sm.nn.Linear(2, 2, 17)
local optimizer = sm.optim.AdamW(model:parameters(), {lr = 0.08})
local components = {model = model, optimizer = optimizer, data = loader}
if resume then
    sm.checkpoint.load(resume, components)
end

local completed = math.ceil(loader:state_dict().position / batch_size)
assert(stop >= completed, "stop update precedes the checkpoint")
for update = completed + 1, stop do
    local inputs, targets, ids = loader()
    optimizer:zero_grad()
    local loss = sm.nn.cross_entropy(model(inputs), targets)
    loss:backward()
    optimizer:step()
    print(("update %d | examples %s | loss %.4f"):format(
        update, table.concat(ids, ","), loss:get()))
end

local inputs, targets = pack({{-1, 0, 1}, {1, 1, 2}}, {1, 2})
local predictions = sm.no_grad(function()
    return model(inputs):argmax(2)
end)
local correct = 0
for i = 1, targets:numel() do
    if predictions:get(i) == targets:get(i) then
        correct = correct + 1
    end
end
print(("held out %d/%d correct"):format(correct, targets:numel()))

sm.checkpoint.save(output, components)
```

Save this as `checkpoint.lua` and run it in a directory with the output names available.

```sh
snowmoon run checkpoint.lua full.chk 3
snowmoon run checkpoint.lua partial.chk 2
snowmoon run checkpoint.lua resumed.chk 3 partial.chk
cmp full.chk resumed.chk
```

The resumed run prints the final batch and the held-out score. On the same CPU setup, `cmp` succeeds silently.

```text
update 3 | examples 1 | loss 0.2625
held out 2/2 correct
```

Here the update count follows from the loader position because each batch gets one update and the loop makes one pass. For longer recipes, include an explicit update counter, scheduler state, and any RNG state used for dropout or augmentation. The example's fingerprint identifies its fixed training rows. For an external dataset, use an identity derived from the dataset contents. [Indexed batches and checkpoints](/api/data/batches#checkpointing)

To restore the shuffle, learning rate, and validation position across epoch boundaries, follow [Train and resume across epochs](/training-epochs).

A custom component uses `state_dict()` to save its state and `prepare_load_state_dict(saved)` to validate it and return a function that applies it. Loading validates all components before applying the prepared state. The returned commit must apply staged state without failure; a failed custom commit is not rolled back automatically and requires a fresh process/restore. An existing output requires `{ overwrite = true }` as the third argument to `save`.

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

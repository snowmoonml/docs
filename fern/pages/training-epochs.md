---
title: Train and resume across epochs
description: Shuffle each epoch, weight short batches correctly, and restart at an update boundary.
---

Train a small classifier for two epochs. Each epoch shuffles seven examples into batches of 3, 3, and 1. Each batch makes one optimizer update. The script validates on five held-out examples after each epoch and saves a checkpoint when it reaches the requested update.

## Run the training loop

Save the following as `train-epochs.lua`. It uses only public Snowmoon APIs and requires no data download.

```lua
local sm = require("snowmoon")
local device, output, stop, resume = arg[1], arg[2], tonumber(arg[3]), arg[4]
local epochs, batch_size, microbatch_size = 2, 3, 2

local function dataset(rows, identity)
    return {
        size = #rows,
        fingerprint = function() return identity end,
        get_batch = function(_, ids)
            local features, labels = {}, {}
            for i, id in ipairs(ids) do
                local row = rows[id]
                features[2 * i - 1], features[2 * i] = row[1], row[2]
                labels[i] = row[3]
            end
            return sm.tensor(features, {#ids, 2}, {device = device}),
                sm.indices(labels, nil, {device = device}), ids
        end,
    }
end

local train = dataset({
    {-2, -1, 1}, {-1, -2, 1}, {-2, 0, 1},
    {1, 2, 2}, {2, 1, 2}, {1, 0, 2}, {2, 2, 2},
}, "training-epochs-example")
local held_out = dataset({
    {-1, 0, 1}, {1, 1, 2}, {-1, -1, 1}, {3, 0, 2}, {0, 2, 2},
}, "held-out-epochs-example")

local updates_per_epoch = math.ceil(train.size / batch_size)
local total_updates = epochs * updates_per_epoch
assert((device == "cpu" or device == "cuda") and output and stop and
    stop >= 1 and stop <= total_updates and stop % 1 == 0,
    "usage: train-epochs.lua cpu|cuda OUTPUT STOP_UPDATE [RESUME_FROM]")

local function epoch_loader(epoch)
    return sm.data.batches(train, {batch_size = batch_size, seed = 9137 * epoch + 1})
end

local progress = {epoch = 1, updates = 0, loader = epoch_loader(1)}
function progress:state_dict()
    return {epoch = self.epoch, updates = self.updates, data = self.loader:state_dict()}
end
function progress:prepare_load_state_dict(saved)
    local completed = saved.updates
    assert(type(completed) == "number" and completed >= 0 and
        completed <= total_updates and completed % 1 == 0, "invalid completed update count")
    local epoch = math.min(epochs, math.floor(completed / updates_per_epoch) + 1)
    assert(saved.epoch == epoch, "epoch does not match the completed updates")
    local seen = math.min(train.size, (completed - (epoch - 1) * updates_per_epoch) * batch_size)
    assert(saved.data.position == seen, "data cursor does not match the completed updates")
    local loader = epoch_loader(epoch)
    loader:load_state_dict(saved.data)
    return function()
        self.epoch, self.updates, self.loader = epoch, completed, loader
    end
end

local model = sm.nn.Linear(2, 2, 17, device)
local optimizer = sm.optim.AdamW(model:parameters(), {lr = 0.08})
local components = {model = model, optimizer = optimizer, progress = progress}
if resume then sm.checkpoint.load(resume, components) end
assert(stop >= progress.updates, "stop update precedes the checkpoint")

local function validate(epoch)
    local loss_sum, correct, count = 0, 0, 0
    for inputs, targets, ids in sm.data.batches(held_out, {batch_size = batch_size}) do
        local logits = model(inputs)
        loss_sum = loss_sum + sm.nn.cross_entropy(logits, targets):get() * #ids
        local predicted = logits:argmax(2, false, "int32"):to_table()
        for i, label in ipairs(targets:to_table()) do
            if predicted[i] == label then correct = correct + 1 end
        end
        count = count + #ids
    end
    print(("validation epoch %d | loss %.9g | %d/%d correct"):format(
        epoch, loss_sum / count, correct, count))
end

for update = progress.updates + 1, stop do
    local inputs, targets, ids = progress.loader()
    local rate = update <= updates_per_epoch and 0.08 or 0.03
    local loss_sum = 0
    optimizer:zero_grad()
    for first = 1, #ids, microbatch_size do
        local last = math.min(first + microbatch_size - 1, #ids)
        local count = last - first + 1
        local features = inputs:slice(1, first, last)
        local labels = targets:slice(1, first, last)
        local dropped = sm.nn.dropout(features, 0.125, 100 * update + first)
        local loss = sm.nn.cross_entropy(model(dropped), labels)
        loss_sum = loss_sum + loss:get() * count
        local contribution = loss * (count / #ids)
        contribution:backward()
    end
    optimizer:step(rate)
    progress.updates = update
    print(("update %d | epoch %d | ids %s | lr %.2f | loss %.9g"):format(
        update, progress.epoch, table.concat(ids, ","), rate, loss_sum / #ids))
    if update % updates_per_epoch == 0 then
        sm.no_grad(validate, progress.epoch)
        if progress.epoch < epochs then
            progress.epoch = progress.epoch + 1
            progress.loader = epoch_loader(progress.epoch)
        end
    end
end
sm.checkpoint.save(output, components)
```

## Compare uninterrupted and resumed runs

Run these commands in a folder where the output filenames are available. Update 3 stops after epoch one's validation. Update 4 stops after the first batch of epoch two.

```sh
(
    set -eu
    device=cpu
    snowmoon run train-epochs.lua "$device" full.chk 6 > full.log
    for cut in 3 4; do
        snowmoon run train-epochs.lua "$device" "part-$cut.chk" "$cut" > "part-$cut.log"
        snowmoon run train-epochs.lua "$device" "resumed-$cut.chk" 6 "part-$cut.chk" > "resumed-$cut.log"
        cat "part-$cut.log" "resumed-$cut.log" > "joined-$cut.log"
        cmp full.log "joined-$cut.log"
        cmp full.chk "resumed-$cut.chk"
    done
    tail -n 1 full.log
)
```

Both comparisons should succeed silently. The CPU run ends with this validation result.

```text
validation epoch 2 | loss 0.411285335 | 4/5 correct
```

On a CUDA host, use `device=cuda` in a fresh folder. Compare runs on the same device and configuration. Small numerical differences between CPU and CUDA can change the printed losses. [Numerical behavior](/numerics#compare-runs-at-the-right-level)

## What the checkpoint recovers

| State | How it continues |
| --- | --- |
| Model and AdamW | The checkpoint restores the weights and optimizer moments into freshly constructed objects. |
| Epoch and data cursor | The progress component builds the saved epoch's shuffle, validates the source identity and cursor, then hands the checkpoint loader a function that applies the prepared state. Restore reads no previously consumed batches. |
| Update and learning rate | The rate is a function of the global update number. The first update of epoch two uses `0.03` whether it starts in the original process or after a restart. An optimizer group with an explicit learning rate keeps that rate. |
| Dropout | Each mask derives its seed from the update number and microbatch offset. Save the RNG component when a recipe uses a mutable random stream. |
| Validation | Finish validation before moving to the next epoch and saving at the boundary. The next process starts the new epoch with the previous validation already recorded. |

Scale each microbatch mean by its fraction of the effective batch. For a batch of three split into two and one examples, the weights are `2/3` and `1/3`. Likewise, weight each validation mean by its number of examples before computing the overall mean. [Microbatch accumulation](/batching) · [Checkpoint components](/api/checkpoint/load)

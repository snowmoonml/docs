---
title: "sm.checkpoint.load_weights"
---

```lua
sm.checkpoint.load_weights(path, model, options)
```

Loads named parameters and persistent buffers into an existing model. Paths ending in `.safetensors` use Safetensors. For a native Snowmoon checkpoint, the other components are skipped.

## Parameters

- `path` is a native checkpoint or a single Safetensors file.
- `model` is the destination module. Its existing device and tensors are preserved.
- `options.component` selects a module in a native checkpoint and defaults to `"model"`. Safetensors stores a flat set of named tensors.
- `options.float16 = "float32"` explicitly widens Safetensors F16 tensors on import. The destination must expect FP32 for those tensors.

## Returns

The destination model.

## Errors

The component must exist. The saved tensor names, shapes, and dtypes must match the model. The loader reports validation failures before applying values.

## Example

```lua
sm.checkpoint.save_weights("model.safetensors", trained_model)
sm.checkpoint.load_weights("model.safetensors", fresh_model)
```

For model-specific renaming, layout changes, or casts, use [`sm.checkpoint.read_tensors`](/api/checkpoint/read-tensors) and apply the resulting state with [`Module:load_state_dict`](/api/nn/module-load-state-dict).

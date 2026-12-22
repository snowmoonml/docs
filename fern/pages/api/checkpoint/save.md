---
title: "sm.checkpoint.save"
---

```lua
sm.checkpoint.save(path, components, options)
```

Writes named tensor and state components to a checkpoint file.

## Parameters

`components` is a nonempty, plain table mapping stable names to modules, tensors, or objects with `state_dict` and `prepare_load_state_dict` methods. `options.overwrite` defaults to `false`.

Pass a module directly to save its parameters and persistent buffers. The writer reads these tensors during the synchronous call, so save between training updates.

Save an optimizer beside its model to associate optimizer state with named parameters. A bound optimizer requires all its parameters to have names in the saved modules.

## Returns

No values. The file is published atomically.

## Errors

Rejects existing files without overwrite enabled, invalid names, and tensor entries that share backing storage.

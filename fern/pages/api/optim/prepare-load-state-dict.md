---
title: "Optimizer:prepare_load_state_dict"
---

```lua
Optimizer:prepare_load_state_dict(data)
```

Prepares an optimizer snapshot for a staged restore.

Recreate the same optimizer and parameter order before loading. Grouped snapshots also require the same groups, with matching counts, effective settings, and learning rate inheritance.

## Returns

A no-argument function that commits the prepared state when called. Preparation itself leaves live optimizer state unchanged.

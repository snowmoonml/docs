---
title: "Optimizer step hooks"
---

```lua
Optimizer:register_step_pre_hook(hook)
Optimizer:register_step_post_hook(hook)
Optimizer:register_state_dict_pre_hook(hook)
Optimizer:register_state_dict_post_hook(hook)
Optimizer:register_load_state_dict_pre_hook(hook)
Optimizer:register_load_state_dict_post_hook(hook)
```

Registers an eager step hook and returns a handle with `handle:remove()`.
Hooks are called in registration order as `hook(optimizer, context)` where
`context` contains `learning_rate`, `gradients`, and `active_count`. Pre hooks
run before parameter updates and post hooks run after updates; hook errors
propagate without being swallowed.


`register_state_dict_pre_hook`, `register_state_dict_post_hook`,
`register_load_state_dict_pre_hook`, and
`register_load_state_dict_post_hook` receive `(optimizer, state_dict)` and run
around `state_dict()` and `load_state_dict(data)`, returning removable handles.
The pre hooks may modify the state dictionary before validation/return.

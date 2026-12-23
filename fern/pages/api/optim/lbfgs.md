---
title: "sm.optim.LBFGS"
---

```lua
sm.optim.LBFGS(parameters, options)
optimizer:step(closure)
```

Creates a limited-memory BFGS optimizer. Unlike fixed-gradient optimizers,
LBFGS calls a closure to evaluate the loss and gradients at the current and
trial points. The closure must clear gradients if it manages them itself,
compute a scalar loss, run `loss:backward()`, and return the loss tensor or
scalar number. LBFGS also clears parameter gradients before each closure
evaluation, so the usual pattern is:

```lua
local optimizer = sm.optim.LBFGS(model:parameters(), {
    lr = 0.5, max_iter = 20, line_search_fn = "strong_wolfe",
})
local returned = optimizer:step(function()
    local loss = objective(model)
    loss:backward()
    return loss
end)
```

`step` returns the closure's initial loss result. It is eager-only and raises
when used inside `sm.jit` or rematerialized regions. `parameters` must be a
single dense array of unique FP32/FP64 leaf tensors on one device and dtype;
parameter groups are not supported.

## Options

| Option | Default | Behavior |
| --- | --- | --- |
| `lr` | `1` | Learning rate. |
| `max_iter` | `20` | Maximum inner LBFGS iterations per `step` call. |
| `max_eval` | `max_iter * 5 // 4` | Maximum total closure evaluations per `step` call. |
| `tolerance_grad` | `1e-7` | Stop when the absolute maximum gradient component is at most this threshold. |
| `tolerance_change` | `1e-9` | Stop when the directional derivative, step size, or loss change is below this threshold. |
| `history_size` | `100` | Maximum number of stored `(y, s)` correction pairs. |
| `line_search_fn` | Off | Pass `"strong_wolfe"` to perform strong Wolfe line search with cubic interpolation. |
| `maximize` | `false` | Minimize the negated loss and gradient. |

## State and checkpoints

The optimizer retains global history (`d`, `t`, `old_dirs`, `old_stps`, `ro`,
`H_diag`, `prev_flat_grad`, `prev_loss`, `func_evals`, and `n_iter`) rather than
per-parameter moments. `state_dict()` stores this global state at entry 1 and
`false` for the remaining parameters when a flat parameter list is used.
State dictionaries, `load_state_dict`, and `sm.checkpoint.save/load` work with
model checkpoints and preserve the trajectory across resumed `step` calls.

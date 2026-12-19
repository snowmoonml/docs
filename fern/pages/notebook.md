---
title: Start a notebook
description: Run LuaJIT cells in Snowmoon Notebook or use its standalone Jupyter kernel.
---

## Install

Install the [Snowmoon CLI](/engine) first. Clone the
[Notebook repository](https://github.com/snowmoonml/notebook) and run this
from its checkout:

```sh
./scripts/install-from-source.sh
```

## Launch

```sh
snowmoon notebook
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). In a Lua cell, type
`x = 2 + 3` and press **Shift+Enter**. Run `x * 10` in the next Lua cell
to see `50`. The two cells share a LuaJIT session.

Use **Run all** to run in the current session or **Restart and run all**
to run with fresh state.

## Use the engine in a cell

Set the engine checkout's absolute path on `LUA_PATH` before starting Notebook.

```sh
export LUA_PATH="/path/to/snowmoon-engine/?.lua;${LUA_PATH:-;}"
snowmoon notebook
```

In a Lua cell, run the following.

```lua
local sm = require("snowmoon")
return sm.tensor({1, 2, 3}):sum():get()
```

The cell displays `6`. Continue with [files, workspaces, and sliders](/notebook-workspace)
or [display tensors, plots, and audio](/notebook-output).

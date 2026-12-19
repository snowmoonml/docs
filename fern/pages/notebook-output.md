---
title: Display results in Notebook
description: Inspect tensors, plot measurements, and embed audio in a Lua cell.
---

## Inspect a tensor

With [Snowmoon ML on the module path](/notebook#use-the-engine-in-a-cell),
return the tensor from a Lua cell.

```lua
local sm = require("snowmoon")
local matrix = sm.tensor({1, 2, 3, 4, 5, 6}, {2, 3})
return matrix:transpose(1, 2)
```

The preview shows shape, dtype, device, and a bounded sample of values.
Use `print` for progress messages, such as the current step or validation
loss. Return a value to display it as the cell result.

## Plot a series

In a Lua cell, give `snowmoon.plot` an array of finite numbers and an optional
title. The horizontal axis shows each value's one-based position in the array.

```lua
snowmoon.plot({0.81, 0.57, 0.39, 0.28}, "Example loss")
```

To plot measured loss, run the [layer tutorial](/models) or open
[Fit a line with Snowmoon](https://github.com/snowmoonml/notebook/blob/main/examples/fit-a-line.ipynb)
from the Notebook checkout and choose **Run all**.

## Embed audio or structured data

`snowmoon.audio("clips/example.wav", "Example clip")` embeds a WAV up to
1 MiB with playback controls. The file path resolves from the workspace.
Use `snowmoon.display("application/json", payload)` to display a JSON
string as structured output.

Saved tensor previews, plots, and supported audio outputs travel with
the `.ipynb` file and HTML export. Run the relevant cells to refresh the
outputs after changing a slider, dataset, or model. See
[files and workspaces](/notebook-workspace).

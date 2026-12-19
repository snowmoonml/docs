---
title: Work with notebook files
description: Open a project folder, save a notebook, and export results.
---

## Open a project folder

```sh
snowmoon notebook --workspace "/path/to/project"
```

Open **Project files** from the sidebar to browse or import files. Use **Back** to go up one folder. Relative paths used by Lua resolve from the workspace chosen at launch. For example, `io.open("data/input.csv")` reads from the workspace's `data` folder. Lua code runs with your normal OS permissions, so open notebooks you trust.

## Save and share your work

Use **Open** to load a Lua `.ipynb` file. Use **Save** or **Save As** to write changes. Chromium browsers can save directly and autosave when write access is available. Other browsers use uploads and downloads.

Opening a notebook restores its cells and saved outputs. Use **Restart and run all** to check that the notebook runs from a fresh session. Export `.ipynb` for an editable copy or HTML for a static report. Run the Lua cells again to recreate interactive widgets.

## Add a slider

Put the following code in one Lua cell.

```lua
gain = snowmoon.slider("Gain", 0, 10, 1, 3)
```

In a second cell, run `gain:get() * 2`. It shows `6` initially. Move the slider and rerun the second cell to use the new value.

See the [Notebook guide](https://github.com/snowmoonml/notebook/blob/main/docs/guide.md#install-the-jupyter-kernel) for installing the standalone LuaJIT kernel in Jupyter.

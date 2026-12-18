---
title: Notebook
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

Open [http://127.0.0.1:8765](http://127.0.0.1:8765) and use **Shift+Enter**
to run a cell. Try `x = 2 + 3` in one cell and `x * 10` in the next.

Run `snowmoon notebook --workspace .` to use the current directory as
your workspace. Notebook saves and opens `.ipynb` files.

See the [Notebook guide](https://github.com/snowmoonml/notebook/blob/main/docs/guide.md)
for widgets, rich output, examples, and standalone Jupyter kernel setup.

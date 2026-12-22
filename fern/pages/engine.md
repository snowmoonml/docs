---
title: Install Snowmoon ML
description: Install Snowmoon ML and run a first training example.
---

## Install from source

Clone the [engine repository](https://github.com/snowmoonml/snowmoonml) on
64-bit macOS or Linux. The installer checks Git, GNU Make, a C compiler,
and LuaRocks. Run these commands from the checkout.

```sh
./install
snowmoon doctor
```

If the shell cannot find `snowmoon`, add `$HOME/.local/bin` to `PATH`.
Run `./install --check` to check prerequisites before building.

## Run a Lua script

```sh
snowmoon run examples/quickstart.lua
```

The example trains a two-point classifier on the CPU with no dataset download.

```text
cpu | loss 0.693147 -> 0.021477 | 2/2 correct
```

Continue with [your first training script](/training), set up [CUDA](/cuda) or
[Apple Metal](/metal), or check [platform and feature support](/support).

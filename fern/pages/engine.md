---
title: Install Snowmoon ML
description: Install Snowmoon ML and run a first training example.
---

## Install a prebuilt release

When prebuilt assets are available on [GitHub Releases](https://github.com/snowmoonml/snowmoonml/releases),
install on macOS ARM64 or Linux x86-64 without a compiler or LuaRocks.

```sh
curl -fsSL https://github.com/snowmoonml/snowmoonml/releases/latest/download/install.sh -o snowmoon-install.sh &&
  sh snowmoon-install.sh
```

## Build from source

Clone the [engine repository](https://github.com/snowmoonml/snowmoonml) on
64-bit macOS or Linux. The build checks Git, GNU Make, a C compiler,
and LuaRocks.

```sh
git clone https://github.com/snowmoonml/snowmoonml.git
cd snowmoonml
make install
```

If the shell cannot find `snowmoon`, add `$HOME/.local/bin` to `PATH`.
Run `snowmoon doctor` to verify the installation. From the checkout,
`make check-install` checks build prerequisites.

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

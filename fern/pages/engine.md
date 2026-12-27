---
title: Install Snowmoon ML
description: Install Snowmoon ML and run a first training example.
---

## Install a prebuilt release

Prebuilt releases are distributed on [GitHub Releases](https://github.com/snowmoonml/snowmoonml/releases).
Install on macOS ARM64 or Linux x86-64 without a compiler or LuaRocks.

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

## Install with LuaRocks

The [Snowmoon LuaRocks package](https://luarocks.org/modules/snowmoon/snowmoon)
builds from source. It requires a C compiler and an existing LuaJIT 2.1 build
with GC64. Set `LUAJIT_PREFIX` to the directory containing `bin/luajit` and
the LuaJIT headers.

```sh
luarocks --lua-dir="$LUAJIT_PREFIX" --lua-version=5.1 --tree="$HOME/.luarocks" \
  --only-server=https://luarocks.org/manifests/snowmoon install snowmoon 0.1.0-1
export PATH="$HOME/.luarocks/bin:$PATH"
export SNOWMOON_LUAJIT="$LUAJIT_PREFIX/bin/luajit"
snowmoon doctor
```

## Run a Lua script

From an engine checkout, run the example below. If you used the prebuilt
installer, you can also run the CPU example command printed at the end of
installation.

```sh
snowmoon run examples/quickstart.lua
```

The example trains a two-point classifier on the CPU with no dataset download.

```text
cpu | loss 0.693147 -> 0.021478 | 2/2 correct
```

Continue with [your first training script](/training), set up [CUDA](/cuda) or
[Apple Metal](/metal), or check [platform and feature support](/support).

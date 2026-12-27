---
title: Command-line reference
description: Look up Snowmoon launcher commands and common diagnostics.
---

| Command | Use |
| --- | --- |
| `snowmoon help` | List launcher commands. |
| `snowmoon help run` | See run options and an example. |
| `snowmoon --version` | Check the installed version. |
| `snowmoon run [launcher flags] SCRIPT [script flags]` | Run a Lua script with Snowmoon's LuaJIT environment. Arguments after the script go to that script. |
| `snowmoon doctor` | Check the runtime and available CUDA libraries. |
| `snowmoon doctor --require-cuda --json` | Require CUDA and emit machine-readable diagnostics, including installed `build` ID/source checksum/platform metadata. |
| `snowmoon notebook --workspace .` | Open the current directory with the separately installed Notebook. |

Extensions resolve to executables named `snowmoon-<command>` on `PATH`. For Notebook options, run `snowmoon notebook --help`.

## Doctor exit codes

| Code | Meaning |
| --- | --- |
| `0` | Required checks passed. CPU-only environments can pass by default. |
| `1` | A core check failed. |
| `2` | Required CUDA is unusable. |
| `64` | Invalid arguments. |

## Fix common setup errors

- **`snowmoon` command missing.** Add `$HOME/.local/bin` to `PATH` if you used the default prefix. For a source build, run `make check-install` and `make install` from the checkout. [Engine installation](/engine)
- **Notebook command missing.** Install Notebook and make sure its launcher is on `PATH`. Follow the [Notebook setup](/notebook).
- **CUDA libraries missing.** Run `snowmoon doctor --cuda-lib-dir DIR --require-cuda` with your toolkit installation. See the [CUDA guide](/cuda).

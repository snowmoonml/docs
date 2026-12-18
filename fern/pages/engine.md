---
title: Engine
description: Install Snowmoon ML and run a first training example.
---

## Install from source

Clone the [engine repository](https://github.com/snowmoonml/snowmoonml) on
64-bit macOS or Linux. From that checkout, run:

```sh
./install
snowmoon doctor
```

The installer checks build prerequisites. Add `$HOME/.local/bin` to your
`PATH` if the shell cannot find `snowmoon`.

## Run a Lua script

```sh
snowmoon run examples/quickstart.lua
```

The example trains a two-point classifier on the CPU. To try autograd in
your own script:

```lua
local sm = require("snowmoon")
local x = sm.tensor({1, 2, 3}, nil, { requires_grad = true })
local loss = (x * x):sum()
loss:backward()
print(x.grad:get(3)) -- 6
```

See the [engine guide](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md)
for the tensor and training APIs, checkpoint resume, and CUDA setup.

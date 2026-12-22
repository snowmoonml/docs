---
title: Run on Apple Metal
description: Check Metal readiness and train with the supported FP32 operations.
---

Install the engine on an Apple Silicon Mac. The macOS LuaRock builds the
native Metal bridge. From a source checkout, run `make metal-native` to
build it for the checkout launcher.

```lua
local sm = require("snowmoon")
local ok, reason = sm.metal.is_available()
assert(ok, reason)
local x = sm.tensor({2, 3}, nil, {device = "metal", requires_grad = true})
local loss = (x * x):sum()
loss:backward()
print(x.grad:get(2))
```

```text
6
```

The verified FP32 path covers views, transfers, basic arithmetic, reductions,
and matrix products. It includes Linear, ReLU, indexed cross-entropy, and
AdamW for a classifier. Keep the model, inputs, and class IDs on the same
device. Transfer to CPU for work outside the supported subset.

Host reads wait for queued work. Call `sm.metal.synchronize()` before
stopping a device timer. Inspect live and peak allocation with
[`sm.metal.stats()`](/api/runtime/accelerators).

From the checkout, run `MTL_DEBUG_LAYER=1 make test-metal` for the short
device suite. The Apple M1 validation also trained LeNet-300-100 for
1,000 updates under a 128 MiB diagnostic budget. Test accuracy was
96.52% on Metal and 96.34% in its matched CPU run.
[Metal validation results](https://github.com/snowmoonml/snowmoonml/blob/main/DESIGN.md#metal-runtime-validation)

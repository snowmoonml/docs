---
title: "sm.nn.ctc_decode"
---

```lua
sm.nn.ctc_decode(logits, lengths, blank, count_blanks)
```

Greedily decodes the winning class at each frame and collapses consecutive repeats before removing blanks.

## Parameters

Logit shape, frame counts, dtype (FP32/FP64), and blank follow [ctc_loss](/api/nn/ctc-loss). Set `count_blanks` to request blank-frame counts.

## Returns

A Lua array of one label sequence per sample. When requested, the second result is a Lua array of blank-frame counts. CUDA logits are copied to the CPU for decoding.

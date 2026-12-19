---
title: "sm.data.log_mel"
---

```lua
sm.data.log_mel(sample_rate, frame_size, hop_size, bands)
extract(samples, sample_count)
```

Creates a CPU log-mel feature extractor.

## Parameters

Use positive integers for rate, frame size, hop size, and number of bands. The extractor takes a dense sample array and an optional logical sample count at least as large as the array.

## Returns

The extractor returns `values, frames`. Values are a flat Lua array in frame-major order with `bands` entries per frame.

---
title: "sm.data.log_mel"
---

```lua
sm.data.log_mel(sample_rate, frame_size, hop_size, bands, options)
extract(samples, sample_count)
```

Creates a CPU log-mel feature extractor.

## Parameters

Use positive integers for rate, frame size, hop size, and number of bands.
Optional `options` accepts finite `fmin` (default `0`), `fmax` (default
Nyquist; requires `0 <= fmin < fmax <= Nyquist`), positive `power` (default `2`,
`1` uses magnitude spectra and `2` power spectra), positive `amin`
(default `1e-10`, floor before natural logarithm), and `channels` (positive
exact integer up to 65535, default `1`). The extractor takes a dense sample
array and an optional logical sample count at least as large as the array.
For multichannel input, samples are interleaved frames and `sample_count`
counts total interleaved samples and must be a multiple of `channels`; the
extractor averages each frame's channels to mono before windowing and
framing, so the returned frame count is based on `sample_count / channels`.

## Returns

The extractor returns `values, frames`. Values are a flat Lua array in frame-major order with `bands` entries per frame.

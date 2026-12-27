---
title: "sm.data.wav.load"
---

```lua
sm.data.wav.load(path)
```

Reads a mono or multichannel 8/16/24/32-bit PCM or 32/64-bit IEEE float WAV file
and decodes it.

## Returns

`samples, sample_rate, channels` using the [WAV decoder](/api/audio/wav-decode).

## Errors

Raises if the file cannot be read or is unsupported.

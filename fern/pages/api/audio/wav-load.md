---
title: "sm.data.wav.load"
---

```lua
sm.data.wav.load(path)
```

Reads a mono, 16-bit PCM WAV file and decodes it.

## Returns

`samples, sample_rate` using the [WAV decoder](/api/audio/wav-decode).

## Errors

Raises if the file cannot be read or is unsupported.

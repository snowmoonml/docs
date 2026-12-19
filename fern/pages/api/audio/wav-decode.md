---
title: "sm.data.wav.decode"
---

```lua
sm.data.wav.decode(bytes)
```

Decodes a mono, 16-bit PCM RIFF/WAVE byte string.

## Returns

`samples, sample_rate`. Samples are normalized Lua numbers in `[-1, 1)`.

## Errors

Raises for malformed chunks, unsupported format, or missing audio data.

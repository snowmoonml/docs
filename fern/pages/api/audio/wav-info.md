---
title: "sm.data.wav.info"
---

```lua
sm.data.wav.info(bytes)
```

Parses and validates a RIFF/WAVE byte string without decoding sample values.

## Returns

A table `{ sample_rate, bits, format, channels, frames, data_bytes }` where
`format` is `"pcm"` or `"float"`, `channels` is the positive channel count,
`frames` is the number of sample frames (`data_bytes / (bytes_per_sample *
channels)`), and `data_bytes` is the raw data chunk size. Supports mono or
multichannel 8/16/24/32-bit PCM and 32-bit IEEE float WAV data with the same
chunk and format validation as [`wav.decode`](/api/audio/wav-decode).

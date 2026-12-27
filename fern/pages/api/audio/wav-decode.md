---
title: "sm.data.wav.decode"
---

```lua
sm.data.wav.decode(bytes)
```

Decodes a mono or multichannel 8-bit unsigned, 16-bit, 24-bit, or 32-bit signed
PCM, or 32/64-bit IEEE float PCM (WAVE format 3), including WAVE_FORMAT_EXTENSIBLE (0xFFFE) PCM/float subformats, RIFF/WAVE byte string.

## Returns

`samples, sample_rate, channels`. Samples are returned as one flat Lua array in
frame-major interleaved order (`frames * channels` values); mono files return
one sample per frame. PCM samples are normalized Lua numbers in `[-1, 1)` using
the divisor for the file's bit depth (`128` for 8-bit, `32768` for 16-bit,
`8388608` for 24-bit, and `2147483648` for 32-bit PCM); 32-bit and 64-bit
float samples are decoded as Lua numbers from little-endian IEEE float32/64. Chunk order is flexible;
chunks and block alignment are validated before sample decoding.

## Errors

Raises for malformed chunks, unsupported format, misaligned data, or missing
audio data.

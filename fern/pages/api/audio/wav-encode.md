---
title: "sm.data.wav.encode and save"
---

```lua
sm.data.wav.encode(samples, sample_rate, options)
sm.data.wav.save(path, samples, sample_rate, options)
```

## `sm.data.wav.encode(samples, sample_rate, options)`

Encodes a dense Lua array of finite normalized samples into a PCM RIFF/WAVE
byte string with one or more channels. `options.bits` selects 8-bit unsigned,
16-bit signed (default), 24-bit signed, or 32-bit PCM, or 32/64-bit float;
`options.format` selects `"pcm"` or `"float"` (default `"float"` when `bits`
is 32 or 64, otherwise `"pcm"`; `"float"` accepts 32 or 64 bits and `"pcm"`
accepts 8, 16, 24, or 32 bits). Set `options.fact = true` to add a `fact` chunk
with the frame count for IEEE float. `options.extensible = true` emits a
40-byte WAVE_FORMAT_EXTENSIBLE format chunk with the matching PCM/float
subformat GUID. `options.valid_bits` selects PCM precision from 1 through
the container width. The encoder left-aligns these bits in each sample.
Float requires the full container width. `options.channel_mask` accepts a
32-bit non-negative integer. `options.channels` selects a positive integer
channel count from 1 through 65535 (default `1`). Samples are flat and
frame-major interleaved, so the sample count must be a multiple of `channels`.
PCM modes scale by 128, 32768, 8388608, or 2147483648, round to nearest, and
clip to the signed range, while float modes encode finite samples losslessly
as little-endian IEEE float32 or float64. Byte rate, block alignment, and RIFF
size are validated. Odd-sized data chunks carry the required RIFF alignment pad
byte. `sample_rate` must be a positive exact integer. Raises on non-dense
arrays, non-finite samples, invalid rates/bits/channels, unknown options, or
data exceeding the RIFF limits.

## `sm.data.wav.save(path, samples, sample_rate, options)`

Encodes and atomically writes a WAV file. `options.overwrite` is an optional
boolean (default `false`; existing files raise) and
`options.bits`/`options.format`/`options.channels` select 8/16/24/32-bit PCM or
32/64-bit IEEE float and channel count (default mono 16-bit PCM);
`options.extensible = true` writes extensible headers. Encoding and
validation happen before publication so failures leave existing files
untouched. Returns the resolved destination path. Eager-only; not traceable
inside `sm.jit`/`sm.remat`.

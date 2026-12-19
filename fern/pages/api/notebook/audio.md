---
title: "snowmoon.audio"
---

```lua
snowmoon.audio(path, title)
```

Embeds a WAV file from disk in the cell output.

## Parameters

`path` points to a RIFF/WAVE file no larger than 1 MiB. Optional `title` is at most 200 bytes.

## Returns

No values. Emits WAV audio with a text label.

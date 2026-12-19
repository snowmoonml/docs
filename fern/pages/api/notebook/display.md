---
title: "snowmoon.display"
---

```lua
snowmoon.display(mime, payload)
```

Emits rich output from a Lua Notebook cell.

## Parameters

`mime` is `application/json`, `image/png`, or `image/jpeg`. The string payload is JSON text or a base64-encoded image.

## Returns

No values. Emits a Jupyter display message.

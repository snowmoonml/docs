---
title: "sm.checkpoint.read_tensor"
---

```lua
sm.checkpoint.read_tensor(path, name, options)
```

Reads one named tensor from a single or sharded Safetensors file. `name` must
be nonempty. Set `mmap = true` for a read-only zero-copy view when the payload
is aligned and uses the native CPU dtype. With `device = "cuda"`, an aligned
native payload with a matching dtype copies directly from the mapping into
writable device storage. Options also accept
`float16 = "float32"` and the `shape`, `source_dtype`, `dtype`, and `device`
options described under `with_tensors`.

For a sharded checkpoint, this validates the index and opens only the shard
that contains the named tensor. Use `read_tensors` to validate and load the
complete checkpoint.

---
title: "sm.nn.CosineSimilarity"
---

```lua
sm.nn.CosineSimilarity(options)
sm.nn.cosine_similarity(input1, input2, options)
```

Computes cosine similarity along a selected axis with matching input shapes.
Options accept `axis` (one-based axis, default the final axis) and positive
`epsilon` (default `1e-8`). The denominator is clamped to `epsilon` to avoid
division by zero. Supports float32, float64, and bfloat16 with autograd.

## Related

[`sm.nn.cosine_embedding_loss` and `sm.nn.CosineEmbeddingLoss`](/api/nn/losses)
wrap similarity in binary embedding objectives.

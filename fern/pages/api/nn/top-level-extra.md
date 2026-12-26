---
title: "Top-level neural helpers and Tensor methods"
---

```lua
sm.dropout(input, options)
Tensor:dropout(options)
sm.dropout1d(input, probability, options)
Tensor:dropout1d(probability, options)
sm.dropout2d(input, probability, options)
Tensor:dropout2d(probability, options)
sm.dropout3d(input, probability, options)
Tensor:dropout3d(probability, options)
sm.nn.dropout1d(input, probability, options)
sm.nn.dropout2d(input, probability, options)
sm.nn.dropout3d(input, probability, options)
sm.channel_shuffle(input, groups)
Tensor:channel_shuffle(groups)
sm.pixel_shuffle(input, upscale_factor)
Tensor:pixel_shuffle(upscale_factor)
sm.pixel_unshuffle(input, downscale_factor)
Tensor:pixel_unshuffle(downscale_factor)
sm.cosine_similarity(input1, input2, options)
Tensor:cosine_similarity(input2, options)
sm.cosine_embedding_loss(input1, input2, target, options)
Tensor:cosine_embedding_loss(input2, target, options)
sm.triplet_margin_loss(anchor, positive, negative, options)
Tensor:triplet_margin_loss(positive, negative, options)
sm.triplet_margin_with_distance_loss(anchor, positive, negative, options)
Tensor:triplet_margin_with_distance_loss(positive, negative, options)
sm.multi_margin_loss(input, target, options)
Tensor:multi_margin_loss(target, options)
sm.scaled_dot_product_attention(query, key, value, options)
Tensor:scaled_dot_product_attention(key, value, options)
sm.embedding_bag(weight, ids, offsets, options)
Tensor:embedding_bag(ids, offsets, options)
sm.nn.one_hot(indices, num_classes, options)
sm.nn.cdist(x1, x2, options)
```

These top-level helpers forward to the corresponding `sm.nn.*` functional and
module implementations, preserving option validation, gradients, BF16
fallbacks, and device behavior.

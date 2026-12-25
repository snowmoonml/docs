---
title: "sm.nn.ChannelShuffle"
---

```lua
sm.nn.ChannelShuffle(groups)
sm.nn.channel_shuffle(input, groups)
```

Splits the final channels axis into `groups` equal groups and interleaves them
without changing tensor shape. `groups` must be a positive integer dividing the
channel extent. Supports float32, float64, and bfloat16 with autograd.

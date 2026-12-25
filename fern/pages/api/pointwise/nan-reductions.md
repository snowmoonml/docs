---
title: "sm.nansum"
---

```lua
sm.nansum(input, axis, keepdim)
sm.nanmean(input, axis, keepdim)
sm.nanmax(input, axis, keepdim)
sm.nanmin(input, axis, keepdim)
sm.nanvar(input, axis, keepdim, correction)
sm.nanstd(input, axis, keepdim, correction)
Tensor:nansum(axis, keepdim)
Tensor:nanmean(axis, keepdim)
Tensor:nanmax(axis, keepdim)
Tensor:nanmin(axis, keepdim)
Tensor:nanvar(axis, keepdim, correction)
Tensor:nanstd(axis, keepdim, correction)
```

NaN-ignoring sum/mean reductions along an axis or over all elements.
`nansum` treats NaN entries as zero; `nanmean` divides by the count of
non-NaN entries and returns NaN for all-NaN slices. Supports FP32/FP64/BF16.


`nanmax`/`nanmin` ignore NaNs and return NaN for all-NaN slices.
`nanvar`/`nanstd` compute NaN-ignoring variance/std with optional correction.

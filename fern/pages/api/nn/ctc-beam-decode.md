---
title: "sm.nn.ctc_beam_decode"
---

```lua
sm.nn.ctc_beam_decode(logits, lengths, blank, options)
sm.ctc_beam_decode(logits, lengths, blank, options)
sm.nn.functional.ctc_beam_decode(logits, lengths, blank, options)
```

Runs CPU prefix beam search over CTC frame logits and returns the highest-scoring collapsed label sequence per batch item, merging paths through blank/nonblank probability states instead of greedily selecting one class per frame.

`options.beam_size` defaults to `5` and must be a positive exact integer. Logits are converted to per-frame log probabilities with stable log-sum-exp normalization; blank, lengths, dtype, and shape validation follow [ctc_loss](/api/nn/ctc-loss) and [ctc_decode](/api/nn/ctc-decode). Ties break by lexicographic label key; CUDA logits are copied to CPU. Unknown options, non-finite logits, and invalid beam sizes raise explicit errors.

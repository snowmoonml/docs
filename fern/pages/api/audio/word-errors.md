---
title: "sm.data.word_errors"
---

```lua
sm.data.word_errors(reference, hypothesis)
```

Computes word-level Levenshtein distance using whitespace-delimited tokens.

## Returns

`edits, reference_words`. Aggregate edit counts and reference lengths across examples before computing corpus WER.

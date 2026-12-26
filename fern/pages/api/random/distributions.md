---
title: "Integer, Bernoulli, categorical, and token sampling"
---

```lua
sm.randint(low, high, shape, source, options)
sm.randperm(n, source, options)
sm.bernoulli(probabilities, source)
sm.categorical(weights, source, options)
sm.multinomial(weights, source, options)
sm.random.multinomial(weights, source, options)
sm.sample_token(logits, options)
```

The random source is an explicit generator or immutable key.

| Function | Inputs and result |
| --- | --- |
| `randint` | Uniform draws from `[low, high)`. Options are `device` and `dtype`, which defaults to `int64`. Use LuaJIT `LL` literals for bounds outside the exact Lua-number range. |
| `randperm` | Uniform random permutation of one-based IDs `1..n` using explicit generator/key; options are `device` and integer `dtype` (`int64` default). |
| `bernoulli` | One boolean draw per input probability in `[0, 1]`. Preserves input shape and device. |
| `categorical` | One one-based class ID per distribution. Weights must be finite and nonnegative, with positive total weight. The last axis contains classes unless `axis` is supplied. `samples` adds a trailing axis of draws with replacement. |
| `sample_token` | Greedy selection by default. Provide `source` to sample and use `temperature`, `top_k`, and `top_p` to control candidates. The last axis is the vocabulary unless `axis` is supplied. Output IDs are one-based and omit the vocabulary axis. |

Categorical and token IDs default to `int64` and accept `dtype = "int32"`.
`sample_token` applies top-k, top-p, optional typical sampling (`typical_p` in
`(0, 1]`), and minimum relative probability filtering (`min_p` in `[0, 1)`).
Optional `min_tokens_to_keep` (positive exact integer, default `1`) keeps at
least that many top candidates through top-k/top-p/typical-p/min-p filtering. Greedy selection consumes no random draw. Use negative infinity for masked logits and keep one finite logit per
row.


`sm.multinomial` (also `sm.random.multinomial`) is an alias for
`sm.categorical`.

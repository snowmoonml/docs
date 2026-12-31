---
title: Benchmark CUDA inference
description: Compare Snowmoon, PyTorch, and LibTorch and measure latency, memory, and output parity.
---

## Plan and run a comparison

Use an engine checkout that includes `snowmoon bench inference`. The suite
compares Snowmoon, eager PyTorch with SDPA, and optional LibTorch references
on a single CUDA GPU with native BF16 support. Plan and preflight work without
a GPU or a checkpoint download. On a configured CUDA host, use `--offline`
to use cached model files.

```sh
make luajit
./bin/snowmoon bench inference mistral-24k --plan
./bin/snowmoon bench inference mistral-24k --preflight --offline
./bin/snowmoon bench inference mistral-24k --offline --duration-seconds 180
```

Inspect `plan.json` for the resolved settings. Save the run directory, which
contains the plan, measurement policy, individual trials, and verdicts.
Compare the same model revision, prompt and output lengths, precision, and
cache policy on the same GPU. A growing cache and a preallocated cache can
have very different costs even when they run the same attention code.
Use fixed decode inputs when divergent greedy outputs would change the
workload. Compare logits or token traces separately from timing.

## Read timing and memory together

| Measure | What to look for |
| --- | --- |
| Time to first token and decode time per token | Time to first token includes prompt processing and the first prediction. Decode time per token covers subsequent predictions. Review the full request time and variation across trials too. |
| Requested, live, and reserved memory | Requested bytes count live payloads. Live allocated bytes include block rounding. Reserved bytes also include blocks retained by the pool. Report prefill and decode peaks separately. |
| Device memory samples | Use `--gpu-sample-ms 50` to sample total device memory every 50 ms. Record the baseline and sampling window. Shorter spikes can fall between samples. Use allocation traces to attribute brief peaks and compare headline timings in an unpolled run. |
| Collection and retry counts | Compare counter deltas within each phase. A proactive collection can happen before the allocator asks the driver for more memory. Pressure collection and retries indicate allocation-failure recovery. Pair these counts with timing to see whether the memory savings cost time. |
| Memory across requests | Compare the first full-depth request with later requests. Rising reserve with stable live memory points to cached blocks. Growth in live memory calls for checking retained tensors, caches, or scratch buffers. |

See [allocator counters](/api/runtime/memory-stats) and
[KV cache allocation](/api/nn/kv-cache) for the runtime behavior behind
these measurements.

## Read a recorded result

On one RTX 4090, a BF16 Mistral 7B test used a 24,576-token prompt,
2,048 output positions, and two warmed requests per configuration. The
scratch-reuse change reduced median decode latency from 22.62 to
21.55 ms/token and reduced proactive decode collections from 245 to
1 across both requests. Sampled device peak fell from 21.77 to 20.78 GiB
with 250 ms sampling across loading and both requests. Preallocated
LibTorch measured 21.57 ms/token on the same workload.

A separate 24K comparison produced all 256 of the same greedy tokens
as PyTorch. At 2K the continuations diverged at token two. Report parity
with each timing claim. See the [run settings and results](https://github.com/stateofmoe/snowmoonml/blob/3b41de15f69876f41fdb42e6abf580514f87a226/benchmarks/inference/records/README.md).

---
title: Benchmark and profile training
description: Measure completed updates, inspect CUDA work, and distinguish live memory from cache.
---

## Establish a training baseline

Run from the engine checkout. These examples use seeded synthetic inputs and require no dataset download.

```sh
make -s bench BENCH_CASE=gpt-256 BENCH_MODE=check
make -s bench BENCH_CASE=gpt-256 BENCH_MODE=time BENCH_DEVICE=cpu
make -s bench BENCH_CASE=gpt-256 BENCH_MODE=time BENCH_DEVICE=cuda
```

On a CUDA host, `make -s bench BENCH_CASE=gpt-256 BENCH_MODE=check BENCH_DEVICE=cuda` compares one update with the CPU path, including loss, gradients, updated parameters, and optimizer moments. The time runs warm up the workload and report median and range in milliseconds per completed update, throughput, and CUDA allocator peaks. Input setup is outside the timed region. For a comparison, hold the case, dtype, batch, and context fixed and use repeated trials. [Benchmarks](/examples#benchmarks)

## Inspect a CUDA timeline

With Nsight Systems on the GPU host, capture the same small benchmark from the engine checkout. The preceding `make bench` command builds the pinned LuaJIT used below.

```sh
runner="build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
nsys profile --trace=cuda,nvtx --sample=none -o snowmoon-gpt \
  "$runner" benchmarks/train_steps.lua gpt-256 cuda time
nsys stats --report cuda_api_sum --report cuda_gpu_kern_sum snowmoon-gpt.nsys-rep
```

The trace includes process startup and warmup. Use the benchmark's printed update times for steady-state throughput. Use the trace to inspect host calls, GPU kernels, synchronization, and gaps between launches. A timer that stops after submission can undercount queued GPU work. The benchmark synchronizes before recording completion.

`sm.jit` specializes on tensor signatures and can fuse eligible untracked pointwise work. A new signature incurs capture work. Tracked replays use registry operations for differentiation. See the [JIT contract](/api/runtime/jit) before timing the first call or interpreting kernel counts. [Nsight Systems reports](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)

## Diagnose where memory goes

```lua
local stats = sm.memory.stats()
print(stats.allocated_bytes, stats.reserved_bytes, stats.peak_allocated_bytes)
```

- If live `allocated_bytes` grows across completed updates, inspect references to tensors, saved activations, and retained graphs. Dropping references and collecting Lua garbage can return unreachable blocks to the pool.
- If `reserved_bytes` grows while live bytes settle, inspect the cached blocks with `sm.memory.snapshot()`. Between runs, `sm.memory.empty_cache()` releases unused blocks. Measure training with a warm cache.
- For an OOM during backward, compare a smaller microbatch at the same effective batch size. Check peak live bytes and validation loss when evaluating activation recomputation or BF16 storage.

[Allocator counters](/api/runtime/memory-stats) · [Recompute activations](/recomputation) · [Microbatch accumulation](/batching)

## Infrastructure probes and known limits

For repeatable storage, stream, allocator, health, and CUDA graph/launch
measurements run:

```sh
luajit benchmarks/stage4/infrastructure.lua cpu
luajit benchmarks/stage4/infrastructure.lua cuda
```

`benchmarks/stage4/packing_budget.lua` compares one packed sequence with
document-isolation masks and reset positions against unpacked per-document
sequences at exactly matched optimizer steps and active-target counts. It
asserts initial losses and parameter gradients match before running paired
updates, then checks final loss parity. Use it to verify that a packing decision
is made at the same active-token budget rather than comparing unequal runs.

The workload records health/provenance JSON, preflight publication-probe
evidence, checkpoint publication/resume atomicity checks, temporary-file
Safetensors and JSONL throughput, stream/allocator latency, and (on CUDA)
stream and graph-vs-eager launch overhead. Measured values depend on host
storage, CPU/GPU, driver, and thread settings and are evidence rather than
portable thresholds. CUDA evidence has been recorded on NVIDIA T4 (compute
7.5), A10/A10G (8.6), A100 (8.0), L4 (8.9), H100 (9.0), and B200 (10.0), all
through the Modal runner on driver `620.70.10`; other driver branches, Metal,
and ROCm are not covered by this matrix. The representative CUDA suite
(FP16, linalg, decompositions, KV cache, ONNX export, forward/higher-order
autograd, vmap, long-context, attention) passes on T4, L4, A10/A10G, A100,
H100, and B200; the tiled-attention BF16 opt-in path was additionally verified
on Ampere+ devices (T4 verified the expected unsupported error). A
tiled-attention NVRTC preamble ordering bug was found and fixed during this
hardware expansion. Context parallelism and ring attention are now implemented
in `sm.distributed` (`mode = "ring"` and `mode = "all_gather"`) and verified on
two- and four-rank NVIDIA A10G processes plus two-rank A100; the ring benchmark
`benchmarks/stage4/context_parallel.lua` runs a tiny two-layer Llama training
step at global contexts 512 through 8192 on four A10G GPUs (local time up to
2048, median ~267 ms at 8192 tokens). The Lua-orchestrated ring supports
document masking. It gathers document IDs in global time order, then applies
the mask per exchanged attention block. The reported 8192-token run measures
the tiny-model workload. Performance with packed documents and
production-scale contexts requires separate measurements. See
[Training diagnostics](/api/diagnostics) for the probe contracts.

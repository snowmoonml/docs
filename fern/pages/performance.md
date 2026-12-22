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

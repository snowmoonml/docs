---
title: Benchmark and profile training
description: Measure completed updates, inspect CUDA work, and distinguish live memory from cache.
---

## Establish a training baseline

For model loading, prefill, decode, and memory across generated requests,
see [Benchmark CUDA inference](/inference-benchmarks).

Run from the engine checkout. These examples use seeded synthetic inputs and require no dataset download.

```sh
make -s bench BENCH_CASE=gpt-256 BENCH_MODE=check
make -s bench BENCH_CASE=gpt-256 BENCH_MODE=time BENCH_DEVICE=cpu
make -s bench BENCH_CASE=gpt-256 BENCH_MODE=time BENCH_DEVICE=cuda
```

On a CUDA host, `make -s bench BENCH_CASE=gpt-256 BENCH_MODE=check BENCH_DEVICE=cuda` compares one update with the CPU path, including loss, gradients, updated parameters, and optimizer moments. The time runs warm up the workload and report median and range in milliseconds per completed update, throughput, and CUDA allocator peaks. Input setup is outside the timed region. For a comparison, hold the case, dtype, batch, and context fixed and use repeated trials. [Benchmarks](/examples#benchmarks)

On macOS, compatible FP32 and FP64 CPU matrix products use Apple Accelerate
automatically. Set `SNOWMOON_OPENBLAS` to the path of a shared OpenBLAS library
with a 32-bit BLAS integer interface to select OpenBLAS on macOS or Linux. Record
the BLAS library in CPU comparisons. Different implementations can round
floating-point results differently.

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
- On a CUDA cache miss, the allocator can trigger collection before requesting more memory from the driver. Compare `proactive_collections` and `device_allocations` alongside peak reserved memory, mean step time, and p99 step time. Collection can reduce peak memory and still add pauses.
- If `reserved_bytes` grows while live bytes settle, inspect the cached blocks with `sm.memory.snapshot()`. Between runs, `sm.memory.empty_cache()` releases unused blocks. Measure training with a warm cache.
- For an OOM during backward, compare a smaller microbatch at the same effective batch size. Check peak live bytes and validation loss when evaluating activation recomputation or BF16 storage.

On CPU, Snowmoon tracks native tensor bytes and can trigger LuaJIT collection
as allocations grow. Use `sm.memory.stats("cpu")` to track tensor storage
alongside process memory. Measure `allocated_bytes` after an update function returns,
then again after a collection boundary such as `sm.memory.scope(update)`.
The scope runs the update and collects unreachable Lua objects after it
returns. If bytes settle after collection, compare this update-boundary
policy before changing the model or effective batch. Record the added
collection time when comparing otherwise identical runs.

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

`benchmarks/stage4/packing_scale.lua` also measures variable-length
Shakespeare batches against dynamic right padding and, with `--cropped`, a
cropped arm that removes unused trailing columns. Arms use the same documents, ordered
examples, and active targets at every update with counterbalanced timing
order; `packing_scale_report.lua` validates parity, complete held-out
evaluation, matched designs, distinct seeds, and realized widths/slots, and
emits summary rows with dense-attention cells, padding slots, update
medians, and throughput. A packed batch can reduce padding and still do more
dense attention work as its rows get longer. Inspect held-out loss and cells
together before choosing a layout.

Set `SNOWMOON_CONTEXT_PINNED=1` for the pinned TinyStories weights and
tokenizer. Set `SNOWMOON_CONTEXT_EVAL_LENGTHS=24,64,128,320` to include
the intermediate evaluation lengths, and `SNOWMOON_RETRIEVAL_SUITE=extended`
for the larger held-out suite. Keep these settings consistent across arms
and resumed segments.

Use `context_extension_report.lua --short SHORT_LOG --long FIRST_LOG RESUMED_LOG`
to report a restarted arm. It checks the saved and resumed checkpoint
digests, optimizer updates, and ordered supervised examples. It sums elapsed
training time and takes the highest allocation peak across segments.
`context_extension_summary.lua` checks the declared contexts and experiment
identity across seeds before aggregating paired recall and loss.

For the Shakespeare character recipe, set `--validation-every` independently
of `--checkpoint-every`. The quality report checks that the best and final
checkpoints match the recorded losses and training recipe. It counts
training tokens from the resume point and reports validation time and
peak allocator usage alongside training time.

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
in `sm.distributed` (`mode = "ring"` and `mode = "all_gather"`, with
`partition = "contiguous"` or `"zigzag"`) and verified on two- and four-rank
NVIDIA A10G/L4 processes plus two-rank A100; the ring benchmark
`benchmarks/stage4/context_parallel.lua` runs a tiny two-layer Llama training
step at global contexts 512 through 8192 on four A10G GPUs (local time up to
2048, median ~267 ms at 8192 tokens). Select the attention algorithm with
`SNOWMOON_CP_MODE=ring` (default) or `SNOWMOON_CP_MODE=all_gather`, and select
contiguous or head/tail load-balanced shards with `SNOWMOON_CP_PARTITION=zigzag`;
the printed result records `mode=` and `partition=`. The Lua-orchestrated ring supports
document masking. It gathers document IDs in global time order, then applies
the mask per exchanged attention block. The reported 8192-token run measures
the tiny-model workload. Performance with packed documents and
production-scale contexts requires separate measurements. See
[Training diagnostics](/api/diagnostics) for the probe contracts.

The two-rank release sweep compares both algorithms and both partitions at
1,024 and 2,048 tokens. The release matrix rebuilds its timing and memory
summary from both ranks' update logs.

The `nccl-2` release profile measures both attention algorithms and
partitions at 1,024 and 2,048 tokens on two GPUs. It saves all 15 step and
collective wait samples per rank after three warmup updates. For the
median-of-slowest-update metric, take the slowest rank on each update and
then take the median across updates. Collective wait measures time spent
at the call site, including stream dependencies.

The release verifier stages and checksums the TinyStories model and
tokenizer inputs before measuring the pretrained workloads. The recorded
checksums identify the inputs used for a comparison. The installed GPT-2
restart qualifies the training and export path on the pinned corpus and
retains the update traces, checkpoints, and exported models.

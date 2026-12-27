---
title: Platform and feature support
description: Requirements, tested hardware, and feature limits for the development checkout.
---

These docs describe the current development checkout. Use the checks below to validate the engine you have built. The hardware results record specific development runs.

## Build and run

| Use | Requirements |
| --- | --- |
| CPU training | A 64-bit macOS or Linux host. The source installer checks for Git, GNU Make, a C compiler, and LuaRocks. It builds the pinned LuaJIT with GC64. |
| CUDA training | A Linux host, a visible NVIDIA GPU with compute capability 7.5 or newer, and a compatible NVIDIA driver. The runtime loads `libcuda.so.1` and a complete CUDA 12.x or 13.x set of `libcudart`, `libnvrtc`, and `libcublas` from the same major family. |
| Apple Metal training | Apple Silicon macOS with the native Metal bridge and an FP32 workload using the [supported operations](/metal). |
| Multi-GPU CUDA | Two or more visible GPUs, one process per GPU, and NCCL 2.19 or newer. |
| BF16 compute and automatic activation storage | An Ampere-or-newer CUDA device. These are separate opt-in policies with operator and layout requirements. |
| Notebook | Install Snowmoon Notebook separately. The launcher discovers it on `PATH`. Set the engine module path for the notebook session when using Snowmoon tensors in cells. |

```sh
snowmoon doctor
snowmoon doctor --require-cuda --json
```

`doctor --json` also reports the installed build identity (`id`, source revision/checksum, LuaJIT revision, package version, platform, and optional docs revision) so package artifacts with the same API version remain distinguishable. The CUDA check initializes the runtime, compiles a probe with NVRTC, and asks the driver to load it. If the driver cannot load the generated code, use a driver compatible with the installed toolkit. To select a toolkit directory, pass `--cuda-lib-dir DIR` to `doctor` or before the script on `snowmoon run`. [Installation](/engine) · [CUDA setup](/cuda) · [Notebook setup](/notebook#use-the-engine-in-a-cell) · [NVIDIA driver compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html#application-considerations-for-minor-version-compatibility)

## Hardware evidence

| Environment | Recorded checks |
| --- | --- |
| macOS on Apple Silicon, CPU | Source build, CPU suite, clean LuaRocks install, and fresh-process training resume. |
| Apple M1, Metal | FP32 device parity and a matched one-epoch MNIST run. |
| Linux, CPU | Source build, CPU suite, and standalone training checks on Linux hosts. |
| NVIDIA T4, compute 7.5 | CUDA FP32 suite, fresh-process checkpoint testing, and representative linalg/attention/KV-cache/ONNX/autograd/vmap/long-context regression suite on driver 620.70.10. |
| NVIDIA A10/A10G, compute 8.6 | CUDA operator and training checks, FP32 and BF16 paths, exact resume fixtures, and representative regression suite. Four A10Gs ran context-parallel ring/all-gather attention (contiguous and zigzag partitions) and Llama training parity. |
| Two NVIDIA A10Gs | NCCL data parallelism, sharded AdamW, and rank-local checkpoint restore. |
| NVIDIA A100, H100, L4, and B200 | A100/H100 (8.0/9.0), L4 (8.9), and B200 (10.0) ran the representative linalg/decomposition/attention (incl. tiled BF16 opt-in)/KV-cache/ONNX/autograd/vmap/long-context suite on driver 620.70.10; L4 also ran the Speech Commands model-quality checks and two-rank ring/all-gather zigzag context-parallel parity. T4 (7.5) ran the same suite with the expected unsupported-hardware path for tiled attention. Other driver branches remain unverified. |

Focused dispatch checks on T4 and A10G used CUDA runtime and NVRTC 12.6 with driver API 13.5. Both devices matched the small CPU CTC fixture on the default CPU and opt-in device alignment paths. Both exercised the long-context attention threshold and explicit BF16 tensor products. The A10G exercised tiled training and the BF16 precision scopes. The T4 checked the corresponding unsupported-hardware errors. [CTC loss](/api/nn/ctc-loss) · [Attention](/api/nn/attention) · [Matmul precision](/api/runtime/matmul-precision)

See the individual runs for model, precision, and software details. [Development verification checklist](https://github.com/snowmoonml/snowmoonml/blob/main/docs/v1.md#release-checklist) · [Benchmark environments](https://github.com/snowmoonml/snowmoonml/tree/main/benchmarks#initial-verification)

## API boundaries

| Area | Current contract |
| --- | --- |
| Tensors and autograd | Eager reverse mode, higher-order reverse mode on supported operators, and forward-mode JVP. Storage dtypes are `float16`, `bfloat16`, `float32`, `float64`, `int32`, `int64`, and `bool`. Operator and backend support varies by dtype. |
| GPU execution | One CUDA device per process. NCCL workers can replicate or shard a model across GPUs. The allocator tracks Snowmoon-managed memory, and device-wide figures include driver and library allocations. |
| Training state | A checkpoint restores named components into objects built by the caller. Recreate the model, optimizer, dataset, and settings used for the run. |
| Data loading | The indexed loader reads a finite dataset in a single process, with sequential or seeded shuffled order and a checkpointable cursor. |
| Experimental execution paths | `sm.jit` specializes on tensor input signatures and fuses eligible untracked pointwise regions. Automatic recomputation and tiled attention have narrower eligibility than the eager path. |
| AMD ROCm | Experimental. HIPRTC offline compilation passed for `gfx942` and `gfx1100`. GPU execution and training validation are deferred. |

The repository's `benchmarks/phase0b/backend_matrix.json` records the explicit
per-backend statuses (`verified_on_named_configuration`,
`implemented_not_verified`, `test_unavailable_infrastructure`,
`unsupported_by_design`) for core tensors, ONNX, DLPack, NCCL context
parallelism (contiguous and zigzag partitions in ring/all-gather modes), CUDA
activation-storage autocast, master-weight CPU offload, RMSNorm remat,
WebDataset gzip, multi-node distributed execution, Metal/ROCm, and deferred
complex tensors; `benchmarks/phase0b/check_backend_matrix.lua` validates the
matrix schema and explicit-error contracts. Use the [Lua API
reference](/api) for individual signatures and [Numerical
behavior](/numerics) for dtype and reproducibility rules.

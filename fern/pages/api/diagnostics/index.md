---
title: "sm.diagnostics"
---

```lua
sm.diagnostics.config_hash(config)
sm.diagnostics.rank_seed(seed, rank, world_size, stream)
sm.diagnostics.hardware(device, options)
sm.diagnostics.health(device)
sm.diagnostics.memory(device)
sm.diagnostics.provenance(options)
sm.diagnostics.preflight(options)
sm.diagnostics.training_flops(options)
sm.diagnostics.training_efficiency(options)
```

`sm.diagnostics` provides host-side training observability utilities: canonical
config hashing, rank-aware seed derivation, hardware/backend reporting, memory
snapshots, pinned provenance, preflight checks, 6ND FLOP estimates, and MFU
calculations with explicit denominators. It does not infer hardware peak
throughput or turn hardware-specific reference numbers into thresholds.

## Config hashes and rank-aware seeds

`sm.diagnostics.config_hash(config)` serializes a JSON-compatible config with
Snowmoon's canonical JSON encoder (key order normalized) and returns
`snowmoon-config-v1:<length-a-b>` using the deterministic non-cryptographic
dataset fingerprint function. It is an identity/fingerprint helper, not a
cryptographic signature; non-JSON values such as functions are rejected.

`sm.diagnostics.rank_seed(seed, rank, world_size, stream)` derives a
deterministic integer seed in `[0, 2147483646]` for a 32-bit PRNG from:

- `seed`: integer in `[0, 2147483646]`;
- `rank`: zero-based rank in `[0, world_size)`;
- `world_size`: integer in `[1, 2147483647]`;
- `stream`: nonempty string (hashed with FNV-style polynomial mixing) or
  integer in `[0, 2147483646]`.

The exact arithmetic uses 64-bit unsigned FFI arithmetic:
`(seed*48271 + rank*104729 + stream_code*65521) mod 2147483647`. It is a
deterministic run-splitting helper, not a security primitive.

## Hardware and memory reporting

`sm.diagnostics.hardware(device, options)` requires `device = "cpu"` or
`"cuda"`. It records `device`, `luajit`, `os`, and `arch`. For CPU it records
`cpu_model` from `options.cpu_model` when provided, otherwise from
`/proc/cpuinfo` on Linux, or `"unrecorded"` when unavailable. For CUDA it reads
runtime capability/driver/runtime/NVRTC/GPU name through Snowmoon's CUDA
runtime. `cpu_model` is rejected for CUDA. `options` accepts only `cpu_model`.

`sm.diagnostics.health(device)` returns schema
`snowmoon.diagnostics.health.v1` without allocating tensors. For CPU it
reports `{ available = true, status = "ok", device = "cpu", luajit, os, arch }`.
For CUDA it loads the runtime, reports GPU name, compute capability, driver,
runtime, NVRTC, and device free/total bytes; if CUDA initialization fails it
returns `{ available = false, status = "unavailable", reason = ... }` instead of
throwing. Preflight uses this check and fails if the selected device is
unavailable.

`sm.diagnostics.memory(device)` returns a JSON-compatible snapshot:

- CPU: `backend = "lua-heap"`, current `lua_heap_kb` /
  `current_lua_heap_bytes`, `peak_available = false`, and
  `peak_scope = "current-lua-heap-sample"`. Callers that want a peak must sample
  during the workload and label the sampling scope explicitly. CPU tensor
  storage accounting also reports `tensor_allocated_bytes`,
  `tensor_peak_allocated_bytes`, `tensor_allocations`,
  `tensor_live_allocations`, `tensor_frees`, `tensor_peak_available = true`,
  and `tensor_peak_scope = "process-cumulative-cpu-storage"`. These counters
  cover CPU tensor storage allocations from `sm.tensor`/`sm.zeros`/etc. across
  the process lifetime and update when storage is finalized.
- CUDA: `backend = "snowmoon-cuda-allocator"`, current/peak allocator byte
  counters (`allocated_bytes`, `reserved_bytes`, `cached_bytes`,
  `requested_bytes`, `peak_allocated_bytes`, `peak_reserved_bytes`,
  `peak_requested_bytes`), allocation/free/pressure counters, and device
  free/total bytes from `sm.memory.snapshot()`. `peak_scope` is
  `"process-cumulative-allocator"` and includes allocations before the call.

## Provenance and preflight

`sm.diagnostics.provenance(options)` returns schema
`snowmoon.diagnostics.provenance.v1` as a validated JSON-normalized object:

```lua
sm.diagnostics.provenance({
  engine_revision = "abc1234-dirty", -- optional; env fallback; default "unrecorded"
  config = { ... },                  -- required JSON table
  dataset = { identity = "..." },    -- required table with nonempty identity
  seeds = { model = 1729, data = 9137 },
  rank = 0, world_size = 1,          -- both or neither; defaults 0 / 1
  backend = { device = "cpu", precision = "float32" },
  hardware = { ... },                -- optional JSON table
})
```

The result pins `engine = { version, revision }`, canonical `config_hash` and
normalized `config`, `dataset`, `seeds = { base, effective, rank, world_size }`,
`backend`, and `hardware`. With `world_size = 1`, `effective` equals `base`;
with `world_size > 1`, every seed must be `<= 2147483646` and `effective[name]`
is `rank_seed(base[name], rank, world_size, name)`. `engine_revision` falls back
to `SNOWMOON_ENGINE_REVISION` when present, otherwise `"unrecorded"`. Backend
defaults to `{ device = "unrecorded", precision = "unrecorded" }` when omitted.
All fields are validated through strict JSON encoding/decoding.

`sm.diagnostics.preflight(options)` validates a planned training run before
work begins and returns schema `snowmoon.diagnostics.preflight.v1` with
`passed = true`, `total_tokens`, `provenance`, and `checkpoint` metadata. It
requires `config`, `dataset`, nonempty `seeds`, `device`, `precision` (default
`"float32"`), `steps`, and `tokens_per_step`; `rank`/`world_size`,
`checkpoint_path`, `resume_from`, `engine_revision`, `backend`, `hardware`,
`checkpoint_overwrite`, and `publication_probe` are optional. It checks:

- supported device/precision pairs; non-`float32` precision requires CUDA;
- positive exact `steps` and `tokens_per_step` whose product stays below `2^53`;
- device health via `sm.diagnostics.health(device)` and includes that JSON
  object as `result.health`;
- `checkpoint_path` resolves to a valid destination path and records
  `checkpoint.path`, `checkpoint.provided_path`, and `checkpoint.exists`;
- `checkpoint_overwrite = false` rejects an existing checkpoint target and
  `checkpoint_overwrite = true` permits replacing it; omitting the option keeps
  the legacy non-failing existence check;
- `publication_probe = true` requires `checkpoint_path` and performs an opt-in
  atomic publication probe: it durably publishes a small sibling probe file
  (`<checkpoint>.preflight-publication-probe`), reads back and verifies its
  content, removes it, and records
  `checkpoint.publication_probe = { published = true, content_verified = true,
  cleaned = true }`. This is the only preflight mode that creates a transient
  file; failure cleans the temporary file and fails preflight;
- `resume_from`, when provided, opens as a nonempty readable file and records
  `checkpoint.resume_from`/`checkpoint.resume_bytes`.

Apart from the opt-in publication probe, preflight does not modify or create
checkpoints and does not promise checkpoint format validation beyond readable
nonempty content. Checkpoint publication no-clobber, failed-overwrite
preservation, and atomic multi-component resume rollback are exercised by
`tests/infrastructure_test.lua` and `benchmarks/stage4/infrastructure.lua`.

## 6ND FLOPs, tokens/sec, and MFU denominators

`sm.diagnostics.training_flops({ parameters = N, tokens = D,
parameter_definition = "..." })` returns the 6ND estimate
`flops = 6 * parameters * tokens` with `estimator = "6ND"`, `factor = 6`, and
the caller's `parameter_definition` (default `"unspecified"`). `parameters`
must be a positive exact integer and `tokens` a nonnegative exact integer below
`2^53`. 6ND is a first-order training estimate and does not model attention,
embedding/lookup, normalization, or optimizer kernel details; callers must
pin whether `N` includes embeddings/head matrices and report it alongside MFU.

`sm.diagnostics.training_efficiency(options)` computes `tokens_per_sec`,
`achieved_tflops`, and MFU against explicitly provided denominators:

- `theoretical_peak_tflops` / `theoretical_source`: optional caller-supplied
  dense theoretical peak (source defaults `"caller-provided"`);
- `kernel_ceiling_tflops` / `kernel_source`: optional measured dense kernel
  ceiling (source defaults `"caller-provided"`).

`options` also accepts `parameters`, `tokens`, `seconds`, and
`parameter_definition`. When a denominator is omitted, its entry is
`{ available = false, reason = "not-provided" }`; when present, it is
`{ available = true, tflops, source, mfu_percent }`. Supplying a denominator
source without its matching `_tflops` value is rejected. Snowmoon does not
inject hardware peak assumptions (the Smol Training Playbook itself mixes
different theoretical figures and precision classes), so CPU/CUDA performance
reports must state which denominator and backend configuration were used.

## Stage 4 diagnostics workload

`benchmarks/stage4/training_diagnostics.lua [cpu|cuda] [theoretical-tflops]`
runs a deterministic tiny-Llama training workload with:

- `sm.diagnostics.preflight` before training and before resume from a saved
  mid-run checkpoint;
- timed per-step forward/backward/optimizer rows and end-to-end tokens/sec;
- 6ND FLOPs and MFU for both unique trainable parameters including embeddings
  and excluding embed/head matrices, against a measured dense FP32 matmul
  `kernel_ceiling` plus an optional command-line theoretical denominator;
- JSON-normalized pinned provenance (`diagnostics_provenance_json`), raw
  training/eval rows, checkpoint save/load timing, resume parameter/loss
  parity checks, and current/peak memory snapshots with explicit scopes;
- measured copy-bandwidth, tiny-op dispatch/launch overhead, dense FP32 matmul
  ceiling, and on CUDA pageable host/device copy bandwidth probes.

The workload emits additive `STAGE4` records (`diagnostics_roofline_result`
and `diagnostics_result`) compatible with `benchmarks/stage4/regression.lua`.
Probe shapes, precision, environment flags, and backend configuration are
recorded in the log/provenance; hardware-specific playbook figures are not
encoded as thresholds.

`benchmarks/stage4/infrastructure.lua [cpu|cuda]` is the PB6 repeatable
infrastructure workload. It emits `STAGE4 infrastructure_health_json`,
`infrastructure_provenance_json`, `infrastructure_memory_json`, and
`infrastructure_result` records covering:

- device health and JSON-pinned provenance;
- preflight with an opt-in atomic publication probe;
- checkpoint publication no-clobber, failed-overwrite preservation, cleanup of
  `.partial.*` temporary files, and failed multi-component resume rollback;
- temporary-file Safetensors tensor write/read throughput (8 MiB payload) and
  deterministic JSONL scan/parse throughput (16,384 records; explicit
  fingerprint skips the open-time file hash);
- stream iteration batch latency and repeated checkpoint-restore latency;
- small-tensor allocation latency and CUDA post-GC live-byte accounting;
- on CUDA only: stream create/close and empty synchronize latency, plus CUDA
  graph replay vs eager launch overhead and graph output parity.

All probes use bounded synthetic data in a temporary directory and clean up
their files. Measured values depend on host storage, CPU, GPU/driver, and
thread settings; they are evidence, not regression thresholds beyond the
result record's explicit parity/error tolerance.

## Verified backend limits and long-context gaps

CUDA probe and test evidence now spans NVIDIA T4 (compute 7.5), A10/A10G
(8.6), A100 (8.0), L4 (8.9), H100 (9.0), and B200 (10.0), all via the Modal
runner on driver `620.70.10`; other driver branches, Metal, and ROCm remain
unverified. A tiled-attention NVRTC preamble error on Ampere+ was found and
fixed while expanding this matrix. Context parallelism and ring attention are
available as eager-only first-order `sm.distributed` APIs (`ring` P2P online
softmax and `all_gather` K/V modes) with two- and four-rank tests plus Llama
training parity and an 8192-global-token tiny-model benchmark. They require
equal contiguous time shards and support GQA, sliding windows and sinks,
user masks, and packed document IDs. The benchmark results cover their named
workload and configuration. Qualifying packed long-context training requires
measuring document-ID gathering, per-rank memory, and step time at the
intended context lengths. The
storage/data probes measure temporary files and pageable host buffers, not
persistent filesystem or pinned-DMA peak throughput. These hardware-specific
figures are never used as portable thresholds.

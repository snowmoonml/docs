---
title: Build a model from layers
description: Compose a module, train with AdamW, and inspect its predictions.
---

Train a small classifier on four points with two features each. The first
layer maps the two inputs to eight hidden features. ReLU applies a
nonlinearity, and the second layer returns two class logits per point.

Save this as `classifier.lua` and run `snowmoon run classifier.lua`.

```lua
local sm = require("snowmoon")
local nn = sm.nn
local hidden = nn.Linear(2, 8, 1729)
local relu = nn.ReLU()
local classifier = nn.Linear(8, 2, 1730)

local model = nn.Module(function(self, inputs)
    return self.classifier(self.relu(self.hidden(inputs)))
end)
model:register_module("hidden", hidden)
model:register_module("relu", relu)
model:register_module("classifier", classifier)

local inputs = sm.tensor({0, 0, 0, 1, 1, 0, 1, 1}, {4, 2})
local targets = sm.indices({1, 2, 2, 1})
local optimizer = sm.optim.AdamW(model:parameters(), { lr = 0.05 })
local history = {}

local function loss()
    return nn.cross_entropy(model(inputs), targets)
end

history[1] = sm.no_grad(loss):get()
for step = 1, 150 do
    optimizer:zero_grad()
    loss():backward()
    optimizer:step()
    if step % 10 == 0 then
        history[#history + 1] = sm.no_grad(loss):get()
    end
end

local logits = sm.no_grad(function() return model(inputs) end)
local hits = 0
for row = 1, inputs:shape()[1] do
    local prediction = logits:get(row, 1) >= logits:get(row, 2) and 1 or 2
    if prediction == targets:get(row) then hits = hits + 1 end
end
print(("loss %.4f to %.4f | %d/4 training points correct"):format(
    history[1], history[#history], hits))
```

Registering the child layers lets `model:parameters()` collect their weights
for the optimizer and gives `model:named_parameters()` paths like
`hidden.weight` and `classifier.bias`.

`cross_entropy` takes raw logits of shape `{batch, classes}` and an integer vector
of one-based class labels. Use `sm.indices` for the labels and pass the model
output directly. The accuracy printed here is for the four training points.

If you run the example in Notebook with the engine on `LUA_PATH`, add
`snowmoon.plot(history, "Training loss")` before the end of the same cell.
The first point is the initial loss. Each subsequent point represents
ten updates. See [Notebook output](/notebook-output) for more ways to
inspect results.

Continue with [checkpointing](/checkpoints) to save training state or
pick a [dataset example](/examples) for a larger model.
Look up [layer shapes and optimizer defaults](/nn-reference) as you adapt the model.

## GPT-2, BERT, DistilBERT, and Llama pretrained state mapping

The engine includes local HuggingFace config/state-dict adapters:

- `require("examples.gpt2.gpt2_model")` exposes `config_from_hf(config)`,
  `new(config, device)`, `load_hf_weights(model, path_or_tensors)`,
  `hf_tensors(model)`, `save_pretrained(model, directory, options)`, and
  `from_pretrained(directory, options)`. GPT-2 HuggingFace Conv1D weights
  (`attn.c_attn`, `attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`) are transposed and
  split/combined into Snowmoon Linear weights; tied token/output embeddings and
  Safetensors/sharded indexes are supported. The model implements learned
  positions, pre-LayerNorm blocks, GELU-new/other activations, attention scaling
  options, padding masks, and chunked KV-cache inference. Dropout config fields
  are accepted for checkpoint compatibility but not applied (inference mapping).
  `model` is a module callable under `sm.jit(model)` for tensor-only forwards.
  Cached generation is available via
  `luajit examples/gpt2/generate.lua --model DIR --prompt TEXT [--tokenizer-dir DIR] [--context N]`
  with the same greedy/sampling, penalty, stop, seed, and precision options
  (`float32`, `float64`, and CUDA `bfloat16`/`bfloat16_activations`) as the
  Llama/TinyStories generators. Deterministic next-token training with
  AdamW/step checkpointing and fresh-process resume is available via
  `luajit examples/gpt2/train.lua --model DIR --data FILE --steps N
  [--checkpoint PATH] [--resume PATH] [--output DIR] [--device cpu|cuda]
  [--precision float32|float64]`. Without `--precision` training uses the
  model config dtype; `--precision float32` or `float64` casts the loaded
  model/weights to that dtype, and checkpoints record the training precision
  (resuming with a different precision is rejected as a model/precision
  mismatch).
  Window sampling uses an exact uint64 31-bit LCG (sampler version 2) with
  bounds covering the minimum `context + 1`-token corpus and both endpoints;
  checkpoints record model-config, tokenizer-state, raw-corpus/encoded-token
  stream, and sampler identity so changed artifacts are rejected while
  directory relocation with matching identity is allowed. Legacy checkpoints
  without the versioned identity/sampler fields are rejected for an explicit
  restart. `save_pretrained` preflights the complete output set (weights,
  sharded shards, index, and config), rejects directory targets and
  overwrite-disabled collisions before writing, and publishes config
  atomically after weights.
- `require("examples.bert.bert_model")` provides BERT config/weight mapping
  (`config_from_hf`, `new`, `new_mlm`, `new_for_sequence_classification`,
  `new_for_token_classification`, `new_for_question_answering`,
  `load_hf_weights`, `hf_tensors`, `save_pretrained`, `from_pretrained`) for
  absolute-position BERT encoders, `BertForMaskedLM`,
  `BertForSequenceClassification`, `BertForTokenClassification`, and
  `BertForQuestionAnswering` (start/end span logits): word/position/
  token-type embeddings, bidirectional post-LayerNorm attention blocks,
  GELU/other activations, key-padding and pairwise masks (Snowmoon
  zero-allowed/nonzero-blocked convention), pooler output, tied MLM decoder
  head, `bert.`/`classifier.` HF tensor mapping, automatic architecture
  detection or `sequence_classification = true` / `token_classification = true`
  / `question_answering = true` loading, and Safetensors/sharded weights. BERT
  adapters support `float32`, `float64`, and `bfloat16`. The masked-LM example
  replaces selected tokens with deterministic random vocabulary IDs and
  stores active dropout generators for fresh-process resume. Run
  `luajit examples/bert/train_mlm.lua --model DIR --data FILE --steps N
  [--checkpoint PATH] [--resume PATH] [--output DIR] [--device cpu|cuda]
  [--precision float32|float64] [--mask-prob P]`. Checkpoints created with
  active dropout before generator state was saved cannot reproduce an exact
  restart. Export refuses to replace an existing config without
  `--overwrite` and records the architecture of the exported head. BERT
  sequence-classification training/resume is available through
  `luajit examples/bert/train_classifier.lua --model DIR --tokenizer-dir DIR
  --data FILE --steps N [--precision float32|float64]` with one
  `label<TAB>text` example per line, zero-based labels, `pad_token_id = 0`,
  deterministic sampler identity, tokenizer/model/data/precision checkpoint
  pinning, context/truncation, and architecture-preserving Safetensors export.
  The same CLI auto-detects DistilBERT directories (`model_type = "distilbert"`)
  and trains/resumes `DistilBertForSequenceClassification` with the same
  identity, padding, precision, and export contract.
- `require("examples.bert.distilbert_model")` provides DistilBERT
  config/weight mapping (`config_from_hf`, `new`,
  `new_for_sequence_classification`, `load_hf_weights`, `hf_tensors`,
  `save_pretrained`, `from_pretrained`) for the encoder and sequence
  classification head. It supports word and learned/sinusoidal position
  embeddings, LayerNorm epsilon `1e-12`, multi-head post-LayerNorm attention
  with key-padding masks, ReLU/GELU/SiLU FFN activations, `pre_classifier.`/
  `classifier.` HF tensor mapping (including `distilbert.` classifier
  checkpoints), Safetensors/sharded weights, and `float32`/`float64` inference.
  The independent NumPy fixture covers encoder/classifier parity, persistence,
  and compiled `sm.jit` forwards.
- `require("examples.gptj.gptj_model")` provides GPT-J config/weight mapping
  (`config_from_hf`, `new`, `load_hf_weights`, `hf_tensors`, `save_pretrained`,
  `from_pretrained`) for the HuggingFace GPT-J causal decoder: learned word
  embeddings, sinusoidal interleaved rotary positions (including partial
  `rotary_dim`), parallel attention/MLP residual blocks, GELU/ReLU/SiLU/tanh
  activations, biased `lm_head`, tied/untied embeddings, KV-cache prefill/decode,
  `float32`/`float64`/`bfloat16`, and Safetensors/sharded weights. Deterministic
  training/resume is available via `luajit examples/gptj/train.lua --model DIR
  --data FILE --steps N ...`, and cached greedy/sampling generation via
  `luajit examples/gptj/generate.lua --model DIR --prompt TEXT ...`.
- `require("examples.opt.opt_model")` provides OPT config/weight mapping
  (`config_from_hf`, `new`, `load_hf_weights`, `hf_tensors`, `save_pretrained`,
  `from_pretrained`) for HuggingFace OPT causal decoders: learned positional
  embeddings with the OPT offset, `word_embed_proj_dim` input/output
  projections when it differs from `hidden_size`, pre-LayerNorm decoder layers,
  tied/untied LM heads, padding masks, KV-cache prefill/decode, compiled
  forwards, `float32`/`float64` dtype selection, and Safetensors/sharded
  weights. Deterministic training/resume is available via
  `luajit examples/opt/train.lua --model DIR --data FILE --steps N ...`, and
  cached greedy/sampling generation via `luajit examples/opt/generate.lua
  --model DIR --tokenizer-dir DIR --prompt TEXT ...`.
- `require("examples.llama.llama_model")` provides the Llama config/weight
  mapping with RoPE/rope-scaling, GQA, tied embeddings, optional biases, and
  context-parallel document IDs; Llama also supports `float32`, `float64`, and
  `bfloat16` configs. The same adapter accepts HuggingFace `qwen2` configs
  (Qwen2's q/k/v projection biases with no o_proj bias) and `mistral` configs
  (no projection biases, `head_dim`, and full causal attention matching
  Transformers eager/SDPA behavior; Qwen2 `use_sliding_window = true` is
  rejected and Mistral flash-attention sliding-window behavior is not applied).
  Both preserve `model_type` and their projection-bias layout through
  `save_pretrained`/`from_pretrained`, support KV-cache prefill/decode parity,
  and work with `examples/llama/train.lua` and `examples/llama/generate.lua`
  (including cached greedy generation). Deterministic next-token training and fresh-process resume
  are available via `luajit examples/llama/train.lua --model DIR --data FILE
  --steps N [--checkpoint PATH] [--resume PATH] [--output DIR]
  [--device cpu|cuda] [--precision float32|float64]`; checkpoints pin model
  config, tokenizer state, corpus/token stream, sampler version, and precision,
  and `save_pretrained` preserves the training context.
- `require("examples.tinystories.gpt_neo")` provides GPT-Neo global/local
  attention mapping, sliding-window masks, and sharded pretrained loading, with
  `float32`/`float64`/`bfloat16` dtype support. HuggingFace configs with JSON
  `null` `intermediate_size` default to `4 * hidden_size`. Deterministic
  next-token training/resume is available via
  `luajit examples/tinystories/train.lua --model DIR --data FILE --steps N
  [--checkpoint PATH] [--resume PATH] [--output DIR] [--device cpu|cuda]
  [--precision float32|float64]`; checkpoints pin model config, tokenizer
  state, corpus/token stream, exact sampler version, and precision, and
  `save_pretrained` preserves the training context.

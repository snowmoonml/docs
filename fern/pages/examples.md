---
title: Training examples
description: Pick a Snowmoon project by task, dataset, and compute needs.
---

Run these commands from the engine checkout. The examples fetch or prepare their own data where indicated.

| Project | What you train | First command |
| --- | --- | --- |
| MNIST | An MLP that classifies handwritten digits | `make mnist MNIST_EPOCHS=1` downloads MNIST and runs one CPU epoch. |
| Tiny GPT | A one-block language model on Tiny Shakespeare | `make tiny-gpt GPT_STEPS=16` fetches the corpus and runs a short CPU training check. |
| Six-layer Shakespeare | A character model with validation, gradient accumulation, and resume | Follow [Save and resume training](/checkpoints#resume-the-shakespeare-example) for a short CUDA run. |
| Speech Commands | A Conv1d classifier for one-second audio clips with feature-cache identity, named checkpoint resume, legacy weights reading, and logits metadata | Run `make kws-features` to prepare features, then `make kws KWS_STEPS=1` for a CPU check; use `--checkpoint`/`--resume` and `--logits-out` (plus `.json` metadata) for replayable runs. |
| LibriSpeech | A CTC speech recognizer | Follow the [speech recognition guide](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#train-and-evaluate-speech-recognition) to prepare data and measure word error rate. |
| GPT-2 training/resume | A HF-style GPT-2 decoder trained next-token with AdamW and checkpoint resume in FP32 or FP64 | `luajit examples/gpt2/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; pass `--precision float64` for FP64 training. |
| GPT-Neo training/resume | A GPT-Neo decoder with exact sampler identity, checkpoint resume, and context-preserving export in FP32 or FP64 | `luajit examples/tinystories/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; pass `--precision float64` for FP64 training. |
| Llama training/resume | A Llama-style decoder trained next-token with AdamW, checkpoint identity, and context-preserving export in FP32 or FP64 | `luajit examples/llama/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; pass `--precision float64` for FP64 training. |
| GPT-J training/resume | A GPT-J causal decoder trained next-token with AdamW, exact sampler identity, checkpoint resume, and context-preserving export in FP32 or FP64 | `luajit examples/gptj/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; generate with `luajit examples/gptj/generate.lua --model DIR --tokenizer-dir DIR --prompt TEXT`. |
| OPT training/resume | A HuggingFace-style OPT causal decoder with learned positional embeddings, optional projection widths, KV-cache generation, and identity-pinned training resume in FP32 or FP64 | `luajit examples/opt/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; generate with `luajit examples/opt/generate.lua --model DIR --tokenizer-dir DIR --prompt TEXT`. |
| GPT-NeoX training/resume | A GPT-NeoX causal decoder with parallel residual blocks, partial rotary embeddings, exact sampler identity, checkpoint resume, and context-preserving FP32/FP64 export | `luajit examples/gpt_neox/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; generate with `luajit examples/gpt_neox/generate.lua --model DIR --tokenizer-dir DIR --prompt TEXT`. |
| BLOOM training/resume | A BLOOM causal decoder with ALiBi attention, interleaved QKV projections, tied embeddings, KV-cache generation, exact sampler identity, checkpoint resume, and context-preserving FP32/FP64 export | `luajit examples/bloom/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; generate with `luajit examples/bloom/generate.lua --model DIR --tokenizer-dir DIR --prompt TEXT`. |
| Falcon training/resume | A Falcon causal decoder with ALiBi or rotary attention, multi-query/GQA projections, optional biases, KV-cache generation, exact sampler identity, checkpoint resume, and context-preserving FP32/FP64 export | `luajit examples/falcon/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; generate with `luajit examples/falcon/generate.lua --model DIR --tokenizer-dir DIR --prompt TEXT`. |
| T5 seq2seq training/resume | A T5 encoder-decoder trained from paired `source<TAB>target` TSV text with relative position bias, cross-attention, deterministic sampler identity, and context-preserving FP32/FP64 resume | `luajit examples/t5/train.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`; generate with `luajit examples/t5/generate.lua --model DIR --tokenizer-dir DIR --prompt TEXT`. |
| BERT/DistilBERT classifier training/resume | A BERT or DistilBERT sequence classifier trained from labeled TSV text with deterministic sampling, padding masks, and identity-pinned checkpoint resume | `luajit examples/bert/train_classifier.lua --model DIR --tokenizer-dir DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`. |
| BERT MLM training/resume | A BERT masked-language model trained with deterministic token masking, AdamW, and identity-pinned checkpoint resume | `luajit examples/bert/train_mlm.lua --model DIR --data FILE --steps N --checkpoint PATH`, then resume with `--resume PATH`. |

## Benchmarks

Short runs verify the training path. Use [Benchmark and profile training](/performance) for timed updates and CUDA traces. For measured quality, evaluation splits, and comparable settings, see the [benchmark suite](https://github.com/snowmoonml/snowmoonml/tree/main/benchmarks).

The Speech Commands demo bundle runs from an installed engine using the saved
checkpoint and WAV files. The inference command prints the predicted label,
confidence, and checkpoint update for each clip. [Build and run the demo](https://github.com/snowmoonml/snowmoonml/blob/main/benchmarks/kws/README.md#run-inference-with-the-installed-engine)

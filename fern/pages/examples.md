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
| Speech Commands | A Conv1d classifier for one-second audio clips | Run `make kws-features` to prepare features, then `make kws KWS_STEPS=1` for a CPU check. |
| LibriSpeech | A CTC speech recognizer | Follow the [speech recognition guide](https://github.com/snowmoonml/snowmoonml/blob/main/docs/guide.md#train-and-evaluate-speech-recognition) to prepare data and measure word error rate. |

## Benchmarks

Short runs verify the training path. Use [Benchmark and profile training](/performance) for timed updates and CUDA traces. For measured quality, evaluation splits, and comparable settings, see the [benchmark suite](https://github.com/snowmoonml/snowmoonml/tree/main/benchmarks).

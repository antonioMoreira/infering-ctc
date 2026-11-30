# infering-ctc: project description (v1)

- **Date:** 2026-11-30
- **Status:** Draft. Decisions are recorded in [`docs/adr/`](adr/README.md); this document links them together.
- **Related:** [open questions v1](project-open-questions-v1.md), [development laptop v1](development-laptop-v1.md)

## Purpose

A Rust server that performs CTC forced alignment on the GPU: given an audio segment and its transcript, it returns token and word timestamps. It runs next to a vLLM ASR model on one GPU and applies inference-engineering practices (batching, TensorRT, custom kernels) from the book *Inference Engineering*, chapters 6.3 and 7. It is also a vehicle to learn cuTile Rust.

## System context

```
┌───────────────────────────────────────────────┐
│ ┌────────────────┐ ┌────────────────────┐     │
│ │vLLM - ASR MODEL│ │TensorRT - CTC MODEL│     │
│ └─────────▲──────┘ └──┬───────────▲─────┘     │
│      │    │           │           │           │
│ ┌────▼────┴───────────▼───────────┴─────────┐ │
│ │  inference-orchestrator [::1]:50051       │ │
│ └───────────────────────────────────────────┘ │
└───────────────────────────────────────────────┘
```

- `inference-orchestrator` is the orchestrator. It receives the client streams, gets transcripts from vLLM, and sends (audio, text) pairs to the CTC server. This project is the "TensorRT - CTC MODEL" box ([ADR 0005](adr/0005-ctc-forced-alignment-service.md)).
- Many streams are active at once, so the CTC server receives bursts of alignment requests.

## Decisions so far

| ADR | Decision |
|---|---|
| [0001](adr/0001-gpu-inference-with-tensorrt.md) | GPU inference with plain TensorRT, driven from Rust. No CPU serving, no TensorRT-LLM. |
| [0002](adr/0002-onnx-as-model-format.md) | The model is exported to ONNX (from fairseq2 for omniASR, NeMo for Canary CTC); TensorRT engines are built from ONNX. |
| [0003](adr/0003-pixi-for-external-dependencies.md) | All non-Cargo dependencies live in `pixi.toml`. |
| [0004](adr/0004-target-hardware-rtx-pro-6000-blackwell.md) | Target: one RTX PRO 6000 Blackwell Server Edition (96 GB, sm_120), CUDA 13, 20 vCPU, 80 GB RAM. Driver version deferred. |
| [0005](adr/0005-ctc-forced-alignment-service.md) | The server does forced alignment only and is called only by the orchestrator. |
| [0006](adr/0006-one-ctc-model-per-language.md) | Superseded by 0009. |
| [0007](adr/0007-mig-gpu-partitioning.md) | Proposed, to be studied: split the GPU between vLLM and CTC with MIG. |
| [0008](adr/0008-cutile-rust-for-custom-kernels.md) | Custom kernels (front end, alignment) in cuTile Rust, outside the TensorRT engine. |
| [0009](adr/0009-one-multilingual-ctc-model.md) | One multilingual CTC model for PT, EN and ES; start with `omniASR_CTC_300M_v2`, final choice by word-timestamp error. |

## Model

One multilingual CTC model serves PT (Brazilian), EN and ES ([ADR 0009](adr/0009-one-multilingual-ctc-model.md)). Candidates, compared by word-timestamp error:

| Model | Architecture | Input | Output frame | Vocabulary | Licence |
|---|---|---|---|---|---|
| [`omniASR_CTC_300M_v2`](https://github.com/facebookresearch/omnilingual-asr) (starting point) | wav2vec2 + CTC, ~325M, fairseq2 | raw 16 kHz waveform, < 40 s | 20 ms | ~10k tokens | Apache 2.0 |
| [`omniASR_CTC_1B_v2`](https://github.com/facebookresearch/omnilingual-asr) | wav2vec2 + CTC, ~975M, fairseq2 | raw 16 kHz waveform, < 40 s | 20 ms | ~10k tokens | Apache 2.0 |
| Auxiliary CTC model in [`nvidia/canary-1b-v2`](https://huggingface.co/nvidia/canary-1b-v2) | FastConformer CTC (to confirm), NeMo | log-mel features | probably 80 ms | to confirm | CC-BY-4.0 |

The per-language NVIDIA models from [ADR 0006](adr/0006-one-ctc-model-per-language.md) are no longer used; the PT one was non-commercial.

## Request pipeline

1. **Input:** audio segment plus transcript and language, from the orchestrator.
2. **Audio front end:** resample to 16 kHz mono. omniASR takes this waveform directly; the Canary CTC model would also need log-mel features with its exact preprocessor settings (GPU kernel candidate, [0008](adr/0008-cutile-rust-for-custom-kernels.md)).
3. **Encoder:** the TensorRT engine produces per-frame CTC logits.
4. **Text preparation:** normalize the transcript to the model's alphabet (case, punctuation, numbers), tokenize with the model's tokenizer, and keep a map from tokens back to the original words.
5. **Forced alignment:** log-softmax over the vocabulary, keep only the transcript's tokens, then Viterbi over the CTC trellis for the given token sequence. Both are GPU kernel candidates.
6. **Output:** token and word start and end times mapped back onto the original transcript, with per-word scores.

## Batching (proposed, not decided)

Each request is one encoder pass, so token-level continuous batching from LLM engines does not apply. The proposed design is a continuously running scheduler in front of the single model: each iteration takes whatever requests are queued, groups them into length buckets up to a frame budget, runs one batched encoder pass and one batched alignment pass, and returns results as soon as they finish. This avoids static batching's waiting and limits padding. Bucket sizes match TensorRT optimization profiles, which also allows CUDA graphs per bucket.

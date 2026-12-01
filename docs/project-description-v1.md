# infering-ctc: project description (v1)

- **Date:** 2026-11-30
- **Status:** Draft. Decisions are recorded in [`docs/adr/`](adr/README.md); this document links them together.
- **Related:** [open questions v1](project-open-questions-v1.md), [implementation plan v1](../.plans/ai/plan-pdv1-v1.md), [measurements v1](measurements-v1.md)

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
| [0002](adr/0002-onnx-as-model-format.md) | Superseded by 0012. |
| [0003](adr/0003-pixi-for-external-dependencies.md) | All non-Cargo dependencies live in `pixi.toml`. |
| [0004](adr/0004-target-hardware-rtx-pro-6000-blackwell.md) | Target: one RTX PRO 6000 Blackwell Server Edition (96 GB, sm_120), CUDA 13, 20 vCPU, 80 GB RAM. Driver version deferred. |
| [0005](adr/0005-ctc-forced-alignment-service.md) | The server does forced alignment only and is called only by the orchestrator. |
| [0006](adr/0006-one-ctc-model-per-language.md) | Superseded by 0009. |
| [0007](adr/0007-mig-gpu-partitioning.md) | Proposed, to be studied: split the GPU between vLLM and CTC with MIG. |
| [0008](adr/0008-cutile-rust-for-custom-kernels.md) | Custom kernels (front end, alignment) in cuTile Rust, outside the TensorRT engine. |
| [0009](adr/0009-one-multilingual-ctc-model.md) | Superseded by 0013. |
| [0010](adr/0010-develop-on-rtx-pro-6000.md) | Development happens on an RTX PRO 6000 machine, not the laptop. |
| [0011](adr/0011-rust-only-codebase.md) | All project code is Rust; no Python code or Python environment. |
| [0012](adr/0012-published-onnx-exports.md) | Model files are sherpa-onnx's published ONNX exports; TensorRT engines are built from them in Rust. |
| [0013](adr/0013-omniasr-ctc-model-candidates.md) | One multilingual CTC model for PT, EN and ES: `omniASR_CTC_300M` or `omniASR_CTC_1B`, chosen by word-timestamp error. |
| [0014](adr/0014-source-layout-by-pipeline-stage.md) | Source modules named after pipeline stages; TensorRT bindings in a `tensorrt-sys` crate. |
| [0015](adr/0015-tensorrt-10-from-conda-forge.md) | TensorRT 10.16 from conda-forge; FP16/BF16 through builder flags. |
| [0016](adr/0016-onnx-runtime-reference-runner.md) | ONNX Runtime through `ort` is the CPU reference (per-frame logits). |
| [0017](adr/0017-grpc-local-rpc.md) | gRPC (`proto/aligner.proto`) over loopback or a Unix socket for the orchestrator. |
| [0018](adr/0018-omniasr-ctc-300m-chosen.md) | `omniASR_CTC_300M` chosen by word-boundary error. |
| [0019](adr/0019-gpu-alignment-by-default.md) | Forced alignment runs on the GPU (cuTile kernels) by default. |

## Model

One multilingual CTC model serves PT (Brazilian), EN and ES ([ADR 0013](adr/0013-omniasr-ctc-model-candidates.md)), taken from [sherpa-onnx's ONNX exports](https://csukuangfj.github.io/sherpa/onnx/omnilingual-asr/models.html) of Meta's [omniASR](https://github.com/facebookresearch/omnilingual-asr) ([ADR 0012](adr/0012-published-onnx-exports.md)). Candidates, compared by word-timestamp error:

| Model | Architecture | Input | Output frame | Vocabulary | Licence |
|---|---|---|---|---|---|
| `omniASR_CTC_300M` (starting point) | wav2vec2 + CTC, ~300M | raw 16 kHz waveform, < 40 s | 20 ms | ~10k tokens | Apache 2.0 |
| `omniASR_CTC_1B` | wav2vec2 + CTC, ~1B | raw 16 kHz waveform, < 40 s | 20 ms | ~10k tokens | Apache 2.0 |

These are Meta's first omniASR checkpoints, not the `_v2` ones, because only those have published ONNX exports. The Canary-1B-v2 auxiliary CTC model ([ADR 0009](adr/0009-one-multilingual-ctc-model.md)) and the per-language NVIDIA models ([ADR 0006](adr/0006-one-ctc-model-per-language.md)) are no longer candidates.

## Request pipeline

1. **Input:** audio segment plus transcript and language, from the orchestrator.
2. **Audio front end:** decode and resample to 16 kHz mono. omniASR takes this waveform directly, so there is no log-mel step.
3. **Encoder:** the TensorRT engine produces per-frame CTC logits.
4. **Text preparation:** normalize the transcript to the model's alphabet (case, punctuation, numbers), tokenize with the model's `tokens.txt`, and keep a map from tokens back to the original words.
5. **Forced alignment:** log-softmax over the vocabulary, keep only the transcript's tokens, then Viterbi over the CTC trellis for the given token sequence. Both are GPU kernel candidates.
6. **Output:** token and word start and end times mapped back onto the original transcript, with per-word scores.

## Batching (proposed, not decided)

Each request is one encoder pass, so token-level continuous batching from LLM engines does not apply. The proposed design is a continuously running scheduler in front of the single model: each iteration takes whatever requests are queued, groups them into length buckets up to a frame budget, runs one batched encoder pass and one batched alignment pass, and returns results as soon as they finish. This avoids static batching's waiting and limits padding. Bucket sizes match TensorRT optimization profiles, which also allows CUDA graphs per bucket.

# infering-ctc

A Rust server for CTC forced alignment on the GPU. Given an audio segment and its known transcript, it returns token and word timestamps. It runs on one NVIDIA RTX PRO 6000 Blackwell next to a vLLM ASR model and applies inference-engineering practices: TensorRT engines, a continuously running batch scheduler and custom GPU kernels written in cuTile Rust.

> **Status:** design phase. The architecture is documented; there is no runnable server yet.

## How it fits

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

The orchestrator receives client audio streams, gets transcripts from vLLM and sends (audio, text) pairs to this server, the "TensorRT - CTC MODEL" box. This server never talks to clients directly.

## Stack

- **Model:** one multilingual CTC model for Portuguese (Brazilian), English and Spanish. Starting point: Meta's `omniASR_CTC_300M` (Apache 2.0), from [sherpa-onnx's ONNX exports](https://csukuangfj.github.io/sherpa/onnx/omnilingual-asr/models.html); the final choice against `omniASR_CTC_1B` is made by word-timestamp error.
- **Inference:** TensorRT engines built from the published ONNX files for sm_120, CUDA 13.
- **Code:** Rust only (edition 2024), with custom kernels in [cuTile Rust](https://github.com/NVIDIA/cuda-rust). No Python code.
- **Environment:** [pixi](https://pixi.prefix.dev) holds every non-Cargo dependency (CUDA toolkit, TensorRT).

## Documentation

- [Project description](docs/project-description-v1.md): purpose, model, request pipeline and batching design.
- [Open questions and risks](docs/project-open-questions-v1.md).
- [Architecture decision records](docs/adr/README.md): one small file per decision.
- [Agent instructions](AGENTS.md): writing rules for Markdown, ADRs and Rust.

## Plan

Implementation plans live in [`.plans/`](.plans/) (see `AGENTS.md`). The first one, for the project description v1, is [`.plans/ai/plan-pdv1-v1.md`](.plans/ai/plan-pdv1-v1.md), developed on an RTX PRO 6000 machine ([ADR 0010](docs/adr/0010-develop-on-rtx-pro-6000.md)).

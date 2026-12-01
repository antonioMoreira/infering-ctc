# infering-ctc

A Rust server for CTC forced alignment on the GPU. Given an audio segment and its known transcript, it returns token and word timestamps. It runs on one NVIDIA RTX PRO 6000 Blackwell next to a vLLM ASR model and applies inference-engineering practices: TensorRT engines, a continuously running batch scheduler and custom GPU kernels written in cuTile Rust.

> **Status:** first implementation (plan v1). The server runs omniASR CTC 300M as an FP16 TensorRT engine with GPU forced alignment in cuTile Rust; see [measurements](docs/measurements-v1.md).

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

## Quick start

Needs [pixi](https://pixi.prefix.dev), an NVIDIA driver for CUDA 13 and a GPU with enough free memory (about 3 GiB for the server, more while building engines).

```bash
pixi run fetch-models        # download and verify the ONNX exports into models/
pixi run compile             # build the FP16 engine for this GPU into engines/omniasr-ctc-300m/fp16
pixi run serve               # gRPC on [::1]:50061, Prometheus metrics on [::1]:9461 (config/serve.toml)
pixi run evaluate load       # burst load from the evaluation set (data/eval, see docs/evaluation-set-v1.md)
```

Other tools: `compile inspect` (ONNX graph), `evaluate reference` (ONNX Runtime on the export's test audio), `evaluate score` (word-boundary error and CER of a backend), `evaluate diff` (two backends), `evaluate gpu-check` (cuTile against CPU alignment), `pixi run trt-version` (TensorRT and GPU smoke test), `pixi run test`.

## Layout

- `src/`: one module per pipeline stage ([ADR 0014](docs/adr/0014-source-layout-by-pipeline-stage.md)); binaries `compile`, `serve` and `evaluate` in `src/bin/`.
- `crates/tensorrt-sys/`: C shim and Rust bindings for TensorRT and the CUDA runtime.
- `proto/aligner.proto`: the gRPC interface for the orchestrator.
- `config/serve.toml`: server configuration.

## Documentation

- [Project description](docs/project-description-v1.md): purpose, model, request pipeline and batching design.
- [Open questions and risks](docs/project-open-questions-v1.md).
- [Measurements](docs/measurements-v1.md) and [evaluation set](docs/evaluation-set-v1.md).
- [Architecture decision records](docs/adr/README.md): one small file per decision.
- [Agent instructions](AGENTS.md): writing rules for Markdown, ADRs and Rust.

## Plan

Implementation plans live in [`.plans/`](.plans/) (see `AGENTS.md`). The first one, for the project description v1, is [`.plans/ai/plan-pdv1-v1.md`](.plans/ai/plan-pdv1-v1.md), developed on an RTX PRO 6000 machine ([ADR 0010](docs/adr/0010-develop-on-rtx-pro-6000.md)).

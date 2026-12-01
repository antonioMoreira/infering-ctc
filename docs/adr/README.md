# Architecture decision records

See `AGENTS.md` for how to write them.

| ADR | Title | Status |
|---|---|---|
| [0001](0001-gpu-inference-with-tensorrt.md) | GPU inference with TensorRT | Accepted |
| [0002](0002-onnx-as-model-format.md) | ONNX as the model format | Superseded by 0012 |
| [0003](0003-pixi-for-external-dependencies.md) | Pixi for external dependencies | Accepted |
| [0004](0004-target-hardware-rtx-pro-6000-blackwell.md) | Target hardware: one RTX PRO 6000 Blackwell Server Edition | Accepted |
| [0005](0005-ctc-forced-alignment-service.md) | CTC forced-alignment service behind the orchestrator | Accepted |
| [0006](0006-one-ctc-model-per-language.md) | One CTC model per language | Superseded by 0009 |
| [0007](0007-mig-gpu-partitioning.md) | Partition the single GPU with MIG | Proposed |
| [0008](0008-cutile-rust-for-custom-kernels.md) | cuTile Rust for custom kernels | Accepted |
| [0009](0009-one-multilingual-ctc-model.md) | One multilingual CTC model | Superseded by 0013 |
| [0010](0010-develop-on-rtx-pro-6000.md) | Develop on an RTX PRO 6000 machine | Accepted |
| [0011](0011-rust-only-codebase.md) | Rust-only codebase | Accepted |
| [0012](0012-published-onnx-exports.md) | Published ONNX exports of omniASR CTC | Accepted |
| [0013](0013-omniasr-ctc-model-candidates.md) | One multilingual model: omniASR CTC 300M or 1B | Accepted |
| [0014](0014-source-layout-by-pipeline-stage.md) | Source layout by pipeline stage | Accepted |
| [0015](0015-tensorrt-10-from-conda-forge.md) | TensorRT 10 from conda-forge | Accepted |
| [0016](0016-onnx-runtime-reference-runner.md) | ONNX Runtime through `ort` as the reference runner | Accepted |
| [0017](0017-grpc-local-rpc.md) | gRPC over loopback or a Unix socket for the orchestrator | Accepted |
| [0018](0018-omniasr-ctc-300m-chosen.md) | omniASR CTC 300M chosen | Accepted |
| [0019](0019-gpu-alignment-by-default.md) | Forced alignment on the GPU by default | Accepted |

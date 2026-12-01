# Plan: project description v1, first implementation steps (draft)

- Check the RTX PRO 6000 machine: GPU, driver (≥ 610.43 for cuTile), free memory next to vLLM.
- Pixi environments: `export` (Python, fairseq2, NeMo, ONNX) and `gpu` (CUDA 13, TensorRT). Commit lock files.
- Export `omniASR_CTC_300M_v2` to ONNX; then `omniASR_CTC_1B_v2` and the Canary-1B-v2 auxiliary CTC model.
- Check ONNX outputs against the original framework.
- Evaluation set with reference word timings (PT-BR, ES, EN); pick the model by word-timestamp error.
- Transcript normalization and tokenization, with a map back to the original words.
- CPU reference: log-softmax, token gathering, Viterbi forced alignment.
- TensorRT engines for sm_120 (FP16/BF16), optimization profiles per length bucket.
- Rust server skeleton: scheduler, local RPC, metrics, load generator.
- TensorRT backend in Rust: FFI, pinned memory, copy/compute overlap, CUDA graphs.
- cuTile Rust kernels: log-softmax + gathering, batched Viterbi; check against the CPU reference.
- Measure next to vLLM, with and without MIG; FP8; CPU bottleneck; Nsight Systems.

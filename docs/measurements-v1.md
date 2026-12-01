# Measurements v1

- **Date:** 2026-12-01
- **Related:** [implementation plan v1](../.plans/ai/plan-pdv1-v1.md), [evaluation set v1](evaluation-set-v1.md), ADRs [0015](adr/0015-tensorrt-10-from-conda-forge.md) to [0019](adr/0019-gpu-alignment-by-default.md)

All numbers come from the commands in each section, run on the machine below. Raw outputs are in `results/` (git-ignored).

## Machine

| Item | Value |
|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, compute capability 12.0, 97,887 MiB |
| Driver | 620.70.06 (CUDA 13.5 user-mode driver): above the 610.43 cuTile Rust needs |
| MIG | Disabled |
| Shared with | A vLLM engine holding 83,566 MiB, idle during all measurements below |
| Free GPU memory (development budget) | 12.9 GiB (`cudaMemGetInfo`) |
| CPU | Intel Xeon Platinum 8559C, 8 cores / 16 vCPU (production has 20 vCPU) |
| RAM | 124 GiB |
| Software | pixi environment: Rust 1.100, CUDA 13.5, TensorRT 10.16.1, ONNX Runtime 1.32, Nsight Systems 2026.5 |

`pixi run trt-version` prints the TensorRT version and the GPU facts.

## Model files

Both sherpa-onnx exports verify against their pinned SHA-256 (`pixi run fetch-models`). `compile inspect` shows opset 14, input `x: FLOAT [N, num_samples]`, output `logits: FLOAT [N, num_frames, 9812]`, and layer norms decomposed into `ReduceMean`/`Pow`/`Sqrt` (300M: 3,166 nodes; 1B: 6,118 nodes, external weights). The 1B export's metadata wrongly says `300M-CTC`; the graph is the 1B one.

The ONNX Runtime reference (`evaluate reference`) reproduces sherpa-onnx's documented English test transcript exactly with both models (CER 0).

## Model choice (plan phase 1)

`evaluate score --model <m> --backend ort` on the 120-clip evaluation set (1,546 s of audio, 3,113 reference words, all aligned, none infeasible). Boundary errors pool word starts and ends against MFA times.

| Model | Mean | Median | ≤ 20 ms | ≤ 50 ms | ≤ 100 ms | Start bias | End bias | CER | CPU speed |
|---|---|---|---|---|---|---|---|---|---|
| omniASR CTC 300M | 63.4 ms | 40 ms | 19.0% | 56.5% | 88.7% | +56 ms | −42 ms | 4.0% | 29× real time |
| omniASR CTC 1B | 72.9 ms | 50 ms | 15.8% | 45.9% | 82.1% | +80 ms | −38 ms | 2.5% | 12.5× real time |

- Both models start words late and end them early: CTC emits each character as a short spike inside its sound, not at its edges.
- With each model's best constant offsets (`evaluate report --start-offset-ms --end-offset-ms`, tuned on this same set, so optimistic), 300M reaches 42.0 ms mean and 82.6% within 50 ms (offsets 40/40 ms), 1B 44.6 ms and 78.9% (60/40 ms). 300M stays ahead, so the choice does not depend on the offset.
- Per language (300M, mean / within 50 ms): EN 72.6 ms / 54.7%, ES 63.2 ms / 60.5%, PT 53.9 ms / 53.7%.
- Decision: [ADR 0018](adr/0018-omniasr-ctc-300m-chosen.md).

## Engines (plan phase 2)

Buckets from the evaluation set's durations (p25 8.6 s, p50 12.4 s, p75 15.8 s, p90 21.1 s, max 29.9 s): 8, 12, 16, 24 and 40 s, with batch sizes 20, 13, 10, 6 and 4 from an 8,000-frame budget. One optimization profile per bucket with a fixed length; requests are zero-padded to their bucket. Each 300M engine builds in about 2 minutes (685 MB plan file).

Comparison with ONNX Runtime on the same padded input (`evaluate score --backend ort --pad-to-bucket`, then `evaluate diff`), 6,226 word boundaries:

| Engine | Identical | Within one frame | Worst | Score vs MFA |
|---|---|---|---|---|
| FP16 | 99.74% | 99.98% | 4 frames (1 boundary) | unchanged (63.2 ms) |
| FP16, normalization in FP32 | 99.68% | 99.98% | 4 frames (1 boundary) | unchanged |
| BF16 | 98.65% | 99.94% | 3 frames (1 boundary) | unchanged |
| FP16, batches of 8 | 98.01% | 99.94% | 40 frames (1 boundary) | unchanged |

- The plan's criterion (all boundaries within one frame) holds for 99.9% of boundaries, not all: a handful flip at near-ties, where two paths score almost the same and a different frame is equally plausible. The 40-frame case is one word placed on the other side of a pause.
- **Padding changes the output.** The export has no attention mask (`BatchLayout(seq_lens=[x.shape[1]])`), so padded zeros take part in attention. ONNX Runtime unpadded vs padded already differs by up to 13 frames on 2 of 6,226 boundaries (99.92% within one frame), with the same mean error against MFA. Smaller buckets reduce padding; removing the effect needs a masked export (a new ADR, see [0011](adr/0011-rust-only-codebase.md)).
- FP16 is the serving engine: same accuracy as FP16 with FP32 normalization, and the FP16 layer-norm overflow TensorRT warns about did not show up on this data.
- Throughput at batch 1 (FP16, including CPU alignment): 368× real time, against 29× for ONNX Runtime on 16 CPU threads.

## GPU alignment (plan phase 4)

`evaluate gpu-check`: the same logits aligned by the CPU reference and by the cuTile kernels.

- 120/120 clips have identical token spans (37,470 token boundaries, no difference); path log-probabilities differ by at most 0.0013.
- cuTile shares the TensorRT stream and buffers directly (primary context, `Stream::borrow_raw`, raw device pointers).
- Kernels are specialized on the divisibility of tensor shapes; row counts are padded to multiples of 16 so each kernel compiles once per trellis tile size. The server compiles all 7 tile sizes (64 to 4,096 states) at start-up in about 2.9 s, using the on-disk JIT cache.
- Kernel cost per batch: Viterbi forward 4–17 ms (one block per request, sequential over frames, about 10 µs per frame), backtrace 1–3 ms, row log-sum-exp about 1 ms, gather 0.04 ms.

## Server under load (plan phases 3 and 5)

`evaluate load` against `serve` (FP16 engine, CUDA graphs on), vLLM resident but idle. Server CPU is the process's user plus system time over the run.

| Alignment | Load | Requests/s | Audio s/s | p50 | p99 | Server CPU |
|---|---|---|---|---|---|---|
| GPU | 5 bursts of 64, closed loop | 230.7 | 3,009 | 145 ms | 315 ms | — |
| GPU | 20 bursts of 128, open loop (saturation) | 283.3 | 3,655 | 4,379 ms | 8,872 ms | 1.28 cores |
| GPU | one request at a time | 79.3 | 1,085 | 10.4 ms | 34.3 ms | — |
| CPU | 5 bursts of 64, closed loop | 108.2 | 1,412 | 322 ms | 843 ms | 3.14 cores |
| CPU | 20 bursts of 128, open loop (saturation) | 144.8 | 1,868 | 8,213 ms | 17,252 ms | 4.73 cores |
| CPU | one request at a time | 37.4 | 512 | 24.7 ms | 79.9 ms | 0.69 cores |

- Every request was answered and correct: word boundaries against MFA match the offline score (62–63 ms mean).
- Server metrics under bursts: mean batch occupancy 62–65%, padding 18% of encoder samples, encoder GPU time 0.22 ms per second of audio.
- Open-loop latencies are queueing: 2,560 requests arrive at once and the server drains them at its saturation rate.
- GPU memory of the server: 3.0 GiB (engine weights, 1 GiB shared scratch, two 300 MiB logits slots, alignment buffers).

## Bottlenecks (Nsight Systems, plan phase 5)

`nsys profile --cuda-graph-trace=node` on the server during the saturation run (GPU alignment): 8.71 s of kernel time in a 9.14 s window, so the GPU is the bottleneck.

| Work | Share of GPU time |
|---|---|
| TensorRT GEMMs | 51.0% |
| TensorRT other (normalization, elementwise, conv) | 10.8% |
| TensorRT attention | 8.2% |
| cuTile Viterbi forward | 20.0% |
| cuTile row log-sum-exp | 5.8% |
| cuTile backtrace | 4.1% |
| cuTile gather | 0.1% |

- The encoder's GEMMs are the main cost. TensorRT 10.16 picks `sm80_xmma` FP16 kernels on sm_120; FP8 or a newer TensorRT may help (below).
- The Viterbi forward kernel is the next target: it is latency-bound (one global-memory round trip per frame for the shifted predecessors). Keeping the shifts in registers or processing several requests per block would cut it.
- With CPU alignment the scheduler thread is the limit (it copies the full `[frames, 9,812]` logits of every request out of pinned memory): 4.7 of 16 vCPUs are busy at saturation. With GPU alignment the server needs 1.3 vCPUs at its peak, so 20 vCPUs leave ample room for the orchestrator.

## Not measured yet

- **Under vLLM load and with a vLLM memory cap:** vLLM was resident (83.6 GB) but idle and belongs to another service; capping it (`gpu_memory_utilization`) or loading it needs its owner.
- **MIG:** enabling it needs a GPU reset and stopping vLLM. [ADR 0007](adr/0007-mig-gpu-partitioning.md) stays Proposed; the CTC server fits a `1g.24gb` slice (3 GiB used).
- **FP8:** TensorRT 10 builds FP8 only from explicitly quantized graphs (Q/DQ nodes); producing one needs NVIDIA ModelOpt (Python) or a Rust quantizer, so it needs an ADR against [0011](adr/0011-rust-only-codebase.md) first.

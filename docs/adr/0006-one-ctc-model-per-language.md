# 0006. One CTC model per language

- **Status:** Superseded by [0009](0009-one-multilingual-ctc-model.md)
- **Date:** 2026-11-30

## Context

Alignment is needed for Portuguese, English and Spanish. No single multilingual NeMo CTC model covering all three under a permissive licence was found.

## Decision

Serve one model per language through the same pipeline:

- PT: [`nvidia/stt_pt_fastconformer_hybrid_large_pc`](https://huggingface.co/nvidia/stt_pt_fastconformer_hybrid_large_pc) (CTC head only).
- EN: [`nvidia/stt_en_fastconformer_ctc_large`](https://huggingface.co/nvidia/stt_en_fastconformer_ctc_large).
- ES: [`nvidia/stt_es_conformer_ctc_large`](https://huggingface.co/nvidia/stt_es_conformer_ctc_large).

## Consequences

- The pipeline is driven by a per-model config: preprocessor settings, subsampling factor (frame duration), tokenizer and vocabulary, blank id, text normalization.
- The PT model is licensed CC-BY-NC-4.0 (non-commercial); EN and ES are CC-BY-4.0. Commercial use of the PT model must be cleared or the model replaced.
- The ES model is a Conformer (4x subsampling, full attention), unlike the two FastConformers (8x). [`nvidia/stt_es_fastconformer_hybrid_large_pc`](https://huggingface.co/nvidia/stt_es_fastconformer_hybrid_large_pc) (CC-BY-4.0) would make all three the same architecture.
- A multilingual model can replace the per-language set later through a new ADR.

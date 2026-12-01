//! CTC forced alignment on the GPU.
//!
//! Modules follow the request pipeline ([ADR 0014](../docs/adr/0014-source-layout-by-pipeline-stage.md)):
//! audio in [`acoustic_frontend`], per-frame logits from [`acoustic_model`], tokens from
//! [`text_normalization`], timestamps from [`forced_alignment`], served by [`serving`]. Engines are built
//! offline by [`model_compilation`] and the model is scored by [`evaluation`].

pub mod acoustic_frontend;
pub mod acoustic_model;
pub mod evaluation;
pub mod forced_alignment;
pub mod model_compilation;
pub mod serving;
pub mod text_normalization;

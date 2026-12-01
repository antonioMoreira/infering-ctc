//! Offline model preparation: fetch and verify the pinned ONNX exports ([`manifest`], [`fetch`]), inspect
//! their graphs ([`onnx_inspect`]) and build TensorRT engines with one optimization profile per length
//! bucket ([`engine`]).

pub mod engine;
pub mod fetch;
pub mod manifest;
pub mod onnx_inspect;

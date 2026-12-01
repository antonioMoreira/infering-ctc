//! Reads an ONNX graph's header from Rust: IR version, opsets, metadata, inputs and outputs with their
//! (possibly symbolic) dimensions, and a histogram of node types. Only the needed fields of `onnx.proto`
//! are declared; prost skips the rest (including the weights).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use anyhow::{Context, Result};
use prost::Message;

#[derive(Clone, PartialEq, Message)]
struct ModelProto {
    #[prost(int64, tag = "1")]
    ir_version: i64,
    #[prost(string, tag = "2")]
    producer_name: String,
    #[prost(string, tag = "3")]
    producer_version: String,
    #[prost(message, optional, tag = "7")]
    graph: Option<GraphProto>,
    #[prost(message, repeated, tag = "8")]
    opset_import: Vec<OperatorSetIdProto>,
    #[prost(message, repeated, tag = "14")]
    metadata_props: Vec<StringStringEntryProto>,
}

#[derive(Clone, PartialEq, Message)]
struct OperatorSetIdProto {
    #[prost(string, tag = "1")]
    domain: String,
    #[prost(int64, tag = "2")]
    version: i64,
}

#[derive(Clone, PartialEq, Message)]
struct StringStringEntryProto {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}

#[derive(Clone, PartialEq, Message)]
struct GraphProto {
    #[prost(message, repeated, tag = "1")]
    node: Vec<NodeProto>,
    #[prost(message, repeated, tag = "11")]
    input: Vec<ValueInfoProto>,
    #[prost(message, repeated, tag = "12")]
    output: Vec<ValueInfoProto>,
}

#[derive(Clone, PartialEq, Message)]
struct NodeProto {
    #[prost(string, tag = "4")]
    op_type: String,
}

#[derive(Clone, PartialEq, Message)]
struct ValueInfoProto {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    r#type: Option<TypeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TypeProto {
    #[prost(message, optional, tag = "1")]
    tensor_type: Option<TensorTypeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorTypeProto {
    #[prost(int32, tag = "1")]
    elem_type: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<TensorShapeProto>,
}

#[derive(Clone, PartialEq, Message)]
struct TensorShapeProto {
    #[prost(message, repeated, tag = "1")]
    dim: Vec<Dimension>,
}

#[derive(Clone, PartialEq, Message)]
struct Dimension {
    #[prost(int64, optional, tag = "1")]
    dim_value: Option<i64>,
    #[prost(string, optional, tag = "2")]
    dim_param: Option<String>,
}

/// One dimension of a graph input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(i64),
    /// A dynamic axis, by name.
    Symbolic(String),
    Unknown,
}

impl fmt::Display for Dim {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dim::Fixed(v) => write!(f, "{v}"),
            Dim::Symbolic(s) => f.write_str(s),
            Dim::Unknown => f.write_str("?"),
        }
    }
}

/// A graph input or output.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ONNX `TensorProto.DataType` name (`FLOAT`, ...).
    pub elem_type: &'static str,
    pub dims: Vec<Dim>,
}

/// Summary of an ONNX model.
#[derive(Debug, Clone)]
pub struct OnnxSummary {
    pub ir_version: i64,
    pub producer: String,
    pub opsets: Vec<(String, i64)>,
    pub metadata: Vec<(String, String)>,
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub op_histogram: BTreeMap<String, usize>,
}

impl fmt::Display for OnnxSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "ir_version: {}", self.ir_version)?;
        writeln!(f, "producer: {}", self.producer)?;
        for (domain, version) in &self.opsets {
            let domain = if domain.is_empty() { "ai.onnx" } else { domain };
            writeln!(f, "opset: {domain} {version}")?;
        }
        for (k, v) in &self.metadata {
            writeln!(f, "metadata: {k} = {v}")?;
        }
        for (kind, list) in [("input", &self.inputs), ("output", &self.outputs)] {
            for t in list {
                let dims: Vec<String> = t.dims.iter().map(ToString::to_string).collect();
                writeln!(f, "{kind}: {} {} [{}]", t.name, t.elem_type, dims.join(", "))?;
            }
        }
        let total: usize = self.op_histogram.values().sum();
        writeln!(f, "nodes: {total}")?;
        for (op, n) in &self.op_histogram {
            writeln!(f, "  {op}: {n}")?;
        }
        Ok(())
    }
}

/// `TensorProto.DataType` names by value (onnx.proto).
fn elem_type_name(t: i32) -> &'static str {
    match t {
        1 => "FLOAT",
        2 => "UINT8",
        3 => "INT8",
        6 => "INT32",
        7 => "INT64",
        9 => "BOOL",
        10 => "FLOAT16",
        11 => "DOUBLE",
        16 => "BFLOAT16",
        _ => "OTHER",
    }
}

fn tensor_info(v: &ValueInfoProto) -> TensorInfo {
    let tensor = v.r#type.as_ref().and_then(|t| t.tensor_type.as_ref());
    let dims = tensor
        .and_then(|t| t.shape.as_ref())
        .map(|s| {
            s.dim
                .iter()
                .map(|d| match (&d.dim_value, &d.dim_param) {
                    (Some(v), _) => Dim::Fixed(*v),
                    (None, Some(p)) => Dim::Symbolic(p.clone()),
                    _ => Dim::Unknown,
                })
                .collect()
        })
        .unwrap_or_default();
    TensorInfo { name: v.name.clone(), elem_type: elem_type_name(tensor.map_or(0, |t| t.elem_type)), dims }
}

/// Reads and summarizes an ONNX file.
pub fn inspect(path: &Path) -> Result<OnnxSummary> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let model = ModelProto::decode(bytes.as_slice()).with_context(|| format!("decoding {}", path.display()))?;
    let graph = model.graph.unwrap_or_default();
    let mut op_histogram = BTreeMap::new();
    for node in &graph.node {
        *op_histogram.entry(node.op_type.clone()).or_insert(0) += 1;
    }
    Ok(OnnxSummary {
        ir_version: model.ir_version,
        producer: format!("{} {}", model.producer_name, model.producer_version),
        opsets: model.opset_import.into_iter().map(|o| (o.domain, o.version)).collect(),
        metadata: model.metadata_props.into_iter().map(|m| (m.key, m.value)).collect(),
        inputs: graph.input.iter().map(tensor_info).collect(),
        outputs: graph.output.iter().map(tensor_info).collect(),
        op_histogram,
    })
}

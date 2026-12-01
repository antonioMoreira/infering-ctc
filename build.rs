//! Generates the gRPC server and client code from `proto/aligner.proto` (needs `protoc`, provided by pixi).

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=proto/aligner.proto");
    tonic_prost_build::configure().compile_protos(&["proto/aligner.proto"], &["proto"])?;
    Ok(())
}

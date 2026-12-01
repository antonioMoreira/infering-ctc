//! Smoke test: prints the linked TensorRT and ONNX parser versions and the visible GPU.

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("TensorRT {}", tensorrt_sys::version());
    println!("TensorRT ONNX parser {}", tensorrt_sys::onnx_parser_version());
    let device = tensorrt_sys::cuda::device_info()?;
    println!(
        "GPU: {} (compute capability {}.{}), {:.1} GiB free of {:.1} GiB",
        device.name,
        device.compute_capability.0,
        device.compute_capability.1,
        device.free_bytes as f64 / tensorrt_sys::cuda::BYTES_PER_GIB,
        device.total_bytes as f64 / tensorrt_sys::cuda::BYTES_PER_GIB
    );
    Ok(())
}

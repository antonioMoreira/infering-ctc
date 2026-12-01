//! Compiles the C shim over TensorRT's C++ API and links TensorRT and the CUDA runtime from the pixi
//! environment (`TENSORRT_ROOT`, `CUDA_ROOT`, both set by `pixi.toml` to `$CONDA_PREFIX`).

use std::env;
use std::path::PathBuf;

fn root(var: &str) -> PathBuf {
    println!("cargo:rerun-if-env-changed={var}");
    env::var_os(var)
        .or_else(|| env::var_os("CONDA_PREFIX"))
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("{var} (or CONDA_PREFIX) must point at the pixi environment; run through `pixi run`"))
}

fn main() {
    let trt = root("TENSORRT_ROOT");
    let cuda = root("CUDA_ROOT");
    println!("cargo:rerun-if-changed=cpp/shim.cpp");

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .file("cpp/shim.cpp")
        .include(trt.join("include"))
        .include(cuda.join("include"))
        .include(cuda.join("targets/x86_64-linux/include"))
        .flag_if_supported("-Wno-deprecated-declarations")
        .compile("tensorrt_shim");

    for dir in [trt.join("lib"), cuda.join("lib"), cuda.join("targets/x86_64-linux/lib")] {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
    println!("cargo:rustc-link-lib=dylib=nvinfer");
    println!("cargo:rustc-link-lib=dylib=nvonnxparser");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

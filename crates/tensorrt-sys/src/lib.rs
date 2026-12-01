//! Thin bindings to TensorRT (builder, ONNX parser, runtime) through a C shim (`cpp/shim.cpp`), plus the
//! few CUDA runtime calls the server needs (`cuda`). All `unsafe` FFI code of the project lives here
//! ([ADR 0014](../../../docs/adr/0014-source-layout-by-pipeline-stage.md)).

pub mod cuda;

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::ptr::NonNull;

/// Errors from TensorRT or the CUDA runtime.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("TensorRT: {0}")]
    TensorRt(String),
    #[error("CUDA: {0}")]
    Cuda(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Return code of a successful shim call.
const TRT_OK: i32 = 0;

/// Largest tensor rank TensorRT supports (`nvinfer1::Dims::MAX_DIMS`).
pub const MAX_DIMS: usize = 8;

/// Bit in `BuildOptions::precision_flags` that enables FP16 kernels (`BuilderFlag::kFP16`).
pub const PRECISION_FP16: u32 = 1 << 0;
/// Bit in `BuildOptions::precision_flags` that enables BF16 kernels (`BuilderFlag::kBF16`).
pub const PRECISION_BF16: u32 = 1 << 1;
/// Bit in `BuildOptions::precision_flags` that enables FP8 kernels (`BuilderFlag::kFP8`).
pub const PRECISION_FP8: u32 = 1 << 2;

/// `ILogger::Severity` levels, for `set_log_threshold`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Severity {
    InternalError = 0,
    Error = 1,
    Warning = 2,
    Info = 3,
    Verbose = 4,
}

mod ffi {
    use super::*;

    #[repr(C)]
    pub struct TrtBuildOptions {
        pub precision_flags: u32,
        pub fp32_normalization: u32,
        pub workspace_bytes: u64,
        pub optimization_level: i32,
    }

    #[repr(C)]
    pub struct TrtProfile {
        pub input_name: *const c_char,
        pub nb_dims: i32,
        pub min: *const i64,
        pub opt: *const i64,
        pub max: *const i64,
    }

    unsafe extern "C" {
        pub fn trt_last_error() -> *const c_char;
        pub fn trt_version() -> i32;
        pub fn trt_onnx_parser_version() -> i32;
        pub fn trt_set_log_threshold(threshold: i32);
        pub fn trt_build_engine_from_onnx(
            onnx_path: *const c_char,
            options: *const TrtBuildOptions,
            profiles: *const TrtProfile,
            nb_profiles: i32,
            engine_path: *const c_char,
        ) -> i32;
        pub fn trt_runtime_create() -> *mut c_void;
        pub fn trt_runtime_destroy(runtime: *mut c_void);
        pub fn trt_engine_deserialize(runtime: *mut c_void, data: *const c_void, size: usize) -> *mut c_void;
        pub fn trt_engine_destroy(engine: *mut c_void);
        pub fn trt_engine_nb_io_tensors(engine: *mut c_void) -> i32;
        pub fn trt_engine_io_tensor_name(engine: *mut c_void, index: i32) -> *const c_char;
        pub fn trt_engine_tensor_io_mode(engine: *mut c_void, name: *const c_char) -> i32;
        pub fn trt_engine_tensor_data_type(engine: *mut c_void, name: *const c_char) -> i32;
        pub fn trt_engine_nb_profiles(engine: *mut c_void) -> i32;
        pub fn trt_engine_profile_shape(
            engine: *mut c_void,
            name: *const c_char,
            profile: i32,
            which: i32,
            dims: *mut i64,
            nb_dims: *mut i32,
        ) -> i32;
        pub fn trt_engine_device_memory_size(engine: *mut c_void) -> i64;
        pub fn trt_context_create(engine: *mut c_void) -> *mut c_void;
        pub fn trt_context_destroy(context: *mut c_void);
        pub fn trt_context_set_device_memory(context: *mut c_void, memory: *mut c_void, size: i64) -> i32;
        pub fn trt_context_set_profile(context: *mut c_void, profile: i32, stream: *mut c_void) -> i32;
        pub fn trt_context_set_input_shape(
            context: *mut c_void,
            name: *const c_char,
            dims: *const i64,
            nb_dims: i32,
        ) -> i32;
        pub fn trt_context_tensor_shape(
            context: *mut c_void,
            name: *const c_char,
            dims: *mut i64,
            nb_dims: *mut i32,
        ) -> i32;
        pub fn trt_context_set_tensor_address(context: *mut c_void, name: *const c_char, address: *mut c_void) -> i32;
        pub fn trt_context_enqueue(context: *mut c_void, stream: *mut c_void) -> i32;
        pub fn trt_cuda_device_info(
            device: i32,
            name: *mut c_char,
            name_len: usize,
            major: *mut i32,
            minor: *mut i32,
            free_bytes: *mut u64,
            total_bytes: *mut u64,
        ) -> i32;
    }
}

pub(crate) fn last_error() -> String {
    // SAFETY: the shim returns a pointer to a thread-local, NUL-terminated string that stays valid until the
    // next failing call on this thread; we copy it immediately.
    unsafe { CStr::from_ptr(ffi::trt_last_error()) }.to_string_lossy().into_owned()
}

fn check(code: i32) -> Result<()> {
    if code == TRT_OK { Ok(()) } else { Err(Error::TensorRt(last_error())) }
}

fn c_string(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::InvalidArgument(format!("string contains NUL: {s:?}")))
}

fn c_path(path: &Path) -> Result<CString> {
    let s = path.to_str().ok_or_else(|| Error::InvalidArgument(format!("non-UTF-8 path {}", path.display())))?;
    c_string(s)
}

/// Splits TensorRT's packed version integer (`major * 10000 + minor * 100 + patch`) into a string.
fn format_version(packed: i32) -> String {
    /// Weight of the major version in the packed integer (`NV_TENSORRT_VERSION`).
    const MAJOR: i32 = 10_000;
    /// Weight of the minor version in the packed integer.
    const MINOR: i32 = 100;
    format!("{}.{}.{}", packed / MAJOR, packed % MAJOR / MINOR, packed % MINOR)
}

/// Version of the linked TensorRT library, e.g. `10.16.1`.
pub fn version() -> String {
    // SAFETY: plain query without arguments.
    format_version(unsafe { ffi::trt_version() })
}

/// Version of the linked TensorRT ONNX parser.
pub fn onnx_parser_version() -> String {
    // SAFETY: plain query without arguments.
    format_version(unsafe { ffi::trt_onnx_parser_version() })
}

/// Only TensorRT messages at or above this severity are printed to stderr.
pub fn set_log_threshold(severity: Severity) {
    // SAFETY: sets an integer in the shim's global logger.
    unsafe { ffi::trt_set_log_threshold(severity as i32) }
}

/// Engine build settings.
#[derive(Debug, Clone)]
pub struct BuildOptions {
    /// `PRECISION_*` bits allowed in addition to FP32.
    pub precision_flags: u32,
    /// Keep reductions, normalizations, softmax, powers and square roots in FP32 (avoids FP16 overflow in
    /// decomposed layer norms).
    pub fp32_normalization: bool,
    /// Workspace memory pool limit; `None` keeps TensorRT's default.
    pub workspace_bytes: Option<u64>,
    /// Builder optimization level 0..=5; `None` keeps TensorRT's default.
    pub optimization_level: Option<i32>,
}

/// One optimization profile for one dynamic input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile {
    pub input_name: String,
    pub min: Vec<i64>,
    pub opt: Vec<i64>,
    pub max: Vec<i64>,
}

/// Parses `onnx_path` with TensorRT's ONNX parser, builds an engine with one optimization profile per entry
/// of `profiles` and writes it to `engine_path`.
pub fn build_engine_from_onnx(
    onnx_path: &Path,
    options: &BuildOptions,
    profiles: &[Profile],
    engine_path: &Path,
) -> Result<()> {
    let onnx = c_path(onnx_path)?;
    let engine = c_path(engine_path)?;
    let names = profiles.iter().map(|p| c_string(&p.input_name)).collect::<Result<Vec<_>>>()?;
    let mut raw = Vec::with_capacity(profiles.len());
    for (profile, name) in profiles.iter().zip(&names) {
        let rank = profile.min.len();
        if profile.opt.len() != rank || profile.max.len() != rank || rank > MAX_DIMS {
            return Err(Error::InvalidArgument(format!("inconsistent profile ranks: {profile:?}")));
        }
        raw.push(ffi::TrtProfile {
            input_name: name.as_ptr(),
            nb_dims: rank as i32,
            min: profile.min.as_ptr(),
            opt: profile.opt.as_ptr(),
            max: profile.max.as_ptr(),
        });
    }
    let opts = ffi::TrtBuildOptions {
        precision_flags: options.precision_flags,
        fp32_normalization: u32::from(options.fp32_normalization),
        workspace_bytes: options.workspace_bytes.unwrap_or(0),
        optimization_level: options.optimization_level.unwrap_or(-1),
    };
    // SAFETY: all pointers are valid for the duration of the call (`names`, `profiles` and `raw` outlive it).
    check(unsafe {
        ffi::trt_build_engine_from_onnx(onnx.as_ptr(), &opts, raw.as_ptr(), raw.len() as i32, engine.as_ptr())
    })
}

/// Direction of an engine I/O tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoMode {
    Input,
    Output,
}

/// `nvinfer1::DataType` value of 32-bit floats.
pub const DATA_TYPE_FLOAT: i32 = 0;

/// TensorRT runtime; must outlive the engines it deserializes.
pub struct Runtime(NonNull<c_void>);

// SAFETY: IRuntime may be used from any thread as long as calls are not concurrent; we own it exclusively.
unsafe impl Send for Runtime {}

impl Runtime {
    pub fn new() -> Result<Self> {
        // SAFETY: creates a new runtime bound to the shim's global logger.
        NonNull::new(unsafe { ffi::trt_runtime_create() }).map(Self).ok_or_else(|| Error::TensorRt(last_error()))
    }

    /// Deserializes an engine file built by `build_engine_from_onnx`.
    pub fn deserialize(&self, plan: &[u8]) -> Result<Engine> {
        // SAFETY: `plan` is valid for `plan.len()` bytes during the call; TensorRT copies what it needs.
        NonNull::new(unsafe { ffi::trt_engine_deserialize(self.0.as_ptr(), plan.as_ptr().cast(), plan.len()) })
            .map(Engine)
            .ok_or_else(|| Error::TensorRt(last_error()))
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // SAFETY: we own the pointer and drop it once.
        unsafe { ffi::trt_runtime_destroy(self.0.as_ptr()) }
    }
}

/// A deserialized TensorRT engine.
pub struct Engine(NonNull<c_void>);

// SAFETY: ICudaEngine is thread-safe for queries; contexts are created from one thread at a time here.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl Engine {
    /// Names of all I/O tensors with their direction.
    pub fn io_tensors(&self) -> Vec<(String, IoMode)> {
        // SAFETY: indices are within `getNbIOTensors`; returned names are owned by the engine and copied.
        let n = unsafe { ffi::trt_engine_nb_io_tensors(self.0.as_ptr()) };
        (0..n)
            .filter_map(|i| {
                let name = unsafe { CStr::from_ptr(ffi::trt_engine_io_tensor_name(self.0.as_ptr(), i)) };
                let mode = unsafe { ffi::trt_engine_tensor_io_mode(self.0.as_ptr(), name.as_ptr()) };
                let mode = match mode {
                    1 => IoMode::Input,
                    2 => IoMode::Output,
                    _ => return None,
                };
                Some((name.to_string_lossy().into_owned(), mode))
            })
            .collect()
    }

    /// `nvinfer1::DataType` of a tensor (`DATA_TYPE_FLOAT` for FP32).
    pub fn tensor_data_type(&self, name: &str) -> Result<i32> {
        let name = c_string(name)?;
        // SAFETY: valid NUL-terminated name.
        Ok(unsafe { ffi::trt_engine_tensor_data_type(self.0.as_ptr(), name.as_ptr()) })
    }

    pub fn num_profiles(&self) -> usize {
        // SAFETY: plain query.
        unsafe { ffi::trt_engine_nb_profiles(self.0.as_ptr()) as usize }
    }

    /// (min, opt, max) shapes of an input in one profile.
    pub fn profile_shape(&self, input: &str, profile: usize) -> Result<[Vec<i64>; 3]> {
        let name = c_string(input)?;
        let mut out: [Vec<i64>; 3] = Default::default();
        for (which, slot) in out.iter_mut().enumerate() {
            let mut dims = [0i64; MAX_DIMS];
            let mut nb = 0i32;
            // SAFETY: `dims` holds MAX_DIMS entries, the most TensorRT writes.
            check(unsafe {
                ffi::trt_engine_profile_shape(
                    self.0.as_ptr(),
                    name.as_ptr(),
                    profile as i32,
                    which as i32,
                    dims.as_mut_ptr(),
                    &mut nb,
                )
            })?;
            *slot = dims[..nb as usize].to_vec();
        }
        Ok(out)
    }

    /// Scratch memory one context needs, the maximum over all profiles.
    pub fn device_memory_size(&self) -> usize {
        // SAFETY: plain query.
        unsafe { ffi::trt_engine_device_memory_size(self.0.as_ptr()) as usize }
    }

    /// Creates a context that uses caller-provided scratch memory (`Context::set_device_memory`).
    pub fn create_context(&self) -> Result<Context> {
        // SAFETY: the engine outlives the context because `Context` borrows nothing but callers keep the
        // engine alive (the server stores both in the same struct, contexts dropped first).
        NonNull::new(unsafe { ffi::trt_context_create(self.0.as_ptr()) })
            .map(Context)
            .ok_or_else(|| Error::TensorRt(last_error()))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: we own the pointer and drop it once.
        unsafe { ffi::trt_engine_destroy(self.0.as_ptr()) }
    }
}

/// A TensorRT execution context. Drop it before its engine.
pub struct Context(NonNull<c_void>);

// SAFETY: a context is used by one thread at a time (we own it exclusively).
unsafe impl Send for Context {}

impl Context {
    /// Gives the context scratch memory of at least `Engine::device_memory_size` bytes. The memory may be
    /// shared by contexts that never run concurrently.
    ///
    /// # Safety
    /// `memory` must stay allocated while the context is used.
    pub unsafe fn set_device_memory(&mut self, memory: *mut c_void, size: usize) -> Result<()> {
        // SAFETY: the caller guarantees the lifetime of `memory`.
        check(unsafe { ffi::trt_context_set_device_memory(self.0.as_ptr(), memory, size as i64) })
    }

    pub fn set_profile(&mut self, profile: usize, stream: &cuda::Stream) -> Result<()> {
        // SAFETY: valid context and stream handles.
        check(unsafe { ffi::trt_context_set_profile(self.0.as_ptr(), profile as i32, stream.raw()) })
    }

    pub fn set_input_shape(&mut self, name: &str, dims: &[i64]) -> Result<()> {
        let name = c_string(name)?;
        // SAFETY: `dims` is valid for its length during the call.
        check(unsafe {
            ffi::trt_context_set_input_shape(self.0.as_ptr(), name.as_ptr(), dims.as_ptr(), dims.len() as i32)
        })
    }

    /// Shape of a tensor given the current input shapes (resolves output dimensions).
    pub fn tensor_shape(&self, name: &str) -> Result<Vec<i64>> {
        let name = c_string(name)?;
        let mut dims = [0i64; MAX_DIMS];
        let mut nb = 0i32;
        // SAFETY: `dims` holds MAX_DIMS entries.
        check(unsafe { ffi::trt_context_tensor_shape(self.0.as_ptr(), name.as_ptr(), dims.as_mut_ptr(), &mut nb) })?;
        Ok(dims[..nb as usize].to_vec())
    }

    /// Binds a tensor to device memory.
    ///
    /// # Safety
    /// `address` must point to device memory large enough for the tensor and stay valid until the enqueued
    /// work finishes.
    pub unsafe fn set_tensor_address(&mut self, name: &str, address: *mut c_void) -> Result<()> {
        let name = c_string(name)?;
        // SAFETY: the caller guarantees the buffer.
        check(unsafe { ffi::trt_context_set_tensor_address(self.0.as_ptr(), name.as_ptr(), address) })
    }

    /// Enqueues inference on `stream`.
    pub fn enqueue(&mut self, stream: &cuda::Stream) -> Result<()> {
        // SAFETY: shapes and addresses were set by the caller (unsafe contract of `set_tensor_address`).
        check(unsafe { ffi::trt_context_enqueue(self.0.as_ptr(), stream.raw()) })
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: we own the pointer and drop it once.
        unsafe { ffi::trt_context_destroy(self.0.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_packed_version() {
        assert_eq!(format_version(101_601), "10.16.1");
    }

    #[test]
    fn linked_version_is_ten() {
        assert!(version().starts_with("10."), "{}", version());
    }
}

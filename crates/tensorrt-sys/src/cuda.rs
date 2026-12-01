//! The CUDA runtime calls the server needs: streams, events, device and pinned host buffers, memory copies
//! and CUDA graphs.

use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::{NonNull, null_mut};

use crate::{Error, Result};

/// Bytes in one GiB, for human-readable memory figures.
pub const BYTES_PER_GIB: f64 = (1u64 << 30) as f64;

/// Maximum device name length, including the terminating NUL (`cudaDeviceProp::name`).
const DEVICE_NAME_LEN: usize = 256;

/// `cudaSuccess`.
const CUDA_SUCCESS: c_int = 0;
/// `cudaMemcpyHostToDevice`.
const MEMCPY_HOST_TO_DEVICE: c_int = 1;
/// `cudaMemcpyDeviceToHost`.
const MEMCPY_DEVICE_TO_HOST: c_int = 2;
/// `cudaStreamNonBlocking`: the stream does not synchronize with the legacy default stream.
const STREAM_NON_BLOCKING: c_uint = 1;
/// `cudaStreamCaptureModeThreadLocal`: other threads may keep using CUDA while this thread captures.
const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

type CudaStream = *mut c_void;
type CudaEvent = *mut c_void;
type CudaGraph = *mut c_void;
type CudaGraphExec = *mut c_void;

unsafe extern "C" {
    fn cudaGetErrorString(error: c_int) -> *const c_char;
    fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaFree(ptr: *mut c_void) -> c_int;
    fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int, stream: CudaStream) -> c_int;
    fn cudaMemsetAsync(dst: *mut c_void, value: c_int, count: usize, stream: CudaStream) -> c_int;
    fn cudaStreamCreateWithFlags(stream: *mut CudaStream, flags: c_uint) -> c_int;
    fn cudaStreamDestroy(stream: CudaStream) -> c_int;
    fn cudaStreamSynchronize(stream: CudaStream) -> c_int;
    fn cudaStreamWaitEvent(stream: CudaStream, event: CudaEvent, flags: c_uint) -> c_int;
    fn cudaStreamBeginCapture(stream: CudaStream, mode: c_int) -> c_int;
    fn cudaStreamEndCapture(stream: CudaStream, graph: *mut CudaGraph) -> c_int;
    fn cudaGraphInstantiate(exec: *mut CudaGraphExec, graph: CudaGraph, flags: u64) -> c_int;
    fn cudaGraphLaunch(exec: CudaGraphExec, stream: CudaStream) -> c_int;
    fn cudaGraphDestroy(graph: CudaGraph) -> c_int;
    fn cudaGraphExecDestroy(exec: CudaGraphExec) -> c_int;
    fn cudaEventCreate(event: *mut CudaEvent) -> c_int;
    fn cudaEventDestroy(event: CudaEvent) -> c_int;
    fn cudaEventRecord(event: CudaEvent, stream: CudaStream) -> c_int;
    fn cudaEventSynchronize(event: CudaEvent) -> c_int;
    fn cudaEventElapsedTime(ms: *mut f32, start: CudaEvent, end: CudaEvent) -> c_int;
}

fn check(code: c_int) -> Result<()> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        // SAFETY: cudaGetErrorString returns a static string for any code.
        let msg = unsafe { CStr::from_ptr(cudaGetErrorString(code)) };
        Err(Error::Cuda(format!("{} (error {code})", msg.to_string_lossy())))
    }
}

/// Facts about a CUDA device.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub compute_capability: (i32, i32),
    pub free_bytes: u64,
    pub total_bytes: u64,
}

/// Name, compute capability and memory of device 0.
pub fn device_info() -> Result<DeviceInfo> {
    let mut name = [0 as c_char; DEVICE_NAME_LEN];
    let (mut major, mut minor, mut free, mut total) = (0, 0, 0, 0);
    // SAFETY: all out-pointers are valid; `name` has `DEVICE_NAME_LEN` bytes.
    let code = unsafe {
        crate::ffi::trt_cuda_device_info(
            0,
            name.as_mut_ptr(),
            name.len(),
            &mut major,
            &mut minor,
            &mut free,
            &mut total,
        )
    };
    if code != crate::TRT_OK {
        return Err(Error::Cuda(crate::last_error()));
    }
    // SAFETY: the shim NUL-terminates `name`.
    let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
    Ok(DeviceInfo { name, compute_capability: (major, minor), free_bytes: free, total_bytes: total })
}

/// A non-blocking CUDA stream.
pub struct Stream(NonNull<c_void>);

// SAFETY: CUDA streams can be used from any thread.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub fn new() -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: valid out-pointer.
        check(unsafe { cudaStreamCreateWithFlags(&mut raw, STREAM_NON_BLOCKING) })?;
        NonNull::new(raw).map(Self).ok_or_else(|| Error::Cuda("null stream".into()))
    }

    pub fn raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: valid stream.
        check(unsafe { cudaStreamSynchronize(self.raw()) })
    }

    /// Makes future work on this stream wait for `event`.
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        // SAFETY: valid stream and event.
        check(unsafe { cudaStreamWaitEvent(self.raw(), event.0.as_ptr(), 0) })
    }

    /// Captures the work `f` enqueues on this stream into a CUDA graph instead of running it.
    pub fn capture<F: FnOnce(&Stream) -> Result<()>>(&self, f: F) -> Result<Graph> {
        // SAFETY: valid stream; capture ends below even if `f` fails.
        check(unsafe { cudaStreamBeginCapture(self.raw(), CAPTURE_MODE_THREAD_LOCAL) })?;
        let body = f(self);
        let mut graph = null_mut();
        // SAFETY: capture was begun on this stream.
        let end = check(unsafe { cudaStreamEndCapture(self.raw(), &mut graph) });
        body?;
        end?;
        let mut exec = null_mut();
        // SAFETY: `graph` is a valid captured graph; it is destroyed after instantiation.
        let inst = check(unsafe { cudaGraphInstantiate(&mut exec, graph, 0) });
        // SAFETY: we own `graph`.
        unsafe { cudaGraphDestroy(graph) };
        inst?;
        NonNull::new(exec).map(Graph).ok_or_else(|| Error::Cuda("null graph".into()))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: we own the stream.
        unsafe { cudaStreamDestroy(self.raw()) };
    }
}

/// An instantiated CUDA graph.
pub struct Graph(NonNull<c_void>);

// SAFETY: graph executables can be launched from any thread (one launch at a time here).
unsafe impl Send for Graph {}

impl Graph {
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        // SAFETY: valid executable graph and stream.
        check(unsafe { cudaGraphLaunch(self.0.as_ptr(), stream.raw()) })
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: we own the executable graph.
        unsafe { cudaGraphExecDestroy(self.0.as_ptr()) };
    }
}

/// A CUDA event, for ordering streams and timing GPU work.
pub struct Event(NonNull<c_void>);

// SAFETY: CUDA events can be used from any thread.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn new() -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: valid out-pointer.
        check(unsafe { cudaEventCreate(&mut raw) })?;
        NonNull::new(raw).map(Self).ok_or_else(|| Error::Cuda("null event".into()))
    }

    pub fn record(&self, stream: &Stream) -> Result<()> {
        // SAFETY: valid event and stream.
        check(unsafe { cudaEventRecord(self.0.as_ptr(), stream.raw()) })
    }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: valid event.
        check(unsafe { cudaEventSynchronize(self.0.as_ptr()) })
    }

    /// Milliseconds between two recorded events.
    pub fn elapsed_ms(start: &Event, end: &Event) -> Result<f32> {
        let mut ms = 0.0;
        // SAFETY: both events are valid and recorded.
        check(unsafe { cudaEventElapsedTime(&mut ms, start.0.as_ptr(), end.0.as_ptr()) })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: we own the event.
        unsafe { cudaEventDestroy(self.0.as_ptr()) };
    }
}

/// Uninitialized device memory.
pub struct DeviceBuffer {
    ptr: NonNull<c_void>,
    bytes: usize,
}

// SAFETY: device pointers can be used from any thread.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: valid out-pointer; at least one byte so the pointer is non-null.
        check(unsafe { cudaMalloc(&mut raw, bytes.max(1)) })?;
        let ptr = NonNull::new(raw).ok_or_else(|| Error::Cuda("cudaMalloc returned null".into()))?;
        Ok(Self { ptr, bytes })
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// Asynchronous copy from pinned host memory into this buffer, starting at byte 0.
    pub fn copy_from_host(&self, src: &PinnedBuffer, bytes: usize, stream: &Stream) -> Result<()> {
        if bytes > self.bytes || bytes > src.len() {
            return Err(Error::InvalidArgument(format!("copy of {bytes} bytes overflows a buffer")));
        }
        // SAFETY: bounds checked above; both buffers outlive the copy because the caller synchronizes the
        // stream before dropping them.
        check(unsafe { cudaMemcpyAsync(self.as_ptr(), src.as_ptr(), bytes, MEMCPY_HOST_TO_DEVICE, stream.raw()) })
    }

    /// Asynchronous copy from this buffer into pinned host memory.
    pub fn copy_to_host(&self, dst: &mut PinnedBuffer, bytes: usize, stream: &Stream) -> Result<()> {
        if bytes > self.bytes || bytes > dst.len() {
            return Err(Error::InvalidArgument(format!("copy of {bytes} bytes overflows a buffer")));
        }
        // SAFETY: bounds checked above; see `copy_from_host`.
        check(unsafe { cudaMemcpyAsync(dst.as_mut_ptr(), self.as_ptr(), bytes, MEMCPY_DEVICE_TO_HOST, stream.raw()) })
    }

    /// Copies `data` (pageable host memory) to the start of this buffer after the work queued on `stream`,
    /// and waits for the copy.
    pub fn upload<T: Copy>(&self, data: &[T], stream: &Stream) -> Result<()> {
        let bytes = size_of_val(data);
        if bytes > self.bytes {
            return Err(Error::InvalidArgument(format!(
                "upload of {bytes} bytes overflows a {}-byte buffer",
                self.bytes
            )));
        }
        // SAFETY: bounds checked; `data` outlives the copy because we synchronize before returning.
        check(unsafe {
            cudaMemcpyAsync(self.as_ptr(), data.as_ptr().cast(), bytes, MEMCPY_HOST_TO_DEVICE, stream.raw())
        })?;
        stream.synchronize()
    }

    /// Copies the start of this buffer into `out` (pageable host memory) after the work queued on `stream`,
    /// and waits for the copy.
    pub fn download<T: Copy>(&self, out: &mut [T], stream: &Stream) -> Result<()> {
        let bytes = size_of_val(out);
        if bytes > self.bytes {
            return Err(Error::InvalidArgument(format!(
                "download of {bytes} bytes overflows a {}-byte buffer",
                self.bytes
            )));
        }
        // SAFETY: bounds checked; `out` outlives the copy because we synchronize before returning.
        check(unsafe {
            cudaMemcpyAsync(out.as_mut_ptr().cast(), self.as_ptr(), bytes, MEMCPY_DEVICE_TO_HOST, stream.raw())
        })?;
        stream.synchronize()
    }

    /// Asynchronously sets the first `bytes` bytes to zero.
    pub fn zero(&self, bytes: usize, stream: &Stream) -> Result<()> {
        if bytes > self.bytes {
            return Err(Error::InvalidArgument(format!("memset of {bytes} bytes overflows a buffer")));
        }
        // SAFETY: bounds checked above.
        check(unsafe { cudaMemsetAsync(self.as_ptr(), 0, bytes, stream.raw()) })
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        // SAFETY: we own the allocation.
        unsafe { cudaFree(self.as_ptr()) };
    }
}

/// Page-locked host memory, needed for truly asynchronous copies.
pub struct PinnedBuffer {
    ptr: NonNull<c_void>,
    bytes: usize,
}

// SAFETY: plain host memory owned by this value.
unsafe impl Send for PinnedBuffer {}

impl PinnedBuffer {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut raw = null_mut();
        // SAFETY: valid out-pointer.
        check(unsafe { cudaMallocHost(&mut raw, bytes.max(1)) })?;
        let ptr = NonNull::new(raw).ok_or_else(|| Error::Cuda("cudaMallocHost returned null".into()))?;
        Ok(Self { ptr, bytes })
    }

    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    /// The buffer as `f32`s. Only valid once pending copies into it have finished.
    pub fn as_f32(&self) -> &[f32] {
        // SAFETY: cudaMallocHost memory is suitably aligned for f32 and `bytes` long.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr().cast(), self.bytes / size_of::<f32>()) }
    }

    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        // SAFETY: see `as_f32`; `&mut self` gives exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr().cast(), self.bytes / size_of::<f32>()) }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        // SAFETY: we own the allocation.
        unsafe { cudaFreeHost(self.ptr.as_ptr()) };
    }
}

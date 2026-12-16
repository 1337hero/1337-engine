//! Thin HIP runtime bindings, device buffers and the kernel launch surface.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{size_of, size_of_val};
use std::ptr;

pub type Stream = *mut c_void;
pub type Event = *mut c_void;
type Graph = *mut c_void;
type GraphExec = *mut c_void;

const HOST_TO_DEVICE: c_int = 1;
const DEVICE_TO_HOST: c_int = 2;
const DEVICE_TO_DEVICE: c_int = 3;
const STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
const DEVICE_MALLOC_FINEGRAINED: u32 = 0x1;
const HOST_MALLOC_PORTABLE: u32 = 0x1;
const HOST_MALLOC_MAPPED: u32 = 0x2;
const HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;

pub const P2P_MAX_BLOCKS: usize = 1024;
pub const P2P_CHUNK_ELEMS: usize = P2P_MAX_BLOCKS * 32 * 4;
pub const P2P_DEFAULT_SPIN: i32 = 80_000_000;

unsafe extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> c_int;
    fn hipGetDevice(id: *mut c_int) -> c_int;
    fn hipSetDevice(id: c_int) -> c_int;
    fn hipDeviceCanAccessPeer(can_access: *mut c_int, dev: c_int, peer: c_int) -> c_int;
    fn hipDeviceEnablePeerAccess(peer: c_int, flags: u32) -> c_int;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn hipExtMallocWithFlags(ptr: *mut *mut c_void, size: usize, flags: u32) -> c_int;
    fn hipFree(ptr: *mut c_void) -> c_int;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> c_int;
    fn hipHostFree(ptr: *mut c_void) -> c_int;
    fn hipHostGetDevicePointer(
        dev_ptr: *mut *mut c_void,
        host_ptr: *mut c_void,
        flags: u32,
    ) -> c_int;
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: c_int,
        s: Stream,
    ) -> c_int;
    fn hipMemcpyPeerAsync(
        dst: *mut c_void,
        dst_dev: c_int,
        src: *const c_void,
        src_dev: c_int,
        size: usize,
        s: Stream,
    ) -> c_int;
    fn hipMemsetAsync(dst: *mut c_void, value: c_int, size: usize, s: Stream) -> c_int;
    fn hipStreamCreate(s: *mut Stream) -> c_int;
    fn hipStreamDestroy(s: Stream) -> c_int;
    fn hipStreamSynchronize(s: Stream) -> c_int;
    fn hipEventCreate(e: *mut Event) -> c_int;
    fn hipEventCreateWithFlags(e: *mut Event, flags: u32) -> c_int;
    fn hipEventDestroy(e: Event) -> c_int;
    fn hipEventRecord(e: Event, s: Stream) -> c_int;
    fn hipStreamWaitEvent(s: Stream, e: Event, flags: u32) -> c_int;
    fn hipEventSynchronize(e: Event) -> c_int;
    fn hipEventElapsedTime(ms: *mut f32, start: Event, stop: Event) -> c_int;
    fn hipStreamBeginCapture(s: Stream, mode: c_int) -> c_int;
    fn hipStreamEndCapture(s: Stream, graph: *mut Graph) -> c_int;
    fn hipGraphInstantiate(
        exec: *mut GraphExec,
        graph: Graph,
        err_node: *mut c_void,
        log_buf: *mut c_char,
        buf_size: usize,
    ) -> c_int;
    fn hipGraphLaunch(exec: GraphExec, s: Stream) -> c_int;
    fn hipGraphExecDestroy(exec: GraphExec) -> c_int;
    fn hipGraphDestroy(graph: Graph) -> c_int;
    fn hipGetErrorString(err: c_int) -> *const c_char;
}

fn hip_err_str(err: c_int) -> String {
    // SAFETY: `hipGetErrorString` always returns a valid static NUL-terminated C string.
    let msg = unsafe { CStr::from_ptr(hipGetErrorString(err)) };
    msg.to_string_lossy().into_owned()
}

fn ck(err: c_int) {
    if err != 0 {
        panic!("HIP error {err}: {}", hip_err_str(err));
    }
}

pub fn init() -> usize {
    let mut n = 0;
    // SAFETY: `n` is a valid aligned out-parameter for `hipGetDeviceCount`.
    unsafe { ck(hipGetDeviceCount(&mut n)) };
    usize::try_from(n).expect("HIP returned negative device count")
}

pub fn enable_peer_mesh(devs: &[usize]) -> Result<(), String> {
    if devs.len() <= 1 {
        return Ok(());
    }
    let ids: Vec<c_int> = devs
        .iter()
        .map(|&d| c_int::try_from(d).map_err(|_| format!("GPU device id {d} out of range")))
        .collect::<Result<_, _>>()?;

    for &a in &ids {
        // SAFETY: `a` was validated as a `c_int` device ordinal.
        unsafe { ck(hipSetDevice(a)) };
        for &b in &ids {
            if a == b {
                continue;
            }
            let mut can = 0;
            // SAFETY: `can` is a valid out-parameter for `hipDeviceCanAccessPeer`.
            let rc = unsafe { hipDeviceCanAccessPeer(&mut can, a, b) };
            if rc != 0 {
                return Err(format!(
                    "hipDeviceCanAccessPeer({a}, {b}) failed ({rc}): {}",
                    hip_err_str(rc)
                ));
            }
            if can == 0 {
                return Err(format!("GPU {a} cannot access peer GPU {b} over PCIe BAR1"));
            }
            // SAFETY: `a` is the active device and `can != 0` verified peer access to `b`.
            let rc = unsafe { hipDeviceEnablePeerAccess(b, 0) };
            if rc != 0 && rc != HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                return Err(format!(
                    "hipDeviceEnablePeerAccess({a} -> {b}) failed ({rc}): {}",
                    hip_err_str(rc)
                ));
            }
        }
    }
    Ok(())
}

pub fn p2p_scratch_len(tp: usize) -> usize {
    assert!((1..=3).contains(&tp), "unsupported TP rank count {tp}");
    2 * tp * P2P_CHUNK_ELEMS
}

pub fn p2p_flags_len(tp: usize) -> usize {
    assert!((1..=3).contains(&tp), "unsupported TP rank count {tp}");
    2 * tp * P2P_MAX_BLOCKS
}

pub fn set_device(id: usize) {
    unsafe { ck(hipSetDevice(id as c_int)) }
}

pub fn mem_info() -> (u64, u64) {
    let (mut free, mut total) = (0usize, 0usize);
    unsafe { ck(hipMemGetInfo(&mut free, &mut total)) };
    (free as u64, total as u64)
}

pub fn stream_create() -> Stream {
    let mut s = ptr::null_mut();
    unsafe { ck(hipStreamCreate(&mut s)) };
    s
}

/// Destroy a HIP stream created by [`stream_create`].
///
/// # Safety
/// `s` must be a live stream from [`stream_create`] with no subsequent submissions or destroys.
pub unsafe fn stream_destroy(s: Stream) {
    // SAFETY: caller guarantees `s` is a valid live stream and is not used after this call.
    unsafe { ck(hipStreamDestroy(s)) };
}

pub fn event_create() -> Event {
    let mut e = ptr::null_mut();
    unsafe { ck(hipEventCreate(&mut e)) };
    e
}

pub fn event_create_notiming() -> Event {
    const HIP_EVENT_DISABLE_TIMING: u32 = 0x2;
    let mut e = ptr::null_mut();
    unsafe { ck(hipEventCreateWithFlags(&mut e, HIP_EVENT_DISABLE_TIMING)) };
    e
}

pub fn event_destroy(e: Event) {
    unsafe { ck(hipEventDestroy(e)) };
}

pub fn event_record(e: Event, s: Stream) {
    unsafe { ck(hipEventRecord(e, s)) }
}

pub fn stream_wait_event(s: Stream, e: Event) {
    unsafe { ck(hipStreamWaitEvent(s, e, 0)) }
}

pub fn event_elapsed_ms(start: Event, stop: Event) -> f32 {
    let mut ms = 0.0f32;
    unsafe {
        ck(hipEventSynchronize(stop));
        ck(hipEventElapsedTime(&mut ms, start, stop));
    }
    ms
}

pub fn sync(s: Stream) {
    unsafe { ck(hipStreamSynchronize(s)) }
}

/// Owned instantiated HIP graph captured from a stream.
///
/// Replaying the graph executes the captured kernel sequence against the same
/// device pointers recorded during capture.
pub struct CapturedGraph {
    dev: c_int,
    exec: GraphExec,
}

impl CapturedGraph {
    /// Capture operations enqueued on `s` by `record` and instantiate an executable graph.
    ///
    /// # Safety
    /// Every device allocation referenced by `record` must remain valid for the lifetime of the
    /// returned `CapturedGraph` whenever [`CapturedGraph::launch`] is invoked. `s` must be idle
    /// and not already capturing.
    pub unsafe fn capture(s: Stream, record: impl FnOnce(Stream)) -> Self {
        let mut dev: c_int = 0;
        // SAFETY: `dev` is a valid out-pointer for `hipGetDevice`.
        unsafe { ck(hipGetDevice(&mut dev)) };
        // SAFETY: caller ensures `s` is a valid non-capturing stream on the current device.
        unsafe { ck(hipStreamBeginCapture(s, STREAM_CAPTURE_MODE_THREAD_LOCAL)) };
        record(s);
        let mut graph: Graph = ptr::null_mut();
        // SAFETY: `s` is currently capturing; `graph` is a valid out-pointer.
        unsafe { ck(hipStreamEndCapture(s, &mut graph)) };
        let mut exec: GraphExec = ptr::null_mut();
        // SAFETY: `graph` was returned by `hipStreamEndCapture`; null error/log pointers are valid.
        unsafe {
            ck(hipGraphInstantiate(
                &mut exec,
                graph,
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            ));
            ck(hipGraphDestroy(graph));
        }
        Self { dev, exec }
    }

    /// Launch the captured graph on `s`.
    ///
    /// # Safety
    /// All device buffers referenced during capture must still be live and properly ordered on `s`.
    pub unsafe fn launch(&self, s: Stream) {
        // SAFETY: `self.exec` is a live `hipGraphExec_t`; caller maintains buffer lifetimes.
        unsafe { ck(hipGraphLaunch(self.exec, s)) };
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        // SAFETY: `self.dev` is the capturing device and `self.exec` is destroyed once on drop.
        unsafe {
            ck(hipSetDevice(self.dev));
            ck(hipGraphExecDestroy(self.exec));
        }
    }
}

mod scalar {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for i8 {}
    impl Sealed for u16 {}
    impl Sealed for i32 {}
    impl Sealed for u32 {}
    impl Sealed for i64 {}
    impl Sealed for u64 {}
    impl Sealed for f32 {}
}

/// Kernel scalar types with no ownership and no invalid bit patterns.
pub trait DeviceScalar: scalar::Sealed + Copy {}
impl DeviceScalar for u8 {}
impl DeviceScalar for i8 {}
impl DeviceScalar for u16 {}
impl DeviceScalar for i32 {}
impl DeviceScalar for u32 {}
impl DeviceScalar for i64 {}
impl DeviceScalar for u64 {}
impl DeviceScalar for f32 {}

/// Owned device memory on whichever device was current when it was allocated.
pub struct DevBuf<T> {
    ptr: *mut T,
    len: usize,
}

impl<T> DevBuf<T> {
    pub fn new(len: usize) -> Self {
        let mut p = ptr::null_mut();
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("allocation overflow");
        unsafe { ck(hipMalloc(&mut p, bytes.max(1))) };
        Self {
            ptr: p.cast::<T>(),
            len,
        }
    }

    pub fn zeroed(len: usize, s: Stream) -> Self {
        let b = Self::new(len);
        b.zero(s);
        b
    }

    pub fn from_slice(data: &[T], s: Stream) -> Self
    where
        T: DeviceScalar,
    {
        let b = Self::new(data.len());
        // SAFETY: b was just allocated for data.len() elements; sync completes before data drops.
        unsafe { b.upload(data, s) };
        sync(s);
        b
    }

    pub fn ptr(&self) -> *mut T {
        self.ptr
    }

    pub fn zero(&self, s: Stream) {
        let bytes = self.len * size_of::<T>();
        if bytes > 0 {
            unsafe { ck(hipMemsetAsync(self.ptr as *mut c_void, 0, bytes, s)) }
        }
    }

    /// # Safety
    /// The stream must belong to this buffer's device and order conflicting device accesses.
    /// Both allocations must remain live and `data` must stay unmodified until completion.
    pub unsafe fn upload(&self, data: &[T], s: Stream)
    where
        T: DeviceScalar,
    {
        assert!(data.len() <= self.len, "upload exceeds device allocation");
        // SAFETY: bounds are checked above; caller guarantees lifetime and stream ordering.
        unsafe {
            ck(hipMemcpyAsync(
                self.ptr as *mut c_void,
                data.as_ptr() as *const c_void,
                size_of_val(data),
                HOST_TO_DEVICE,
                s,
            ))
        }
    }

    /// # Safety
    /// The source must be initialized and the stream must belong to its device. Both allocations
    /// must remain live, and `out` must not be accessed, until the stream completes the copy.
    pub unsafe fn download(&self, out: &mut [T], s: Stream)
    where
        T: DeviceScalar,
    {
        assert!(out.len() <= self.len, "download exceeds device allocation");
        // SAFETY: bounds are checked above; caller guarantees initialization and exclusive access.
        unsafe {
            ck(hipMemcpyAsync(
                out.as_mut_ptr() as *mut c_void,
                self.ptr as *const c_void,
                size_of_val(out),
                DEVICE_TO_HOST,
                s,
            ))
        }
    }
}

impl<T> Drop for DevBuf<T> {
    fn drop(&mut self) {
        unsafe { hipFree(self.ptr as *mut c_void) };
    }
}

/// Same-device copy of `n` elements, queued on `s`.
///
/// # Safety
/// Both ranges must lie inside live allocations on the stream's device.
pub unsafe fn copy_d2d<T>(dst: *mut T, src: *const T, n: usize, s: Stream) {
    unsafe {
        ck(hipMemcpyAsync(
            dst as *mut c_void,
            src as *const c_void,
            n * size_of::<T>(),
            DEVICE_TO_DEVICE,
            s,
        ))
    }
}

/// Copy `dst.len()` elements from a device pointer into `dst`, queued on `s`.
///
/// # Safety
/// `src` must cover `dst.len()` initialized elements on `s`'s device, and both ranges must
/// remain valid until `s` completes.
pub unsafe fn download_ptr<T: DeviceScalar>(dst: &mut [T], src: *const T, s: Stream) {
    unsafe {
        ck(hipMemcpyAsync(
            dst.as_mut_ptr() as *mut c_void,
            src as *const c_void,
            size_of_val(dst),
            DEVICE_TO_HOST,
            s,
        ))
    }
}

/// Copy `n` elements from one card's buffer to another's, queued on `s`.
///
/// # Safety
/// Both ranges must lie inside live allocations of the named devices.
pub unsafe fn copy_peer<T>(
    dst: *mut T,
    dst_dev: usize,
    src: *const T,
    src_dev: usize,
    n: usize,
    s: Stream,
) {
    unsafe {
        ck(hipMemcpyPeerAsync(
            dst as *mut c_void,
            dst_dev as c_int,
            src as *const c_void,
            src_dev as c_int,
            n * size_of::<T>(),
            s,
        ))
    }
}

pub struct FinegrainedBuf<T: DeviceScalar> {
    ptr: *mut T,
    len: usize,
}

impl<T: DeviceScalar> FinegrainedBuf<T> {
    /// Allocate fine-grained BAR1-accessible memory on the active device and zero it before
    /// returning so peer GPUs may immediately write into `ptr()` without racing the zero-fill.
    pub fn zeroed(len: usize, s: Stream) -> Self {
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("FinegrainedBuf byte size overflow");
        let mut p = ptr::null_mut();
        // SAFETY: `p` is a valid out-pointer and `bytes.max(1)` allocates a non-zero buffer.
        unsafe {
            ck(hipExtMallocWithFlags(
                &mut p,
                bytes.max(1),
                DEVICE_MALLOC_FINEGRAINED,
            ))
        };
        if bytes > 0 {
            // SAFETY: `p` covers `bytes` allocated fine-grained device memory on the active device.
            unsafe { ck(hipMemsetAsync(p, 0, bytes, s)) };
            sync(s);
        }
        Self {
            ptr: p.cast::<T>(),
            len,
        }
    }

    pub fn ptr(&self) -> *mut T {
        self.ptr
    }

    pub fn zero(&self, s: Stream) {
        let bytes = self.len * size_of::<T>();
        if bytes > 0 {
            // SAFETY: `self.ptr` covers `bytes` of fine-grained memory live for `self`'s lifetime.
            unsafe { ck(hipMemsetAsync(self.ptr.cast::<c_void>(), 0, bytes, s)) };
        }
    }
}

impl<T: DeviceScalar> Drop for FinegrainedBuf<T> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated by `hipExtMallocWithFlags` and is freed once on drop.
        unsafe { ck(hipFree(self.ptr.cast::<c_void>())) };
    }
}

/// Raw host-to-device copy, queued on `s`.
///
/// # Safety
/// Both pointers must cover `bytes` valid memory until `s` completes.
#[allow(dead_code)]
pub unsafe fn upload_raw(dst: *mut u8, src: *const u8, bytes: usize, s: Stream) {
    unsafe {
        ck(hipMemcpyAsync(
            dst as *mut c_void,
            src as *const c_void,
            bytes,
            HOST_TO_DEVICE,
            s,
        ))
    }
}

/// Raw device-to-host copy, queued on `s`.
///
/// # Safety
/// Both pointers must cover `bytes` valid memory until `s` completes.
pub struct HostMappedBuf<T: DeviceScalar> {
    ptr: *mut T,
}

impl<T: DeviceScalar> HostMappedBuf<T> {
    pub fn from_slice(src: &[T]) -> Result<Self, String> {
        let len = src.len();
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or("HostMappedBuf byte size overflow")?;
        if bytes == 0 {
            return Ok(Self {
                ptr: ptr::null_mut(),
            });
        }
        let mut raw = ptr::null_mut();
        // SAFETY: raw is a valid out-pointer; flags request portable device-mapped pinned host memory.
        let rc =
            unsafe { hipHostMalloc(&mut raw, bytes, HOST_MALLOC_PORTABLE | HOST_MALLOC_MAPPED) };
        if rc != 0 {
            return Err(format!("hipHostMalloc({bytes}) failed with rc={rc}"));
        }
        let ptr = raw as *mut T;
        // SAFETY: ptr is freshly allocated for `len` elements of `T: Copy` and non-overlapping with `src`.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), ptr, len) };
        Ok(Self { ptr })
    }

    pub fn dev_ptr(&self) -> Result<*const T, String> {
        if self.ptr.is_null() {
            return Ok(ptr::null());
        }
        let mut dp = ptr::null_mut();
        // SAFETY: self.ptr was allocated by hipHostMalloc with HOST_MALLOC_MAPPED and remains live.
        let rc = unsafe { hipHostGetDevicePointer(&mut dp, self.ptr as *mut c_void, 0) };
        if rc != 0 {
            return Err(format!("hipHostGetDevicePointer failed with rc={rc}"));
        }
        Ok(dp as *const T)
    }
}

impl<T: DeviceScalar> Drop for HostMappedBuf<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: self.ptr came from hipHostMalloc and is freed once in Drop.
            let _ = unsafe { hipHostFree(self.ptr as *mut c_void) };
        }
    }
}

// SAFETY: HostMappedBuf owns an immutable pinned host allocation created with
// hipHostMallocPortable | hipHostMallocMapped; sharing read-only device pointers across
// ranks/threads never mutates the underlying memory.
unsafe impl<T: DeviceScalar> Send for HostMappedBuf<T> {}
unsafe impl<T: DeviceScalar> Sync for HostMappedBuf<T> {}

// SAFETY: DevBuf owns one exclusive device allocation. HIP device memory belongs to the
// device's primary context, not to the host thread that allocated it, so moving the
// allocation between host threads keeps exactly one owner and no aliasing. It is only
// `Send`, not `Sync`: sharing requires external ordering. Callers must still
// `set_device` on the receiving thread before touching the buffer.
unsafe impl<T: DeviceScalar> Send for DevBuf<T> {}

#[allow(dead_code)]
pub unsafe fn download_raw(dst: *mut u8, src: *const u8, bytes: usize, s: Stream) {
    unsafe {
        ck(hipMemcpyAsync(
            dst as *mut c_void,
            src as *const c_void,
            bytes,
            DEVICE_TO_HOST,
            s,
        ))
    }
}

mod kernels;

#[cfg(test)]
mod tests;

pub use kernels::*;

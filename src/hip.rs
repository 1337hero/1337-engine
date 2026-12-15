//! Thin HIP runtime bindings and the C ABI of `kernels/fitq.cpp`.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{size_of, size_of_val};
use std::ptr;

pub type Stream = *mut c_void;
pub type Event = *mut c_void;

const HOST_TO_DEVICE: c_int = 1;
const DEVICE_TO_HOST: c_int = 2;
const DEVICE_TO_DEVICE: c_int = 3;

unsafe extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> c_int;
    fn hipSetDevice(id: c_int) -> c_int;
    fn hipDeviceEnablePeerAccess(peer: c_int, flags: u32) -> c_int;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> c_int;
    fn hipFree(ptr: *mut c_void) -> c_int;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> c_int;
    fn hipHostFree(ptr: *mut c_void) -> c_int;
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
    fn hipStreamSynchronize(s: Stream) -> c_int;
    fn hipEventCreate(e: *mut Event) -> c_int;
    fn hipEventDestroy(e: Event) -> c_int;
    fn hipEventRecord(e: Event, s: Stream) -> c_int;
    fn hipEventSynchronize(e: Event) -> c_int;
    fn hipEventElapsedTime(ms: *mut f32, start: Event, stop: Event) -> c_int;
    fn hipGetErrorString(err: c_int) -> *const c_char;

    // FITQ v1 RDNA4 kernels (kernels/fitq.cpp)
    pub fn fk_had_quant(
        s: Stream,
        x: *const f32,
        sign_bits: *const u32,
        k: i32,
        rot_in: i32,
        b: i32,
        xq: *mut i8,
        xd: *mut f32,
        xtot: *mut f32,
        xs: i32,
    );
    pub fn fk_had_out128(
        s: Stream,
        y: *mut f32,
        out_signs: *const u32,
        rows: i32,
        b: i32,
        y_stride: i32,
    );
    #[allow(dead_code)]
    pub fn fk_plain8(
        s: Stream,
        u8_w: *const u8,
        s_row: *const u16,
        xq: *const i8,
        xd: *const f32,
        xs: i32,
        b_off: i32,
        y: *mut f32,
        rows: i64,
        cols: i32,
        n: i32,
        y_stride: i32,
    );
    pub fn fk_plain8_tiled(
        s: Stream,
        u8_tiled: *const u8,
        s_row: *const u16,
        xq: *const i8,
        xd: *const f32,
        xs: i32,
        b_off: i32,
        y: *mut f32,
        rows: i64,
        cols: i32,
        n: i32,
        y_stride: i32,
    );
    pub fn fk_plain8_sdot4(
        s: Stream,
        u8_w: *const u8,
        s_row: *const u16,
        xq: *const i8,
        xd: *const f32,
        xs: i32,
        y: *mut f32,
        m: i32,
        k: i32,
        b: i32,
        y_stride: i32,
    );
    pub fn fk_packed(
        s: Stream,
        is_t6: i32,
        streams: *const u32,
        s_row: *const u16,
        unit: f32,
        xq: *const i8,
        xd: *const f32,
        xtot: *const f32,
        xs: i32,
        b_off: i32,
        y: *mut f32,
        rows: i64,
        cols: i32,
        n: i32,
        y_stride: i32,
    );
    pub fn fk_moe_pairs(
        s: Stream,
        all_streams: *const u32,
        exp_word_off: *const i64,
        exp_is_t6: *const u8,
        all_srow: *const u16,
        exp_units: *const f32,
        rows: i32,
        cols: i32,
        n_pairs: i32,
        tok_idx: *const i32,
        exp_ids: *const i32,
        xq: *const i8,
        xd: *const f32,
        xtot: *const f32,
        xs: i32,
        y: *mut f32,
    );
    pub fn fk_moe_group(
        s: Stream,
        tok_idx: *const i32,
        exp_ids: *const i32,
        n_pairs: i32,
        n_groups: *mut i32,
        grp_exp: *mut i32,
        grp_cnt: *mut i32,
        grp_pairs: *mut i32,
        grp_toks: *mut i32,
    );
    pub fn fk_moe_grouped(
        s: Stream,
        all_streams: *const u32,
        exp_word_off: *const i64,
        exp_is_t6: *const u8,
        all_srow: *const u16,
        exp_units: *const f32,
        rows: i32,
        cols: i32,
        max_groups: i32,
        n_groups: *const i32,
        grp_exp: *const i32,
        grp_cnt: *const i32,
        grp_pairs: *const i32,
        grp_toks: *const i32,
        xq: *const i8,
        xd: *const f32,
        xtot: *const f32,
        xs: i32,
        y: *mut f32,
    );
    pub fn fk_embed_int8row(
        s: Stream,
        u8_w: *const u8,
        scale: *const u16,
        tokens: *const i32,
        h4: *mut f32,
        d: i32,
        b: i32,
    );
    pub fn fk_bf16_gemm(
        s: Stream,
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        m: i32,
        k: i32,
        b: i32,
        y_stride: i32,
    );
    pub fn fk_hc_norm(
        s: Stream,
        x: *const f32,
        w: *const u16,
        normed: *mut f32,
        scaled: *mut f32,
        b: i32,
        eps: f32,
    );
    pub fn fk_silu_inplace(s: Stream, x: *mut f32, n: i32);
    pub fn fk_add_inplace(s: Stream, dst: *mut f32, src: *const f32, n: i32);
    pub fn fk_hc_mix_combine(
        s: Stream,
        mix_logits: *const f32,
        normed: *const f32,
        mixed: *mut f32,
        b: i32,
    );
    pub fn fk_hc_norm_quant_inject(
        s: Stream,
        x: *const f32,
        hc_norm_w: *const u16,
        w_inject: *const u16,
        sign_in: *const u32,
        normed: *mut f32,
        inj_out: *mut f32,
        xq: *mut i8,
        xd: *mut f32,
        xtot: *mut f32,
        xs: i32,
        b: i32,
    );
    pub fn fk_hc_lora_act_quant(
        s: Stream,
        lora_in: *const f32,
        down_out_signs: *const u32,
        up_in_signs: *const u32,
        xq: *mut i8,
        xd: *mut f32,
        xtot: *mut f32,
        xs: i32,
        b: i32,
    );
    pub fn fk_hc_up_combine(
        s: Stream,
        u8_w: *const u8,
        s_row: *const u16,
        out_signs: *const u32,
        xq: *const i8,
        xd: *const f32,
        xs: i32,
        normed: *const f32,
        mixed: *mut f32,
        b: i32,
    );
    pub fn fk_xchg(
        s: Stream,
        own: *const f32,
        host_out: *mut f32,
        my_flags: *mut i64,
        host_in: *const f32,
        peer_flags: *const i64,
        peer: *mut f32,
        n: i32,
        seq: i64,
        err: *mut i32,
    );
    pub fn fk_xchg_hc_inject(
        s: Stream,
        own: *const f32,
        host_out: *mut f32,
        my_flags: *mut i64,
        host_in: *const f32,
        peer_flags: *const i64,
        hidden: *mut f32,
        inj_logits: *const f32,
        n: i32,
        seq: i64,
        err: *mut i32,
    );
    pub fn fk_argmax(s: Stream, logits: *const f32, n: i64, stride: i64, b: i32, out: *mut i32);
    pub fn fk_ple_gather_t4(
        s: Stream,
        shard_streams: *const *const u32,
        shard_scales: *const *const u16,
        row_ids: *const i64,
        out: *mut f32,
        shard_base: i32,
        n_local_shards: i32,
        shard_rows: i32,
        unit: f32,
        b: i32,
    );
    pub fn fk_ple_gate(
        s: Stream,
        key_raw: *const f32,
        val: *const f32,
        hidden: *const f32,
        n_key: *const u16,
        n_qry: *const u16,
        n_conv: *const u16,
        gated_val: *mut f32,
        gv_norm: *mut f32,
        b: i32,
        eps: f32,
    );
    pub fn fk_ple_conv_add(
        s: Stream,
        gated_val: *const f32,
        gv_norm: *const f32,
        conv_w: *const u16,
        conv_state: *mut f32,
        hidden: *mut f32,
        b: i32,
        state_pos: i32,
        commit: i32,
    );
    pub fn fk_gdn_conv(
        s: Stream,
        qkv_in: *const f32,
        conv_w: *const u16,
        conv_state: *mut f32,
        qkv_out: *mut f32,
        conv_dim: i32,
        in_stride: i32,
        b: i32,
        state_pos: i32,
        commit: i32,
    );
    pub fn fk_gdn_step(
        s: Stream,
        state: *mut f32,
        snap_states: *mut f32,
        qkv: *const f32,
        z: *const f32,
        a_in: *const f32,
        b_in: *const f32,
        a_log: *const u16,
        dt_bias: *const u16,
        norm_w: *const u16,
        out: *mut f32,
        hk: i32,
        hv: i32,
        z_stride: i32,
        ab_stride: i32,
        b: i32,
        eps: f32,
        commit: i32,
    );
    pub fn fk_commit_conv_ring(
        s: Stream,
        ring: *mut f32,
        src: *const f32,
        dim: i32,
        src_stride: i32,
        ring_len: i32,
        pos0: i32,
        n_accept: i32,
    );
    pub fn fk_qsa_prep(
        s: Stream,
        qg_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_nw: *const u16,
        k_nw: *const u16,
        q_out: *mut f32,
        kc: *mut u16,
        vc: *mut u16,
        hq: i32,
        hkv: i32,
        kv_stride: i32,
        pos0: i32,
        b: i32,
        eps: f32,
        commit: i32,
    );
    pub fn fk_qsa_attn(
        s: Stream,
        q_in: *const f32,
        qg_in: *const f32,
        kc: *const u16,
        vc: *const u16,
        out: *mut f32,
        hq: i32,
        hkv: i32,
        pos0: i32,
        b: i32,
    );
    pub fn fk_qsa_idx_qk(
        s: Stream,
        qk_in: *const f32,
        q_nw: *const u16,
        q_out: *mut f32,
        k_out: *mut f32,
        pos0: i32,
        b: i32,
    );
    pub fn fk_qsa_idx_finalize(
        s: Stream,
        k_raw: *const f32,
        k_nw: *const u16,
        tail: *mut f32,
        tail_steps: *mut f32,
        kc_out: *mut u16,
        pos0: i32,
        b: i32,
        commit: i32,
    );
    pub fn fk_qsa_idx_score(
        s: Stream,
        idx_q: *const f32,
        kc: *const u16,
        scores: *mut f32,
        pos0: i32,
        b: i32,
        stride: i32,
    );
    pub fn fk_qsa_idx_topk(
        s: Stream,
        scores: *const f32,
        sel: *mut i32,
        sel_n: *mut i32,
        pos0: i32,
        b: i32,
        stride: i32,
    );
    #[expect(
        clippy::too_many_arguments,
        reason = "C FFI binding to HIP split-K sparse attention kernel"
    )]
    pub fn fk_qsa_attn_sparse(
        s: Stream,
        q_in: *const f32,
        sel: *const i32,
        sel_n: *const i32,
        kc: *const u16,
        vc: *const u16,
        pm: *mut f32,
        pl: *mut f32,
        pacc: *mut f32,
        hq: i32,
        hkv: i32,
        pos0: i32,
        b: i32,
    );
    pub fn fk_qsa_attn_merge(
        s: Stream,
        pm: *const f32,
        pl: *const f32,
        pacc: *const f32,
        qg_in: *const f32,
        out: *mut f32,
        hq: i32,
        b: i32,
    );
    pub fn fk_moe_route(
        s: Stream,
        logits: *const f32,
        tok_idx: *mut i32,
        exp_ids: *mut i32,
        exp_weights: *mut f32,
        b: i32,
    );
    pub fn fk_moe_swiglu_had_quant(
        s: Stream,
        gu_y: *const f32,
        gu_out_signs: *const u32,
        down_in_signs: *const u32,
        exp_ids: *const i32,
        xq: *mut i8,
        xd: *mut f32,
        xtot: *mut f32,
        xs: i32,
        n_pairs: i32,
    );
    pub fn fk_moe_down_unrot_reduce(
        s: Stream,
        down_y: *const f32,
        down_out_signs: *const u32,
        exp_ids: *const i32,
        exp_weights: *const f32,
        mlp_out: *mut f32,
        b: i32,
    );
    pub fn fk_shared_swiglu(s: Stream, gate: *const f32, up: *const f32, act: *mut f32, n: i32);
    pub fn fk_shared_gate_up_swiglu(
        s: Stream,
        w_gate: *const u16,
        w_up: *const u16,
        w_gsc: *const u16,
        x: *const f32,
        act: *mut f32,
        gsc_out: *mut f32,
        sh_local: i32,
        k: i32,
        b: i32,
    );
    pub fn fk_shared_down_add(
        s: Stream,
        w: *const u16,
        act: *const f32,
        gsc: *const f32,
        own_out: *mut f32,
        m: i32,
        k: i32,
        b: i32,
    );
    pub fn fk_df2_cat5(s: Stream, taps: *const f32, tap_stride_rows: i32, out: *mut f32, m: i32);
    pub fn fk_df2_rms(
        s: Stream,
        x: *const f32,
        gain: *const u16,
        out: *mut f32,
        d: i32,
        rows: i32,
        eps: f32,
    );
    pub fn fk_df2_hnr(
        s: Stream,
        x: *mut f32,
        ld: i32,
        gain: *const u16,
        rows: i32,
        heads: i32,
        pos0: i32,
        eps: f32,
    );
    pub fn fk_df2_ring_write(s: Stream, src: *const f32, ring: *mut u16, rows: i32, pos0: i32);
    pub fn fk_df2_embed_block(
        s: Stream,
        u8_w: *const u8,
        scale: *const u16,
        anchor_id: i32,
        mask_id: i32,
        out: *mut f32,
    );
    pub fn fk_df2_conv(
        s: Stream,
        x: *const f32,
        cf: *const f32,
        base: *const u16,
        side: i32,
        out: *mut f32,
        acc: i32,
    );
    pub fn fk_df2_attn(
        s: Stream,
        q: *const f32,
        kr: *const u16,
        vr: *const u16,
        bk: *const f32,
        bv: *const f32,
        o: *mut f32,
        pos0: i32,
    );
    pub fn fk_df2_top16(
        s: Stream,
        logits: *const f32,
        rows: i32,
        n: i32,
        vocab0: i32,
        part_i: *mut i32,
        part_v: *mut f32,
        cand_out: *mut i32,
        unary_out: *mut f32,
    );
    pub fn fk_df2_selector_score(
        s: Stream,
        pred_cb: *const u16,
        succ_cb: *const u16,
        cand: *const i32,
        unary: *const f32,
        hidden: *const f32,
        anchor_id: i32,
        scores: *mut f32,
    );
    pub fn fk_df2_walk(s: Stream, scores: *const f32, cand: *const i32, draft_ids: *mut i32);
}

fn ck(err: c_int) {
    if err != 0 {
        let msg = unsafe { CStr::from_ptr(hipGetErrorString(err)) };
        panic!("HIP error {err}: {}", msg.to_string_lossy());
    }
}

pub fn init() -> usize {
    let mut n = 0;
    unsafe { ck(hipGetDeviceCount(&mut n)) };
    let n = n as usize;
    for a in 0..n {
        set_device(a);
        for b in 0..n {
            if a != b {
                unsafe {
                    let _ = hipDeviceEnablePeerAccess(b as c_int, 0);
                }
            }
        }
    }
    n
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

pub fn event_create() -> Event {
    let mut e = ptr::null_mut();
    unsafe { ck(hipEventCreate(&mut e)) };
    e
}

pub fn event_destroy(e: Event) {
    unsafe { ck(hipEventDestroy(e)) };
}

pub fn event_record(e: Event, s: Stream) {
    unsafe { ck(hipEventRecord(e, s)) }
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

/// Page-locked host memory.
pub struct Pinned {
    ptr: *mut u8,
}

/// hipHostMallocCoherent: kernels on every card see each other's writes to this memory.
const HOST_COHERENT: u32 = 0x4000_0000;

impl Pinned {
    /// Zeroed coherent memory that kernels on all cards may read and write directly.
    pub fn shared(len: usize) -> Self {
        let mut p = ptr::null_mut();
        unsafe {
            ck(hipHostMalloc(&mut p, len.max(1), HOST_COHERENT));
            ptr::write_bytes(p.cast::<u8>(), 0, len);
        }
        Self { ptr: p as *mut u8 }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { hipHostFree(self.ptr as *mut c_void) };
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

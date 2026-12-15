//! Thin HIP runtime bindings and the C ABI of `kernels/fitq.cpp`.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{size_of, size_of_val};
use std::ptr;

pub type Stream = *mut c_void;
pub type Event = *mut c_void;

const HOST_TO_DEVICE: c_int = 1;
const DEVICE_TO_HOST: c_int = 2;
const DEVICE_TO_DEVICE: c_int = 3;
const DEVICE_MALLOC_FINEGRAINED: u32 = 0x1;
const HOST_MALLOC_PORTABLE: u32 = 0x1;
const HOST_MALLOC_MAPPED: u32 = 0x2;
const HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;

pub const P2P_MAX_BLOCKS: usize = 256;
pub const P2P_CHUNK_ELEMS: usize = P2P_MAX_BLOCKS * 32 * 4;
pub const P2P_DEFAULT_SPIN: i32 = 80_000_000;

unsafe extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> c_int;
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
        n_local_experts: i32,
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
        out: *mut f32,
        d: i32,
        b: i32,
        n_streams: i32,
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
        h: i32,
        b: i32,
        eps: f32,
    );
    pub fn fk_rmsnorm(
        s: Stream,
        x: *const f32,
        w: *const u16,
        out: *mut f32,
        h: i32,
        b: i32,
        eps: f32,
        zero_centered: i32,
    );
    pub fn fk_swiglu_split(s: Stream, gu: *const f32, out: *mut f32, inter: i32, b: i32);
    pub fn fk_silu_inplace(s: Stream, x: *mut f32, n: i32);
    pub fn fk_hc_mix_combine(
        s: Stream,
        mix_logits: *const f32,
        normed: *const f32,
        mixed: *mut f32,
        h: i32,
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
        h: i32,
        rot_in: i32,
        b: i32,
        eps: f32,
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
        hc_rank: i32,
        down_rot_out: i32,
        up_rot_in: i32,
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
        h: i32,
        hc_rank: i32,
        b: i32,
    );
    pub fn fk_p2p_allreduce(
        s: Stream,
        own_in: *const f32,
        residual_in: *const f32,
        out: *mut f32,
        my_scratch: *mut f32,
        my_flags: *mut u64,
        seq_ctrs: *mut u32,
        peer0_scratch: *mut f32,
        peer0_flags: *mut u64,
        peer1_scratch: *mut f32,
        peer1_flags: *mut u64,
        n_elems: i32,
        my_rank: i32,
        tp: i32,
        spin_limit: i32,
        err: *mut i32,
    );
    pub fn fk_p2p_allreduce_hc_inject(
        s: Stream,
        own_in: *const f32,
        hidden: *mut f32,
        inj_logits: *const f32,
        my_scratch: *mut f32,
        my_flags: *mut u64,
        seq_ctrs: *mut u32,
        peer0_scratch: *mut f32,
        peer0_flags: *mut u64,
        peer1_scratch: *mut f32,
        peer1_flags: *mut u64,
        b: i32,
        hidden_dim: i32,
        my_rank: i32,
        tp: i32,
        spin_limit: i32,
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
        ple_heads: i32,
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
        h: i32,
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
        hc_dim: i32,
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
        gate_is_silu: i32,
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
        rotary_dim: i32,
        rope_theta: f32,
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
        q_head_start: i32,
        kv_head_start: i32,
        kv_group_size: i32,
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
        q_head_start: i32,
        kv_head_start: i32,
        kv_group_size: i32,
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
        n_experts: i32,
        top_k: i32,
        expert_start: i32,
        expert_end: i32,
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
        inter_local: i32,
        down_rot_in: i32,
    );
    pub fn fk_moe_down_unrot_reduce(
        s: Stream,
        down_y: *const f32,
        down_out_signs: *const u32,
        exp_ids: *const i32,
        exp_weights: *const f32,
        mlp_out: *mut f32,
        hidden: i32,
        top_k: i32,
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

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pattern(rank: usize, iter: usize, idx: usize) -> f32 {
        let seed = ((rank as u32 + 1).wrapping_mul(0x9e37_79b9))
            ^ ((iter as u32 + 1).wrapping_mul(0x85eb_ca6b))
            ^ ((idx as u32).wrapping_mul(0xc2b2_ae35));
        let norm = (seed & 0xFFFF) as f32 / 32768.0 - 1.0;
        norm * (1.0 + 0.125 * rank as f32)
    }

    fn verify_p2p_tp(devs: &[usize]) {
        let tp = devs.len();
        enable_peer_mesh(devs).expect("enable_peer_mesh");

        const MAX_B: usize = 64;
        const MAX_H: usize = 2560;
        const MAX_ELEMS: usize = MAX_B * MAX_H;

        struct TestRank {
            dev: usize,
            s: Stream,
            own: DevBuf<f32>,
            residual: DevBuf<f32>,
            out: DevBuf<f32>,
            hidden: DevBuf<f32>,
            inj: DevBuf<f32>,
            scratch: FinegrainedBuf<f32>,
            flags: FinegrainedBuf<u64>,
            seq_ctrs: DevBuf<u32>,
            err: DevBuf<i32>,
            peer_scratch: [*mut f32; 2],
            peer_flags: [*mut u64; 2],
        }

        let mut ranks = Vec::with_capacity(tp);
        for &dev in devs {
            set_device(dev);
            let s = stream_create();
            let tr = TestRank {
                dev,
                s,
                own: DevBuf::zeroed(MAX_ELEMS, s),
                residual: DevBuf::zeroed(MAX_ELEMS, s),
                out: DevBuf::zeroed(MAX_ELEMS, s),
                hidden: DevBuf::zeroed(4 * MAX_ELEMS, s),
                inj: DevBuf::zeroed(MAX_B * 4, s),
                scratch: FinegrainedBuf::zeroed(p2p_scratch_len(tp), s),
                flags: FinegrainedBuf::zeroed(p2p_flags_len(tp), s),
                seq_ctrs: DevBuf::zeroed(P2P_MAX_BLOCKS, s),
                err: DevBuf::zeroed(1, s),
                peer_scratch: [ptr::null_mut(); 2],
                peer_flags: [ptr::null_mut(); 2],
            };
            sync(s);
            ranks.push(tr);
        }

        let scr_ptrs: Vec<*mut f32> = ranks.iter().map(|r| r.scratch.ptr()).collect();
        let flg_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.flags.ptr()).collect();
        for (i, r) in ranks.iter_mut().enumerate() {
            let mut slot = 0;
            for peer in 0..tp {
                if peer != i {
                    r.peer_scratch[slot] = scr_ptrs[peer];
                    r.peer_flags[slot] = flg_ptrs[peer];
                    slot += 1;
                }
            }
        }

        let shapes: [(usize, usize, u8); 4] =
            [(1, 2048, 0), (8, 2048, 1), (64, 2560, 2), (1, 2560, 1)];

        for iter in 0..64usize {
            let (b, h, mode) = shapes[iter % shapes.len()];
            let n = b * h;
            let host_own: Vec<Vec<f32>> = (0..tp)
                .map(|rank| (0..n).map(|idx| test_pattern(rank, iter, idx)).collect())
                .collect();
            let host_res: Vec<f32> = (0..n).map(|idx| test_pattern(7, iter, idx)).collect();
            let host_h4: Vec<f32> = (0..4 * n).map(|idx| test_pattern(9, iter, idx)).collect();
            let host_inj: Vec<f32> = (0..b * 4)
                .map(|idx| -0.75 + 0.35 * (idx % 7) as f32)
                .collect();

            let check_iter = !(4..60).contains(&iter);
            if check_iter {
                for (i, r) in ranks.iter().enumerate() {
                    set_device(r.dev);
                    // SAFETY: host slices stay alive until `sync(r.s)` below.
                    unsafe {
                        r.own.upload(&host_own[i], r.s);
                        if mode == 2 {
                            r.residual.upload(&host_res, r.s);
                        } else if mode == 1 {
                            r.hidden.upload(&host_h4, r.s);
                            r.inj.upload(&host_inj, r.s);
                        }
                    }
                }
            }

            let tp_i32 = i32::try_from(tp).unwrap();
            let n_i32 = i32::try_from(n).unwrap();
            let b_i32 = i32::try_from(b).unwrap();
            let h_i32 = i32::try_from(h).unwrap();
            for (i, r) in ranks.iter().enumerate() {
                let rank_i32 = i32::try_from(i).unwrap();
                set_device(r.dev);
                // SAFETY: peer BAR1 scratch/flag pointers are valid for `ranks`' lifetime and
                // `enable_peer_mesh` verified peer access across `devs`.
                unsafe {
                    match mode {
                        0 => fk_p2p_allreduce(
                            r.s,
                            r.own.ptr(),
                            ptr::null(),
                            r.own.ptr(),
                            r.scratch.ptr(),
                            r.flags.ptr(),
                            r.seq_ctrs.ptr(),
                            r.peer_scratch[0],
                            r.peer_flags[0],
                            r.peer_scratch[1],
                            r.peer_flags[1],
                            n_i32,
                            rank_i32,
                            tp_i32,
                            P2P_DEFAULT_SPIN,
                            r.err.ptr(),
                        ),
                        1 => fk_p2p_allreduce_hc_inject(
                            r.s,
                            r.own.ptr(),
                            r.hidden.ptr(),
                            r.inj.ptr(),
                            r.scratch.ptr(),
                            r.flags.ptr(),
                            r.seq_ctrs.ptr(),
                            r.peer_scratch[0],
                            r.peer_flags[0],
                            r.peer_scratch[1],
                            r.peer_flags[1],
                            b_i32,
                            h_i32,
                            rank_i32,
                            tp_i32,
                            P2P_DEFAULT_SPIN,
                            r.err.ptr(),
                        ),
                        _ => fk_p2p_allreduce(
                            r.s,
                            r.own.ptr(),
                            r.residual.ptr(),
                            r.out.ptr(),
                            r.scratch.ptr(),
                            r.flags.ptr(),
                            r.seq_ctrs.ptr(),
                            r.peer_scratch[0],
                            r.peer_flags[0],
                            r.peer_scratch[1],
                            r.peer_flags[1],
                            n_i32,
                            rank_i32,
                            tp_i32,
                            P2P_DEFAULT_SPIN,
                            r.err.ptr(),
                        ),
                    }
                }
            }

            if check_iter {
                let mut rank_results: Vec<Vec<u32>> = Vec::with_capacity(tp);
                for r in &ranks {
                    set_device(r.dev);
                    let mut err = [0i32; 1];
                    let out_len = if mode == 1 { 4 * n } else { n };
                    let mut buf = vec![0.0f32; out_len];
                    // SAFETY: `err` and `buf` stay alive until `sync(r.s)`.
                    unsafe {
                        r.err.download(&mut err, r.s);
                        match mode {
                            0 => r.own.download(&mut buf, r.s),
                            1 => r.hidden.download(&mut buf, r.s),
                            _ => r.out.download(&mut buf, r.s),
                        }
                    }
                    sync(r.s);
                    assert_eq!(
                        err[0], 0,
                        "TP={tp} iter={iter} dev={} reported P2P error",
                        r.dev
                    );
                    rank_results.push(buf.into_iter().map(f32::to_bits).collect());
                }

                for rank in 1..tp {
                    assert_eq!(
                        rank_results[rank], rank_results[0],
                        "TP={tp} iter={iter} mode={mode}: rank {rank} diverged from rank 0"
                    );
                }

                let mut expected = Vec::with_capacity(rank_results[0].len());
                if mode == 1 {
                    expected.extend_from_slice(&host_h4);
                    for row in 0..b {
                        for s in 0..4 {
                            let w = 2.0f32 / (1.0f32 + (-host_inj[row * 4 + s]).exp());
                            for d in 0..h {
                                let idx = row * h + d;
                                let mut sum = host_own[0][idx];
                                for own in &host_own[1..] {
                                    sum += own[idx];
                                }
                                expected[row * 4 * h + s * h + d] += sum * w;
                            }
                        }
                    }
                    for (idx, (&got_bits, &exp)) in
                        rank_results[0].iter().zip(expected.iter()).enumerate()
                    {
                        let got = f32::from_bits(got_bits);
                        assert!(
                            (got - exp).abs() <= 1e-5,
                            "TP={tp} iter={iter} hc_inject idx={idx}: got {got}, exp {exp}"
                        );
                    }
                } else {
                    for idx in 0..n {
                        let mut sum = host_own[0][idx];
                        for own in &host_own[1..] {
                            sum += own[idx];
                        }
                        if mode == 2 {
                            sum += host_res[idx];
                        }
                        assert_eq!(
                            rank_results[0][idx],
                            sum.to_bits(),
                            "TP={tp} iter={iter} mode={mode} idx={idx}: bit mismatch"
                        );
                    }
                }
            }
        }

        for r in &ranks {
            set_device(r.dev);
            let mut err = [0i32; 1];
            // SAFETY: `err` remains live until `sync(r.s)`.
            unsafe { r.err.download(&mut err, r.s) };
            sync(r.s);
            assert_eq!(
                err[0], 0,
                "TP={tp} final err flag non-zero on dev={}",
                r.dev
            );
        }

        let streams: Vec<(usize, Stream)> = ranks.iter().map(|r| (r.dev, r.s)).collect();
        drop(ranks);
        for (dev, s) in streams {
            set_device(dev);
            // SAFETY: all rank streams were synced above and `ranks` buffers are already dropped.
            unsafe { stream_destroy(s) };
        }
    }

    #[test]
    fn p2p_allreduce_tp1_tp2_tp3_bit_exact() {
        let n_dev = init();
        if n_dev == 0 {
            return;
        }
        verify_p2p_tp(&[0]);
        if n_dev >= 2 {
            verify_p2p_tp(&[0, 1]);
        }
        if n_dev >= 3 {
            verify_p2p_tp(&[0, 1, 2]);
        }
    }

    #[test]
    fn p2p_allreduce_timeout_sets_error_flag() {
        let n_dev = init();
        if n_dev == 0 {
            return;
        }
        set_device(0);
        let s = stream_create();
        {
            let max_elems = 2048usize;
            let own = DevBuf::<f32>::zeroed(max_elems, s);
            let out = DevBuf::<f32>::zeroed(max_elems, s);
            let my_scratch = FinegrainedBuf::<f32>::zeroed(p2p_scratch_len(2), s);
            let my_flags = FinegrainedBuf::<u64>::zeroed(p2p_flags_len(2), s);
            let peer_scratch = FinegrainedBuf::<f32>::zeroed(p2p_scratch_len(2), s);
            let peer_flags = FinegrainedBuf::<u64>::zeroed(p2p_flags_len(2), s);
            let seq_ctrs = DevBuf::<u32>::zeroed(P2P_MAX_BLOCKS, s);
            let err = DevBuf::<i32>::zeroed(1, s);
            sync(s);

            // SAFETY: all allocations live on device 0 until `sync(s)` below; peer never signals.
            unsafe {
                fk_p2p_allreduce(
                    s,
                    own.ptr(),
                    ptr::null(),
                    out.ptr(),
                    my_scratch.ptr(),
                    my_flags.ptr(),
                    seq_ctrs.ptr(),
                    peer_scratch.ptr(),
                    peer_flags.ptr(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    i32::try_from(max_elems).unwrap(),
                    0,
                    2,
                    500,
                    err.ptr(),
                );
            }

            let mut got_err = [0i32; 1];
            // SAFETY: `got_err` remains live until `sync(s)`.
            unsafe { err.download(&mut got_err, s) };
            sync(s);
            assert_eq!(
                got_err[0], 1,
                "missing peer should trigger timeout error flag"
            );

            peer_flags.zero(s);
            my_flags.zero(s);
            seq_ctrs.zero(s);
            err.zero(s);
            // SAFETY: `got_err` remains live until `sync(s)`.
            unsafe { err.download(&mut got_err, s) };
            sync(s);
            assert_eq!(got_err[0], 0, "error flag should clear after reset");
        }
        // SAFETY: `s` was synced above and all device allocations using it have dropped.
        unsafe { stream_destroy(s) };
    }

    fn f32_to_bf16(v: f32) -> u16 {
        (v.to_bits() >> 16) as u16
    }

    fn bf16_to_f32(u: u16) -> f32 {
        f32::from_bits((u as u32) << 16)
    }

    #[test]
    fn unpinned_kernels_match_cpu_reference() {
        let n_dev = init();
        if n_dev == 0 {
            return;
        }
        set_device(0);
        let s = stream_create();
        {
            // 1. fk_rmsnorm (H=5120, zero-centered and plain)
            let h = 5120usize;
            let b = 2usize;
            let eps = 1e-6f32;
            let hx: Vec<f32> = (0..b * h).map(|i| test_pattern(0, 1, i)).collect();
            let hw: Vec<u16> = (0..h)
                .map(|i| f32_to_bf16(test_pattern(1, 2, i) * 0.5))
                .collect();
            let dx = DevBuf::from_slice(&hx, s);
            let dw = DevBuf::from_slice(&hw, s);
            let dout = DevBuf::<f32>::new(b * h);
            for zc in [0i32, 1] {
                // SAFETY: device buffers match (b, h) dimensions on device 0 until `sync(s)`.
                unsafe {
                    fk_rmsnorm(
                        s,
                        dx.ptr(),
                        dw.ptr(),
                        dout.ptr(),
                        h as i32,
                        b as i32,
                        eps,
                        zc,
                    )
                };
                let mut got = vec![0.0f32; b * h];
                // SAFETY: `got` stays live until `sync(s)`.
                unsafe { dout.download(&mut got, s) };
                sync(s);
                let bias = if zc != 0 { 1.0f32 } else { 0.0f32 };
                for row in 0..b {
                    let slice = &hx[row * h..(row + 1) * h];
                    let ms = slice.iter().map(|v| v * v).sum::<f32>() / h as f32;
                    let rs = 1.0f32 / (ms + eps).sqrt();
                    for i in 0..h {
                        let exp = slice[i] * rs * (bias + bf16_to_f32(hw[i]));
                        assert!(
                            (got[row * h + i] - exp).abs() < 1e-4,
                            "rmsnorm zc={zc} row={row} i={i}: got {} exp {exp}",
                            got[row * h + i]
                        );
                    }
                }
            }

            // 2. fk_swiglu_split (inter=5888, B=2)
            let inter = 5888usize;
            let hgu: Vec<f32> = (0..b * 2 * inter).map(|i| test_pattern(2, 3, i)).collect();
            let dgu = DevBuf::from_slice(&hgu, s);
            let dact = DevBuf::<f32>::new(b * inter);
            // SAFETY: dgu is [b, 2*inter], dact is [b, inter] on device 0.
            unsafe { fk_swiglu_split(s, dgu.ptr(), dact.ptr(), inter as i32, b as i32) };
            let mut got_act = vec![0.0f32; b * inter];
            // SAFETY: `got_act` stays live until `sync(s)`.
            unsafe { dact.download(&mut got_act, s) };
            sync(s);
            for row in 0..b {
                for i in 0..inter {
                    let g = hgu[row * 2 * inter + i];
                    let u = hgu[row * 2 * inter + inter + i];
                    let exp = (g / (1.0 + (-g).exp())) * u;
                    assert!((got_act[row * inter + i] - exp).abs() < 1e-5);
                }
            }

            // 3. fk_moe_route (512 experts, top-10, OwnedExperts [171..342))
            let n_exp = 512usize;
            let top_k = 10usize;
            let hlog: Vec<f32> = (0..b * n_exp)
                .map(|i| test_pattern(0, 7, i) * 3.0)
                .collect();
            let dlog = DevBuf::from_slice(&hlog, s);
            let dtok = DevBuf::<i32>::new(b * top_k);
            let dids = DevBuf::<i32>::new(b * top_k);
            let dwts = DevBuf::<f32>::new(b * top_k);
            // SAFETY: output buffers hold b * top_k elements on device 0.
            unsafe {
                fk_moe_route(
                    s,
                    dlog.ptr(),
                    dtok.ptr(),
                    dids.ptr(),
                    dwts.ptr(),
                    b as i32,
                    n_exp as i32,
                    top_k as i32,
                    171,
                    342,
                );
            }
            let mut got_ids = vec![0i32; b * top_k];
            let mut got_wts = vec![0.0f32; b * top_k];
            // SAFETY: host vecs stay live until `sync(s)`.
            unsafe {
                dids.download(&mut got_ids, s);
                dwts.download(&mut got_wts, s);
            }
            sync(s);
            for row in 0..b {
                let slice = &hlog[row * n_exp..(row + 1) * n_exp];
                let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = slice.iter().map(|&v| (v - mx).exp()).collect();
                let sm: f32 = exps.iter().sum();
                let mut probs: Vec<(f32, usize)> =
                    exps.iter().enumerate().map(|(i, &e)| (e / sm, i)).collect();
                probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                let wsum: f32 = probs[..top_k].iter().map(|p| p.0).sum();
                for k in 0..top_k {
                    let (p, gid) = probs[k];
                    if (171..342).contains(&gid) {
                        assert_eq!(got_ids[row * top_k + k], (gid - 171) as i32);
                        assert!((got_wts[row * top_k + k] - p / wsum).abs() < 1e-5);
                    } else {
                        assert_eq!(got_ids[row * top_k + k], -1);
                        assert_eq!(got_wts[row * top_k + k], 0.0);
                    }
                }
            }

            // 4. fk_hc_norm_quant_inject general path (H=2560, rot_in=128)
            let hf = 2560usize;
            let hc_dim = 4 * hf;
            let h_in: Vec<f32> = (0..hc_dim).map(|i| test_pattern(1, 5, i)).collect();
            let h_nw: Vec<u16> = (0..hc_dim)
                .map(|i| f32_to_bf16(0.1 * test_pattern(0, 2, i)))
                .collect();
            let h_wi: Vec<u16> = (0..4 * hc_dim)
                .map(|i| f32_to_bf16(0.05 * test_pattern(2, 4, i)))
                .collect();
            let dh = DevBuf::from_slice(&h_in, s);
            let dnw = DevBuf::from_slice(&h_nw, s);
            let dwi = DevBuf::from_slice(&h_wi, s);
            let dnormed = DevBuf::<f32>::new(hc_dim);
            let dinj = DevBuf::<f32>::new(4);
            let dxq = DevBuf::<i8>::new(hc_dim);
            let dxd = DevBuf::<f32>::new(hc_dim / 32);
            let dxtot = DevBuf::<f32>::new(1);
            // SAFETY: all HC buffers are sized for H=2560, B=1, xs=1 on device 0.
            unsafe {
                fk_hc_norm_quant_inject(
                    s,
                    dh.ptr(),
                    dnw.ptr(),
                    dwi.ptr(),
                    ptr::null(),
                    dnormed.ptr(),
                    dinj.ptr(),
                    dxq.ptr(),
                    dxd.ptr(),
                    dxtot.ptr(),
                    1,
                    hf as i32,
                    128,
                    1,
                    eps,
                );
            }
            let mut got_normed = vec![0.0f32; hc_dim];
            let mut got_inj = vec![0.0f32; 4];
            // SAFETY: host vecs stay live until `sync(s)`.
            unsafe {
                dnormed.download(&mut got_normed, s);
                dinj.download(&mut got_inj, s);
            }
            sync(s);
            let mut ref_normed = vec![0.0f32; hc_dim];
            for st in 0..4 {
                let off = st * hf;
                let ms = h_in[off..off + hf].iter().map(|v| v * v).sum::<f32>() / hf as f32;
                let rs = 1.0 / (ms + eps).sqrt();
                for i in 0..hf {
                    ref_normed[off + i] = h_in[off + i] * rs * (1.0 + bf16_to_f32(h_nw[off + i]));
                    assert!((got_normed[off + i] - ref_normed[off + i]).abs() < 1e-4);
                }
            }
            for st in 0..4 {
                let exp_inj: f32 = (0..hc_dim)
                    .map(|g| ref_normed[g] * 0.25 * bf16_to_f32(h_wi[st * hc_dim + g]))
                    .sum();
                assert!((got_inj[st] - exp_inj).abs() < 2e-3);
            }

            // 5. fk_gdn_step (v_per_k=3: hk=6, hv=18) with both sigmoid and silu gates
            let hk = 6usize;
            let hv = 18usize;
            let conv_dim = (2 * hk + hv) * 128;
            let z_stride = hv * 128;
            let ab_stride = 2 * hv;
            let qkv_h: Vec<f32> = (0..conv_dim).map(|i| 0.1 * test_pattern(0, 9, i)).collect();
            let z_h: Vec<f32> = (0..z_stride).map(|i| test_pattern(1, 9, i)).collect();
            let ab_h: Vec<f32> = (0..ab_stride)
                .map(|i| 0.2 * test_pattern(2, 9, i))
                .collect();
            let alog_h = vec![f32_to_bf16(-1.0); hv];
            let dtb_h = vec![f32_to_bf16(0.0); hv];
            let gnw_h = vec![f32_to_bf16(1.0); 128];
            let dqkv = DevBuf::from_slice(&qkv_h, s);
            let dz = DevBuf::from_slice(&z_h, s);
            let dab = DevBuf::from_slice(&ab_h, s);
            let dalog = DevBuf::from_slice(&alog_h, s);
            let ddtb = DevBuf::from_slice(&dtb_h, s);
            let dgnw = DevBuf::from_slice(&gnw_h, s);
            let dstate = DevBuf::<f32>::zeroed(hv * 128 * 128, s);
            let gout_sig = DevBuf::<f32>::new(hv * 128);
            let gout_silu = DevBuf::<f32>::new(hv * 128);
            // SAFETY: all GDN buffers match hk=6, hv=18, B=1 on device 0; commit=0 leaves state zeroed.
            unsafe {
                fk_gdn_step(
                    s,
                    dstate.ptr(),
                    ptr::null_mut(),
                    dqkv.ptr(),
                    dz.ptr(),
                    dab.ptr(),
                    dab.ptr().add(hv),
                    dalog.ptr(),
                    ddtb.ptr(),
                    dgnw.ptr(),
                    gout_sig.ptr(),
                    hk as i32,
                    hv as i32,
                    z_stride as i32,
                    ab_stride as i32,
                    1,
                    eps,
                    0,
                    0,
                );
                fk_gdn_step(
                    s,
                    dstate.ptr(),
                    ptr::null_mut(),
                    dqkv.ptr(),
                    dz.ptr(),
                    dab.ptr(),
                    dab.ptr().add(hv),
                    dalog.ptr(),
                    ddtb.ptr(),
                    dgnw.ptr(),
                    gout_silu.ptr(),
                    hk as i32,
                    hv as i32,
                    z_stride as i32,
                    ab_stride as i32,
                    1,
                    eps,
                    0,
                    1,
                );
            }
            let mut o_sig = vec![0.0f32; hv * 128];
            let mut o_silu = vec![0.0f32; hv * 128];
            // SAFETY: host vecs stay live until `sync(s)`.
            unsafe {
                gout_sig.download(&mut o_sig, s);
                gout_silu.download(&mut o_silu, s);
            }
            sync(s);
            // silu(z) = z * sigmoid(z), so o_silu[i] == z_h[i] * o_sig[i] for every element!
            for i in 0..hv * 128 {
                assert!(
                    (o_silu[i] - z_h[i] * o_sig[i]).abs() < 1e-4,
                    "gdn silu vs sigmoid mismatch at {i}: {} vs {}",
                    o_silu[i],
                    z_h[i] * o_sig[i]
                );
            }
        }
        // SAFETY: `s` was synced above and all device allocations using it have dropped.
        unsafe { stream_destroy(s) };
    }
}

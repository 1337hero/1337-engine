//! Thin HIP runtime bindings and the C ABI of `kernels/kernels.cpp`.
//!
//! Everything here is asynchronous on a stream unless the name says otherwise. Device memory is
//! addressed by raw pointers because kernels on one card are handed buffers of many shapes; the
//! `DevBuf` wrapper only owns the allocation and remembers its length.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::marker::PhantomData;

pub type Stream = *mut c_void;
pub type Event = *mut c_void;

const HOST_TO_DEVICE: c_int = 1;
const DEVICE_TO_HOST: c_int = 2;
const DEVICE_TO_DEVICE: c_int = 3;

pub const MAX_GROUPS: usize = 4;
pub const BMAX: usize = 16;
pub const HEAD_TOPH: usize = 16;
pub const HEAD_MAX_TILES: usize = 256 * 64;
/// Decode attention segment length in cache slots, and floats per segment partial (see kernels.cpp).
pub const ATTN_SEG_SLOTS: usize = 16 * 16;
pub const ATTN_PART: usize = 16 * 256 + 32 * 4;
/// Prefill attention sweeps the cache in stretches of this many slots: K and V of one stretch
/// (2 KiB per slot per rank at TP2) stay inside the card's cache while every row tile uses them.
pub const ATTN_SWEEP_SLOTS: usize = 2048;

/// Mirrors `PkGroups` in kernels.cpp.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Groups {
    pub n: i32,
    pub start: [i32; MAX_GROUPS],
    pub len: [i32; MAX_GROUPS],
    pub slot: [i32; MAX_GROUPS],
    pub cur: [i32; MAX_GROUPS],
    pub hist_off: [i32; MAX_GROUPS],
    pub nacc: [i32; MAX_GROUPS],
    pub commit: [i32; MAX_GROUPS],
    pub pos0: [i32; MAX_GROUPS],
    pub kv_dir: [i32; MAX_GROUPS],
    pub kv_base: [i64; MAX_GROUPS],
}

/// Mirrors `PkColRanges`: column selection in 32-element blocks.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct ColRanges {
    pub n: i32,
    pub start: [i32; 4],
    pub len: [i32; 4],
}

#[link(name = "amdhip64")]
unsafe extern "C" {
    fn hipInit(flags: u32) -> c_int;
    fn hipGetDeviceCount(n: *mut c_int) -> c_int;
    fn hipSetDevice(dev: c_int) -> c_int;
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
    fn hipMemsetAsync(dst: *mut c_void, value: c_int, size: usize, s: Stream) -> c_int;
    fn hipMemcpyPeerAsync(
        dst: *mut c_void,
        dst_dev: c_int,
        src: *const c_void,
        src_dev: c_int,
        size: usize,
        s: Stream,
    ) -> c_int;
    fn hipStreamCreate(s: *mut Stream) -> c_int;
    fn hipStreamSynchronize(s: Stream) -> c_int;
    fn hipEventCreate(e: *mut Event) -> c_int;
    fn hipEventDestroy(e: Event) -> c_int;
    fn hipEventRecord(e: Event, s: Stream) -> c_int;
    fn hipEventSynchronize(e: Event) -> c_int;
    fn hipEventElapsedTime(ms: *mut f32, start: Event, stop: Event) -> c_int;
    fn hipStreamWaitEvent(s: Stream, e: Event, flags: u32) -> c_int;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn hipGetErrorString(e: c_int) -> *const c_char;
}

unsafe extern "C" {
    pub fn pk_wave_size(s: Stream, out: *mut i32);
    pub fn pk_unpack_q8(
        s: Stream,
        raw: *const u8,
        qs: *mut i8,
        d: *mut u16,
        n_rows: i64,
        nb_src: i32,
        nb_dst: i32,
        dst_row0: i64,
        cr: *const ColRanges,
    );
    pub fn pk_embed(
        s: Stream,
        qs: *const i8,
        d: *const u16,
        tokens: *const i32,
        h: *mut f32,
        dim: i32,
        b: i32,
    );
    pub fn pk_norm_quant(
        s: Stream,
        h: *mut f32,
        p0: *const f32,
        p1: *const f32,
        w: *const f32,
        eps: f32,
        dim: i32,
        b: i32,
        xq: *mut i8,
        xd: *mut f32,
        xs: i32,
        e_off: i32,
        xf: *mut f32,
    );
    pub fn pk_gemm(
        s: Stream,
        w: *const i8,
        wd: *const u16,
        xq: *const i8,
        xd: *const f32,
        xs: i32,
        b_off: i32,
        y: *mut f32,
        rows: i64,
        cols: i32,
        b: i32,
        y_stride: i32,
    );
    pub fn pk_ffn_act(s: Stream, y: *const f32, f: i32, b: i32, xq: *mut i8, xd: *mut f32, xs: i32);
    pub fn pk_gdn_conv(
        s: Stream,
        yin: *const f32,
        nin: i32,
        mix: *mut f32,
        qkv: *mut f32,
        r: i32,
        conv_w: *const f32,
        dt_bias: *const f32,
        ssm_a: *const f32,
        hk: i32,
        hv: i32,
        eps: f32,
        mix_s: *mut f32,
        qkv_s: *mut f32,
        b: i32,
        g: *const Groups,
    );
    pub fn pk_gdn_step(
        s: Stream,
        state: *mut f32,
        qkv: *const f32,
        r: i32,
        yin: *const f32,
        nin: i32,
        norm_w: *const f32,
        hk: i32,
        hv: i32,
        eps: f32,
        xq: *mut i8,
        xd: *mut f32,
        xs: i32,
        qkv_s: *const f32,
        g: *const Groups,
    );
    pub fn pk_attn_prep(
        s: Stream,
        yin: *const f32,
        nin: i32,
        hq: i32,
        hkv: i32,
        u0: i32,
        kv_off: i32,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        eps: f32,
        theta_scale: f32,
        n_rot: i32,
        qr: *mut u16,
        kc: *mut u16,
        vc: *mut u16,
        b: i32,
        g: *const Groups,
    );
    pub fn pk_attn(
        s: Stream,
        qr: *const u16,
        yin: *const f32,
        nin: i32,
        hq: i32,
        hkv: i32,
        kc: *const u16,
        vc: *const u16,
        seg_tiles: i32,
        part: *mut f32,
        tiles: i32,
        segs: i32,
        xq: *mut i8,
        xd: *mut f32,
        xs: i32,
        b: i32,
        g: *const Groups,
    );
    pub fn pk_attn_swept(
        s: Stream,
        qr: *const u16,
        yin: *const f32,
        nin: i32,
        hq: i32,
        hkv: i32,
        kc: *const u16,
        vc: *const u16,
        seg_tiles: i32,
        seg_first: i32,
        seg_last: i32,
        part: *mut f32,
        tiles: i32,
        xq: *mut i8,
        xd: *mut f32,
        xs: i32,
        b: i32,
        g: *const Groups,
    );
    pub fn pk_xchg(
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
    pub fn pk_pick(
        s: Stream,
        own: *const i32,
        peer: *const i32,
        own_v0: i32,
        peer_v0: i32,
        tokens: *mut i32,
        hist: *mut i32,
        b: i32,
    );
    pub fn pk_argmax(s: Stream, logits: *const f32, n: i64, stride: i64, b: i32, out: *mut i32);
    pub fn pk_pack_head2(
        s: Stream,
        qs: *const i8,
        d: *const u16,
        w2: *mut u32,
        d2: *mut u16,
        rows: i64,
        cols: i32,
    );
    pub fn pk_head_screen(
        s: Stream,
        w2: *const u32,
        d2: *const u16,
        w: *const i8,
        wd: *const u16,
        xq: *const i8,
        xd: *const f32,
        xs: i32,
        b_off: i32,
        rows: i64,
        cols: i32,
        n: i32,
        verify_exact: i32,
        tile_val: *mut f32,
        tile_idx: *mut i32,
        hot_tiles: *mut i32,
        cand_val: *mut f32,
        cand_idx: *mut i32,
        out: *mut i32,
    );
    pub fn pk_quant_rows(
        s: Stream,
        xf: *const f32,
        d: i32,
        b: i32,
        xq: *mut i8,
        xd: *mut f32,
        xs: i32,
    );
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub fn fk_embed_int8row(
        s: Stream,
        u8_w: *const u8,
        scale: *const u16,
        tokens: *const i32,
        h4: *mut f32,
        d: i32,
        b: i32,
    );
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub fn fk_hc_norm(
        s: Stream,
        x: *const f32,
        w: *const u16,
        normed: *mut f32,
        scaled: *mut f32,
        b: i32,
        eps: f32,
    );
    #[allow(dead_code)]
    pub fn fk_silu_inplace(s: Stream, x: *mut f32, n: i32);
    #[allow(dead_code)]
    pub fn fk_add_inplace(s: Stream, dst: *mut f32, src: *const f32, n: i32);
    #[allow(dead_code)]
    pub fn fk_hc_mix_combine(
        s: Stream,
        mix_logits: *const f32,
        normed: *const f32,
        mixed: *mut f32,
        b: i32,
    );
    #[allow(dead_code)]
    pub fn fk_hc_inject(
        s: Stream,
        hidden: *mut f32,
        own: *const f32,
        peer: *const f32,
        inj_logits: *const f32,
        b: i32,
    );
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub fn fk_moe_route(
        s: Stream,
        logits: *const f32,
        tok_idx: *mut i32,
        exp_ids: *mut i32,
        exp_weights: *mut f32,
        b: i32,
    );
    #[allow(dead_code)]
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
    #[allow(dead_code)]
    pub fn fk_moe_down_unrot_reduce(
        s: Stream,
        down_y: *const f32,
        down_out_signs: *const u32,
        exp_ids: *const i32,
        exp_weights: *const f32,
        mlp_out: *mut f32,
        b: i32,
    );
    #[allow(dead_code)]
    pub fn fk_shared_swiglu(s: Stream, gate: *const f32, up: *const f32, act: *mut f32, n: i32);
    #[allow(dead_code)]
    pub fn fk_shared_gate_add(
        s: Stream,
        mlp_out: *mut f32,
        shared_out: *const f32,
        gate_scalar: *const f32,
        d: i32,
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
}

#[track_caller]
fn ck(e: c_int) {
    if e != 0 {
        let msg = unsafe { CStr::from_ptr(hipGetErrorString(e)) }
            .to_string_lossy()
            .into_owned();
        panic!("HIP error {e}: {msg}");
    }
}

pub fn init() -> usize {
    let mut n = 0;
    unsafe {
        ck(hipInit(0));
        ck(hipGetDeviceCount(&mut n));
    }
    n as usize
}

pub fn set_device(dev: usize) {
    unsafe { ck(hipSetDevice(dev as c_int)) }
}

pub fn stream_create() -> Stream {
    let mut s = std::ptr::null_mut();
    unsafe { ck(hipStreamCreate(&mut s)) };
    s
}

pub fn event_create() -> Event {
    let mut e = std::ptr::null_mut();
    unsafe { ck(hipEventCreate(&mut e)) };
    e
}

pub fn event_destroy(e: Event) {
    unsafe { ck(hipEventDestroy(e)) };
}

/// Mark the current tail of stream s for another stream to wait on.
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

/// Make everything queued on `s` from now on wait for the point `e` marks (on any stream).
pub fn stream_wait_event(s: Stream, e: Event) {
    unsafe { ck(hipStreamWaitEvent(s, e, 0)) }
}

pub fn sync(s: Stream) {
    unsafe { ck(hipStreamSynchronize(s)) }
}

/// (free, total) bytes on the current device.
pub fn mem_info() -> (usize, usize) {
    let (mut f, mut t) = (0, 0);
    unsafe { ck(hipMemGetInfo(&mut f, &mut t)) };
    (f, t)
}

/// Device allocation of `len` elements of `T` on the device current at construction.
pub struct DevBuf<T> {
    ptr: *mut T,
    len: usize,
    _t: PhantomData<T>,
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

impl<T> DevBuf<T> {
    pub fn new(len: usize) -> Self {
        let mut p = std::ptr::null_mut();
        let bytes = len
            .checked_mul(size_of::<T>())
            .expect("device allocation size overflow");
        // SAFETY: HIP writes the allocation address into p, which is a live local.
        unsafe { ck(hipMalloc(&mut p, bytes.max(16))) };
        Self {
            ptr: p as *mut T,
            len,
            _t: PhantomData,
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
        // SAFETY: data and b remain live and untouched through sync below.
        unsafe { b.upload(data, s) };
        sync(s);
        b
    }

    pub fn ptr(&self) -> *mut T {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn zero(&self, s: Stream) {
        unsafe {
            ck(hipMemsetAsync(
                self.ptr as *mut c_void,
                0,
                self.len * size_of::<T>(),
                s,
            ))
        }
    }

    /// Queue a host-to-device copy without waiting.
    ///
    /// # Safety
    /// The stream must belong to this allocation's device. Both allocations must remain live,
    /// and the source must remain unmodified, until the stream completes the copy. Order any
    /// conflicting device accesses before or after the copy on the stream.
    pub unsafe fn upload(&self, data: &[T], s: Stream)
    where
        T: DeviceScalar,
    {
        assert!(data.len() <= self.len, "upload exceeds device allocation");
        // SAFETY: bounds are checked above; the caller guarantees lifetime and stream ordering.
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

    /// Queue a device-to-host copy without waiting.
    ///
    /// # Safety
    /// The source must be initialized and the stream must belong to its device. Both allocations
    /// must remain live, and out must not be accessed, until the stream completes the copy.
    /// Order conflicting device accesses on the stream; DeviceScalar admits every bit pattern.
    pub unsafe fn download(&self, out: &mut [T], s: Stream)
    where
        T: DeviceScalar,
    {
        assert!(out.len() <= self.len, "download exceeds device allocation");
        // SAFETY: bounds are checked above; the caller guarantees initialization and exclusive access.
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

pub unsafe fn copy_d2d<T>(dst: *mut T, src: *const T, n: usize, s: Stream) {
    unsafe {
        ck(hipMemcpyAsync(
            dst as *mut c_void,
            src as *const c_void,
            n * size_of::<T>(),
            3, // hipMemcpyDeviceToDevice
            s,
        ))
    }
}

pub unsafe fn download_ptr<T>(dst: &mut [T], src: *const T, s: Stream) {
    unsafe {
        ck(hipMemcpyAsync(
            dst.as_mut_ptr() as *mut c_void,
            src as *const c_void,
            std::mem::size_of_val(dst),
            2, // hipMemcpyDeviceToHost
            s,
        ))
    }
}

/// Copy `n` elements from one card's buffer to another's, queued on `s` (the source's stream).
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

/// Page-locked host staging memory.
pub struct Pinned {
    ptr: *mut u8,
    len: usize,
}

/// hipHostMallocCoherent: kernels on every card see each other's writes to this memory.
const HOST_COHERENT: u32 = 0x4000_0000;

impl Pinned {
    pub fn new(len: usize) -> Self {
        let mut p = std::ptr::null_mut();
        // SAFETY: HIP initializes p; zero the bytes before exposing a Rust slice.
        unsafe {
            ck(hipHostMalloc(&mut p, len.max(1), 0));
            std::ptr::write_bytes(p.cast::<u8>(), 0, len);
        }
        Self {
            ptr: p as *mut u8,
            len,
        }
    }

    /// Zeroed memory that kernels on all cards may read and write directly (atomics only).
    pub fn shared(len: usize) -> Self {
        let mut p = std::ptr::null_mut();
        unsafe {
            ck(hipHostMalloc(&mut p, len, HOST_COHERENT));
            std::ptr::write_bytes(p as *mut u8, 0, len);
        }
        Self {
            ptr: p as *mut u8,
            len,
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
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

/// Raw host-to-device copy from pinned memory, queued on `s`.
///
/// # Safety
/// The pointers must cover bytes initialized source bytes and writable destination bytes.
/// Both allocations must remain live and the source must remain unmodified until completion.
/// The stream must belong to the destination device and order all conflicting device accesses.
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

/// Raw device→host copy, queued on `s`.
///
/// # Safety
/// The source must cover bytes initialized device bytes and dst must cover bytes writable host
/// bytes. Both allocations must remain live and dst must not be accessed until completion.
/// The stream must belong to the source device and order all conflicting device accesses.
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

/// Zero `bytes` of device memory, queued on `s`.
///
/// # Safety
/// `dst..dst+bytes` must lie inside one device allocation.
pub unsafe fn zero_range(dst: *mut c_void, bytes: usize, s: Stream) {
    unsafe { ck(hipMemsetAsync(dst, 0, bytes, s)) }
}

/// Same-device copy of `n` elements, queued on `s`.
///
/// # Safety
/// Both ranges must lie inside live allocations of the stream's device.
pub unsafe fn copy_dev<T>(dst: *mut T, src: *const T, n: usize, s: Stream) {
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

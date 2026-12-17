//! DFlash2-FITQ-t6 5-layer parallel block drafter sharded across TP=1/2 (reusing target `lm_head`).

use std::path::Path;
use std::ptr;
use std::time::Instant;

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind};
use crate::hip::{self, DevBuf, FinegrainedBuf, Stream};
use crate::qwen::geom::QwenGeom;
use crate::qwen::{EPS, HIDDEN, VOCAB};

pub const DF2_LAYERS: usize = 5;
pub const DF2_BLOCK: usize = 8;
pub const DF2_DRAFT_K: usize = 7;
pub const DF2_WINDOW: usize = 2048;
pub const DF2_FF: usize = 6144;
pub const DF2_MASK_ID: i32 = 248_077;
pub const DF2_TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
pub const DF2_XS: usize = 256;

struct PackedDev {
    is_t6: i32,
    streams: DevBuf<u32>,
    s_row: DevBuf<u16>,
    unit: f32,
    sign_in: DevBuf<u32>,
    rows: usize,
    cols: usize,
    rot_in: usize,
}

struct Df2Layer {
    input_ln: DevBuf<u16>,
    post_ln: DevBuf<u16>,
    q_norm: DevBuf<u16>,
    k_norm: DevBuf<u16>,
    q_proj: PackedDev,
    k_proj: PackedDev,
    v_proj: PackedDev,
    o_proj: PackedDev,
    gate_proj: PackedDev,
    up_proj: PackedDev,
    down_proj: PackedDev,
    attn_conv_kp: DevBuf<u16>,   // [512, 2048]
    attn_conv_base: DevBuf<u16>, // [2, 2, 2048]
    mlp_conv_kp: DevBuf<u16>,    // [512, 2048]
    mlp_conv_base: DevBuf<u16>,  // [2, 2, 2048]
}

struct QuantScratch {
    xq: DevBuf<i8>,
    xd: DevBuf<f32>,
    xtot: DevBuf<f32>,
}

struct Df2P2p {
    scratch: FinegrainedBuf<u64>,
    flags: FinegrainedBuf<u64>,
    seq_ctrs: DevBuf<u32>,
    peer_scratch: *mut u64,
    peer_flags: *mut u64,
    top16_buf: FinegrainedBuf<u64>,
    top16_flags: FinegrainedBuf<u64>,
    top16_seq: DevBuf<u32>,
    peer_top16_buf: *mut u64,
    peer_top16_flags: *mut u64,
}

struct Df2Rank {
    dev: usize,
    s: Stream,
    fc: PackedDev,
    hidden_norm: DevBuf<u16>,
    norm: DevBuf<u16>,
    layers: Vec<Df2Layer>,
    // 2048-row sliding context KV rings per layer (fp16, [2048, hkv_local * 128])
    kr: Vec<DevBuf<u16>>,
    vr: Vec<DevBuf<u16>>,
    // Context store scratch
    cat5: DevBuf<f32>,
    ax: DevBuf<f32>,
    axn: DevBuf<f32>,
    ck: DevBuf<f32>,
    cv: DevBuf<f32>,
    ctx_q: QuantScratch,
    // Draft block scratch (B = DF2_BLOCK = 8)
    h: DevBuf<f32>,
    n_buf: DevBuf<f32>,
    cf: DevBuf<f32>,
    a_buf: DevBuf<f32>,
    q_buf: DevBuf<f32>,
    bk_buf: DevBuf<f32>,
    bv_buf: DevBuf<f32>,
    mg_buf: DevBuf<f32>,
    mu_buf: DevBuf<f32>,
    h_draft: DevBuf<f32>,
    q_scratch: [QuantScratch; 3],
    // Device-resident metadata
    ctx_pos_buf: DevBuf<i32>,
    draft_meta_buf: DevBuf<i32>,
    host_ctx_pos: Box<[i32; 1]>,
    host_draft_meta: Box<[i32; 2]>,
    // BAR1 P2P state (used when tp == 2)
    p2p: Df2P2p,
}

struct Df2Selector {
    hidden_proj: DevBuf<u16>, // [256, 2048]
    pred_cb: DevBuf<u16>,     // [248320, 256]
    succ_cb: DevBuf<u16>,     // [248320, 256]
    sel_h: DevBuf<f32>,       // [7, 256]
    sel_cand: DevBuf<i32>,    // [7 * 16]
    sel_unary: DevBuf<f32>,   // [7 * 16]
    sel_scores: DevBuf<f32>,  // [7 * 16 * 16]
    draft_ids: DevBuf<i32>,   // [7]
}

pub struct DFlash2Drafter {
    tp: usize,
    hq_local: usize,
    hkv_local: usize,
    ff_local: usize,
    ranks: Vec<Df2Rank>,
    selector: Df2Selector,
}

fn bytes_to_u16(raw: &[u8]) -> Vec<u16> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect()
}

fn bytes_to_u32(raw: &[u8]) -> Vec<u32> {
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect()
}

fn load_bf16(fq: &Fitq, name: &str, s: Stream) -> Result<DevBuf<u16>, String> {
    let rec = fq.get(name)?;
    let RecordKind::Exact { dtype, data } = &rec.kind else {
        return Err(format!("{name}: expected exact BF16"));
    };
    if dtype != "BF16" {
        return Err(format!("{name}: expected BF16, got {dtype}"));
    }
    let raw = fq.read_span(*data).map_err(|e| format!("{name}: {e}"))?;
    Ok(DevBuf::from_slice(&bytes_to_u16(&raw), s))
}

fn load_packed_slice(
    fq: &Fitq,
    name: &str,
    row_range: Option<(usize, usize)>,
    col_range: Option<(usize, usize)>,
    s: Stream,
) -> Result<PackedDev, String> {
    let rec = fq.get(name)?;
    let RecordKind::Packed {
        code,
        rot_in,
        unit,
        sign_in,
        s_row,
        streams,
        ..
    } = &rec.kind
    else {
        return Err(format!("{name}: expected packed"));
    };
    let is_t6 = match code.name {
        CodeName::T6 => 1,
        CodeName::T4 => 0,
        other => return Err(format!("{name}: unsupported code {other:?}")),
    };
    let full_rows = rec.shape[0];
    let full_cols = rec.shape[1];
    let (r0, r1) = row_range.unwrap_or((0, full_rows));
    let (c0, c1) = col_range.unwrap_or((0, full_cols));
    let rows = r1 - r0;
    let cols = c1 - c0;
    if !r0.is_multiple_of(16) || !r1.is_multiple_of(16) {
        return Err(format!("{name}: row slice [{r0}..{r1}] not 16-aligned"));
    }
    if !c0.is_multiple_of(*rot_in) || !c1.is_multiple_of(*rot_in) {
        return Err(format!(
            "{name}: col slice [{c0}..{c1}] crosses rot_in={rot_in}"
        ));
    }

    let sin_name = sign_in
        .as_deref()
        .ok_or_else(|| format!("{name}: missing sign_in"))?;
    let sin_rec = fq.get(sin_name)?;
    let RecordKind::Signs { bits, .. } = &sin_rec.kind else {
        return Err(format!("{sin_name}: expected signs"));
    };

    let all_st = bytes_to_u32(&fq.read_span(*streams).map_err(|e| format!("{name}: {e}"))?);
    let all_sr = bytes_to_u16(&fq.read_span(*s_row).map_err(|e| format!("{name}: {e}"))?);
    let all_sin = bytes_to_u32(
        &fq.read_span(*bits)
            .map_err(|e| format!("{sin_name}: {e}"))?,
    );

    let w = code.w;
    let ntc_full = full_cols / 16;
    let row_words = ntc_full * w;
    let tr0 = r0 / 16;
    let tr1 = r1 / 16;
    let tc0 = c0 / 16;
    let tc1 = c1 / 16;

    let mut st_sub = Vec::with_capacity((tr1 - tr0) * (tc1 - tc0) * w);
    for tr in tr0..tr1 {
        let base = tr * row_words;
        st_sub.extend_from_slice(&all_st[base + tc0 * w..base + tc1 * w]);
    }
    let sr_sub = &all_sr[r0..r1];
    let sin_sub = &all_sin[c0 / 32..c1 / 32];

    Ok(PackedDev {
        is_t6,
        streams: DevBuf::from_slice(&st_sub, s),
        s_row: DevBuf::from_slice(sr_sub, s),
        unit: *unit,
        sign_in: DevBuf::from_slice(sin_sub, s),
        rows,
        cols,
        rot_in: *rot_in,
    })
}

impl DFlash2Drafter {
    /// Load the DFlash2 block drafter sharded across `devs_and_streams` (`TP=1` or `TP=2`).
    pub fn load(
        path: &Path,
        devs_and_streams: &[(usize, Stream)],
        geom: &QwenGeom,
    ) -> Result<Self, String> {
        if geom.hidden != HIDDEN || geom.vocab != VOCAB || geom.rms_norm_eps != EPS {
            return Err(format!(
                "DFlash2 drafter is built for hidden={HIDDEN} vocab={VOCAB} eps={EPS}, \
                 model has hidden={} vocab={} eps={}",
                geom.hidden, geom.vocab, geom.rms_norm_eps
            ));
        }
        if geom.hc_streams() != 4 {
            return Err(format!(
                "DFlash2 drafter needs 4 hyper-connection streams, model has {}",
                geom.hc_streams()
            ));
        }
        let tp = devs_and_streams.len();
        if tp != 1 && tp != 2 {
            return Err(format!(
                "DFlash2 drafter supports TP=1 or TP=2 (KV heads=2), got TP={tp}"
            ));
        }
        let hq_local = 16 / tp;
        let hkv_local = 2 / tp;
        let ff_local = DF2_FF / tp;
        let q_rows = hq_local * 128;
        let kv_rows = hkv_local * 128;

        let t0 = Instant::now();
        let fq_path = if path.is_dir() {
            path.join("drafter.fitq")
        } else {
            path.to_path_buf()
        };
        let fq = Fitq::open(&fq_path)?;

        let mut ranks = Vec::with_capacity(tp);
        for (ri, &(dev, s)) in devs_and_streams.iter().enumerate() {
            hip::set_device(dev);
            let fc = load_packed_slice(&fq, "fc.weight", None, None, s)?;
            let hidden_norm = load_bf16(&fq, "hidden_norm.weight", s)?;
            let norm = load_bf16(&fq, "norm.weight", s)?;

            let q_r = (ri * q_rows, (ri + 1) * q_rows);
            let kv_r = (ri * kv_rows, (ri + 1) * kv_rows);
            let ff_r = (ri * ff_local, (ri + 1) * ff_local);

            let mut layers = Vec::with_capacity(DF2_LAYERS);
            let mut kr = Vec::with_capacity(DF2_LAYERS);
            let mut vr = Vec::with_capacity(DF2_LAYERS);
            for i in 0..DF2_LAYERS {
                let p = format!("layers.{i}.");
                layers.push(Df2Layer {
                    input_ln: load_bf16(&fq, &format!("{p}input_layernorm.weight"), s)?,
                    post_ln: load_bf16(&fq, &format!("{p}post_attention_layernorm.weight"), s)?,
                    q_norm: load_bf16(&fq, &format!("{p}self_attn.q_norm.weight"), s)?,
                    k_norm: load_bf16(&fq, &format!("{p}self_attn.k_norm.weight"), s)?,
                    q_proj: load_packed_slice(
                        &fq,
                        &format!("{p}self_attn.q_proj.weight"),
                        Some(q_r),
                        None,
                        s,
                    )?,
                    k_proj: load_packed_slice(
                        &fq,
                        &format!("{p}self_attn.k_proj.weight"),
                        Some(kv_r),
                        None,
                        s,
                    )?,
                    v_proj: load_packed_slice(
                        &fq,
                        &format!("{p}self_attn.v_proj.weight"),
                        Some(kv_r),
                        None,
                        s,
                    )?,
                    o_proj: load_packed_slice(
                        &fq,
                        &format!("{p}self_attn.o_proj.weight"),
                        None,
                        Some(q_r),
                        s,
                    )?,
                    gate_proj: load_packed_slice(
                        &fq,
                        &format!("{p}mlp.gate_proj.weight"),
                        Some(ff_r),
                        None,
                        s,
                    )?,
                    up_proj: load_packed_slice(
                        &fq,
                        &format!("{p}mlp.up_proj.weight"),
                        Some(ff_r),
                        None,
                        s,
                    )?,
                    down_proj: load_packed_slice(
                        &fq,
                        &format!("{p}mlp.down_proj.weight"),
                        None,
                        Some(ff_r),
                        s,
                    )?,
                    attn_conv_kp: load_bf16(
                        &fq,
                        &format!("{p}attention_conv.kernel_projection.weight"),
                        s,
                    )?,
                    attn_conv_base: load_bf16(&fq, &format!("{p}attention_conv.base_kernel"), s)?,
                    mlp_conv_kp: load_bf16(
                        &fq,
                        &format!("{p}mlp_conv.kernel_projection.weight"),
                        s,
                    )?,
                    mlp_conv_base: load_bf16(&fq, &format!("{p}mlp_conv.base_kernel"), s)?,
                });
                kr.push(DevBuf::zeroed(DF2_WINDOW * kv_rows, s));
                vr.push(DevBuf::zeroed(DF2_WINDOW * kv_rows, s));
            }

            let draft_blks = (ff_local.max(HIDDEN)) / 32;
            let make_draft_q = || QuantScratch {
                xq: DevBuf::new(draft_blks * DF2_BLOCK * 32),
                xd: DevBuf::new(draft_blks * DF2_BLOCK),
                xtot: DevBuf::new(DF2_BLOCK),
            };
            let p2p = Df2P2p {
                scratch: FinegrainedBuf::zeroed(if tp > 1 { 2 * 16 * 256 } else { 0 }, s),
                flags: FinegrainedBuf::zeroed(if tp > 1 { 2 * 16 } else { 0 }, s),
                seq_ctrs: DevBuf::zeroed(if tp > 1 { 16 } else { 0 }, s),
                peer_scratch: ptr::null_mut(),
                peer_flags: ptr::null_mut(),
                top16_buf: FinegrainedBuf::zeroed(if tp > 1 && ri == 0 { 2 * 112 } else { 0 }, s),
                top16_flags: FinegrainedBuf::zeroed(if tp > 1 && ri == 0 { 2 } else { 0 }, s),
                top16_seq: DevBuf::zeroed(usize::from(tp > 1), s),
                peer_top16_buf: ptr::null_mut(),
                peer_top16_flags: ptr::null_mut(),
            };

            ranks.push(Df2Rank {
                dev,
                s,
                fc,
                hidden_norm,
                norm,
                layers,
                kr,
                vr,
                cat5: DevBuf::new(DF2_XS * 10240),
                ax: DevBuf::new(DF2_XS * HIDDEN),
                axn: DevBuf::new(DF2_XS * HIDDEN),
                ck: DevBuf::new(DF2_XS * kv_rows),
                cv: DevBuf::new(DF2_XS * kv_rows),
                ctx_q: QuantScratch {
                    xq: DevBuf::new(320 * DF2_XS * 32),
                    xd: DevBuf::new(320 * DF2_XS),
                    xtot: DevBuf::new(DF2_XS),
                },
                h: DevBuf::new(DF2_BLOCK * HIDDEN),
                n_buf: DevBuf::new(DF2_BLOCK * HIDDEN),
                cf: DevBuf::new(DF2_BLOCK * 512),
                a_buf: DevBuf::new(DF2_BLOCK * HIDDEN),
                q_buf: DevBuf::new(DF2_BLOCK * q_rows),
                bk_buf: DevBuf::new(DF2_BLOCK * kv_rows),
                bv_buf: DevBuf::new(DF2_BLOCK * kv_rows),
                mg_buf: DevBuf::new(DF2_BLOCK * ff_local),
                mu_buf: DevBuf::new(DF2_BLOCK * ff_local),
                h_draft: DevBuf::new(DF2_DRAFT_K * HIDDEN),
                q_scratch: [make_draft_q(), make_draft_q(), make_draft_q()],
                ctx_pos_buf: DevBuf::new(1),
                draft_meta_buf: DevBuf::new(2),
                host_ctx_pos: Box::new([0]),
                host_draft_meta: Box::new([0, 0]),
                p2p,
            });
        }

        if tp == 2 {
            let s0 = ranks[0].p2p.scratch.ptr();
            let f0 = ranks[0].p2p.flags.ptr();
            let s1 = ranks[1].p2p.scratch.ptr();
            let f1 = ranks[1].p2p.flags.ptr();
            let t0_buf = ranks[0].p2p.top16_buf.ptr();
            let t0_flg = ranks[0].p2p.top16_flags.ptr();
            ranks[0].p2p.peer_scratch = s1;
            ranks[0].p2p.peer_flags = f1;
            ranks[1].p2p.peer_scratch = s0;
            ranks[1].p2p.peer_flags = f0;
            ranks[1].p2p.peer_top16_buf = t0_buf;
            ranks[1].p2p.peer_top16_flags = t0_flg;
        }

        // Candidate selector lives on GPU 0.
        let (dev0, s0) = devs_and_streams[0];
        hip::set_device(dev0);
        let selector = Df2Selector {
            hidden_proj: load_bf16(&fq, "candidate_selector.hidden_projection.weight", s0)?,
            pred_cb: load_bf16(&fq, "candidate_selector.predecessor_codebook", s0)?,
            succ_cb: load_bf16(&fq, "candidate_selector.successor_codebook", s0)?,
            sel_h: DevBuf::new(DF2_DRAFT_K * 256),
            sel_cand: DevBuf::new(DF2_DRAFT_K * 16),
            sel_unary: DevBuf::new(DF2_DRAFT_K * 16),
            sel_scores: DevBuf::new(DF2_DRAFT_K * 16 * 16),
            draft_ids: DevBuf::new(DF2_DRAFT_K),
        };

        for r in &ranks {
            hip::set_device(r.dev);
            hip::sync(r.s);
        }
        eprintln!(
            "dflash2: loaded 5-layer drafter (TP={tp}) in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            tp,
            hq_local,
            hkv_local,
            ff_local,
            ranks,
            selector,
        })
    }

    pub fn reset_p2p(&self) {
        if self.tp <= 1 {
            return;
        }
        for r in &self.ranks {
            hip::set_device(r.dev);
            r.p2p.flags.zero(r.s);
            r.p2p.seq_ctrs.zero(r.s);
            r.p2p.top16_flags.zero(r.s);
            r.p2p.top16_seq.zero(r.s);
        }
    }

    pub fn h_draft_ptr(&self, rank_idx: usize) -> *const f32 {
        self.ranks[rank_idx].h_draft.ptr()
    }

    pub fn draft_ids_buf(&self) -> &DevBuf<i32> {
        &self.selector.draft_ids
    }

    pub fn upload_draft_meta(&mut self, rank_idx: usize, pos0: usize, anchor_id: u32) {
        let r = &mut self.ranks[rank_idx];
        hip::set_device(r.dev);
        r.host_draft_meta[0] = i32::try_from(pos0).expect("drafter pos0 overflow");
        r.host_draft_meta[1] = i32::try_from(anchor_id).expect("drafter anchor_id overflow");
        // SAFETY: `r.host_draft_meta` is heap-pinned on `r`; callers synchronize `r.s` at the end
        // of `draft_tokens` before any subsequent call overwrites it.
        unsafe {
            r.draft_meta_buf.upload(r.host_draft_meta.as_slice(), r.s);
        }
    }

    fn run_packed_ctx(r: &Df2Rank, w: &PackedDev, x: *const f32, y: *mut f32, b: usize) {
        let xs = DF2_XS as i32;
        // SAFETY: all context scratch buffers and weights live on `r.dev`.
        unsafe {
            hip::fk_had_quant(
                r.s,
                x,
                w.sign_in.ptr(),
                w.cols as i32,
                w.rot_in as i32,
                b as i32,
                r.ctx_q.xq.ptr(),
                r.ctx_q.xd.ptr(),
                r.ctx_q.xtot.ptr(),
                xs,
            );
            let mut b_off = 0usize;
            while b_off < b {
                let n = (b - b_off).min(16);
                hip::fk_packed(
                    r.s,
                    w.is_t6,
                    w.streams.ptr(),
                    w.s_row.ptr(),
                    w.unit,
                    r.ctx_q.xq.ptr(),
                    r.ctx_q.xd.ptr(),
                    r.ctx_q.xtot.ptr(),
                    xs,
                    b_off as i32,
                    y.add(b_off * w.rows),
                    w.rows as i64,
                    w.cols as i32,
                    n as i32,
                    w.rows as i32,
                );
                b_off += n;
            }
        }
    }

    /// Store `m` newly accepted target tap rows from `taps` (`[5, tap_stride_rows, 2048]`) on
    /// rank `rank_idx` into that rank's 5-layer sliding context KV rings starting at `pos0`.
    pub fn store_context_rank(
        &mut self,
        rank_idx: usize,
        taps: *const f32,
        tap_stride_rows: usize,
        m: usize,
        pos0: usize,
        sync_before_upload: bool,
    ) {
        if m == 0 {
            return;
        }
        assert!(m <= DF2_XS);
        let hkv_local = self.hkv_local;
        let kv_dim = hkv_local * 128;
        let r = &mut self.ranks[rank_idx];
        hip::set_device(r.dev);
        if sync_before_upload {
            hip::sync(r.s);
        }
        r.host_ctx_pos[0] = i32::try_from(pos0).expect("drafter ctx_pos overflow");
        // SAFETY: `r.host_ctx_pos` is heap-pinned on `r`; callers either already drained `r.s`
        // (e.g. end of `verify_block` or `forward_inner`) or set `sync_before_upload = true`.
        unsafe {
            r.ctx_pos_buf.upload(r.host_ctx_pos.as_slice(), r.s);
            hip::fk_df2_cat5(r.s, taps, tap_stride_rows as i32, r.cat5.ptr(), m as i32);
        }
        Self::run_packed_ctx(r, &r.fc, r.cat5.ptr(), r.ax.ptr(), m);
        // SAFETY: all context scratch buffers and KV rings live on `r.dev`.
        unsafe {
            hip::fk_df2_rms(
                r.s,
                r.ax.ptr(),
                r.hidden_norm.ptr(),
                r.axn.ptr(),
                HIDDEN as i32,
                m as i32,
                EPS,
            );
        }
        for i in 0..DF2_LAYERS {
            let l = &r.layers[i];
            Self::run_packed_ctx(r, &l.k_proj, r.axn.ptr(), r.ck.ptr(), m);
            Self::run_packed_ctx(r, &l.v_proj, r.axn.ptr(), r.cv.ptr(), m);
            // SAFETY: `ck`/`cv` hold `[m, kv_dim]` and `kr[i]`/`vr[i]` hold `[DF2_WINDOW, kv_dim]`.
            unsafe {
                hip::fk_df2_hnr(
                    r.s,
                    r.ck.ptr(),
                    kv_dim as i32,
                    l.k_norm.ptr(),
                    m as i32,
                    hkv_local as i32,
                    r.ctx_pos_buf.ptr(),
                    EPS,
                );
                hip::fk_df2_ring_write(
                    r.s,
                    r.ck.ptr(),
                    r.kr[i].ptr(),
                    m as i32,
                    kv_dim as i32,
                    r.ctx_pos_buf.ptr(),
                );
                hip::fk_df2_ring_write(
                    r.s,
                    r.cv.ptr(),
                    r.vr[i].ptr(),
                    m as i32,
                    kv_dim as i32,
                    r.ctx_pos_buf.ptr(),
                );
            }
        }
    }

    /// Record the 5-layer DFlash2 forward kernels for `rank_idx` into its current stream
    /// (suitable for HIP Graph capture), leaving normalized `[7, 2048]` hidden states in `h_draft`.
    pub fn launch_rank_hidden(
        &self,
        rank_idx: usize,
        embed_u8: *const u8,
        embed_scale: *const u16,
        err_ptr: *mut i32,
    ) {
        let r = &self.ranks[rank_idx];
        let xs = DF2_BLOCK as i32;
        let q_rows = (self.hq_local * 128) as i32;
        let kv_rows = (self.hkv_local * 128) as i32;
        let ff_local = self.ff_local as i32;
        let pos0_ptr = r.draft_meta_buf.ptr();
        // SAFETY: `draft_meta_buf` holds `[pos0, anchor_id]` on `r.dev`.
        let anchor_ptr = unsafe { pos0_ptr.add(1) };

        // SAFETY: all drafter layer weights, scratch buffers, and P2P pointers live on `r.dev`
        // (and peer BAR1 when `tp == 2`) for the lifetime of `self`.
        unsafe {
            hip::fk_df2_embed_block(
                r.s,
                embed_u8,
                embed_scale,
                anchor_ptr,
                DF2_MASK_ID,
                r.h.ptr(),
            );
            for i in 0..DF2_LAYERS {
                let l = &r.layers[i];
                hip::fk_df2_rms(
                    r.s,
                    r.h.ptr(),
                    l.input_ln.ptr(),
                    r.n_buf.ptr(),
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    EPS,
                );
                hip::fk_bf16_gemm(
                    r.s,
                    l.attn_conv_kp.ptr(),
                    r.n_buf.ptr(),
                    r.cf.ptr(),
                    512,
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    512,
                );
                hip::fk_df2_conv_quant_3(
                    r.s,
                    r.n_buf.ptr(),
                    r.cf.ptr(),
                    l.attn_conv_base.ptr(),
                    l.q_proj.sign_in.ptr(),
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    l.k_proj.sign_in.ptr(),
                    r.q_scratch[1].xq.ptr(),
                    r.q_scratch[1].xd.ptr(),
                    r.q_scratch[1].xtot.ptr(),
                    l.v_proj.sign_in.ptr(),
                    r.q_scratch[2].xq.ptr(),
                    r.q_scratch[2].xd.ptr(),
                    r.q_scratch[2].xtot.ptr(),
                    xs,
                );
                hip::fk_df2_qkv_packed(
                    r.s,
                    l.q_proj.streams.ptr(),
                    l.q_proj.s_row.ptr(),
                    l.q_proj.unit,
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    r.q_buf.ptr(),
                    q_rows,
                    l.k_proj.streams.ptr(),
                    l.k_proj.s_row.ptr(),
                    l.k_proj.unit,
                    r.q_scratch[1].xq.ptr(),
                    r.q_scratch[1].xd.ptr(),
                    r.q_scratch[1].xtot.ptr(),
                    r.bk_buf.ptr(),
                    kv_rows,
                    l.v_proj.streams.ptr(),
                    l.v_proj.s_row.ptr(),
                    l.v_proj.unit,
                    r.q_scratch[2].xq.ptr(),
                    r.q_scratch[2].xd.ptr(),
                    r.q_scratch[2].xtot.ptr(),
                    r.bv_buf.ptr(),
                    xs,
                );
                hip::fk_df2_qk_hnr(
                    r.s,
                    r.q_buf.ptr(),
                    r.bk_buf.ptr(),
                    l.q_norm.ptr(),
                    l.k_norm.ptr(),
                    DF2_BLOCK as i32,
                    self.hq_local as i32,
                    self.hkv_local as i32,
                    pos0_ptr,
                    EPS,
                );
                hip::fk_df2_attn_quant(
                    r.s,
                    r.q_buf.ptr(),
                    r.kr[i].ptr(),
                    r.vr[i].ptr(),
                    r.bk_buf.ptr(),
                    r.bv_buf.ptr(),
                    l.o_proj.sign_in.ptr(),
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    self.hq_local as i32,
                    self.hkv_local as i32,
                    xs,
                    pos0_ptr,
                );
                hip::fk_packed(
                    r.s,
                    l.o_proj.is_t6,
                    l.o_proj.streams.ptr(),
                    l.o_proj.s_row.ptr(),
                    l.o_proj.unit,
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    xs,
                    0,
                    r.a_buf.ptr(),
                    l.o_proj.rows as i64,
                    l.o_proj.cols as i32,
                    DF2_BLOCK as i32,
                    l.o_proj.rows as i32,
                );
                if self.tp == 2 {
                    hip::fk_df2_p2p_allreduce_conv_add(
                        r.s,
                        r.a_buf.ptr(),
                        r.cf.ptr(),
                        l.attn_conv_base.ptr(),
                        r.h.ptr(),
                        r.p2p.scratch.ptr(),
                        r.p2p.flags.ptr(),
                        r.p2p.seq_ctrs.ptr(),
                        r.p2p.peer_scratch,
                        r.p2p.peer_flags,
                        hip::P2P_DEFAULT_SPIN,
                        err_ptr,
                    );
                } else {
                    hip::fk_df2_conv(
                        r.s,
                        r.a_buf.ptr(),
                        r.cf.ptr(),
                        l.attn_conv_base.ptr(),
                        1,
                        r.h.ptr(),
                        1,
                    );
                }

                hip::fk_df2_rms(
                    r.s,
                    r.h.ptr(),
                    l.post_ln.ptr(),
                    r.n_buf.ptr(),
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    EPS,
                );
                hip::fk_bf16_gemm(
                    r.s,
                    l.mlp_conv_kp.ptr(),
                    r.n_buf.ptr(),
                    r.cf.ptr(),
                    512,
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    512,
                );
                hip::fk_df2_conv_quant_2(
                    r.s,
                    r.n_buf.ptr(),
                    r.cf.ptr(),
                    l.mlp_conv_base.ptr(),
                    l.gate_proj.sign_in.ptr(),
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    l.up_proj.sign_in.ptr(),
                    r.q_scratch[1].xq.ptr(),
                    r.q_scratch[1].xd.ptr(),
                    r.q_scratch[1].xtot.ptr(),
                    xs,
                );
                hip::fk_df2_gu_packed(
                    r.s,
                    l.gate_proj.streams.ptr(),
                    l.gate_proj.s_row.ptr(),
                    l.gate_proj.unit,
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    r.mg_buf.ptr(),
                    l.up_proj.streams.ptr(),
                    l.up_proj.s_row.ptr(),
                    l.up_proj.unit,
                    r.q_scratch[1].xq.ptr(),
                    r.q_scratch[1].xd.ptr(),
                    r.q_scratch[1].xtot.ptr(),
                    r.mu_buf.ptr(),
                    ff_local,
                    xs,
                );
                hip::fk_df2_swiglu_quant(
                    r.s,
                    r.mg_buf.ptr(),
                    r.mu_buf.ptr(),
                    l.down_proj.sign_in.ptr(),
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    ff_local,
                    xs,
                );
                hip::fk_packed(
                    r.s,
                    l.down_proj.is_t6,
                    l.down_proj.streams.ptr(),
                    l.down_proj.s_row.ptr(),
                    l.down_proj.unit,
                    r.q_scratch[0].xq.ptr(),
                    r.q_scratch[0].xd.ptr(),
                    r.q_scratch[0].xtot.ptr(),
                    xs,
                    0,
                    r.a_buf.ptr(),
                    l.down_proj.rows as i64,
                    l.down_proj.cols as i32,
                    DF2_BLOCK as i32,
                    l.down_proj.rows as i32,
                );
                if self.tp == 2 {
                    hip::fk_df2_p2p_allreduce_conv_add(
                        r.s,
                        r.a_buf.ptr(),
                        r.cf.ptr(),
                        l.mlp_conv_base.ptr(),
                        r.h.ptr(),
                        r.p2p.scratch.ptr(),
                        r.p2p.flags.ptr(),
                        r.p2p.seq_ctrs.ptr(),
                        r.p2p.peer_scratch,
                        r.p2p.peer_flags,
                        hip::P2P_DEFAULT_SPIN,
                        err_ptr,
                    );
                } else {
                    hip::fk_df2_conv(
                        r.s,
                        r.a_buf.ptr(),
                        r.cf.ptr(),
                        l.mlp_conv_base.ptr(),
                        1,
                        r.h.ptr(),
                        1,
                    );
                }
            }
            hip::fk_df2_rms(
                r.s,
                r.h.ptr().add(HIDDEN),
                r.norm.ptr(),
                r.h_draft.ptr(),
                HIDDEN as i32,
                DF2_DRAFT_K as i32,
                EPS,
            );
        }
    }

    /// Record on-card BAR1 P2P top-16 merge + candidate selector + walk inside the per-rank
    /// draft HIP graph. On rank 0, writes the 7 chosen draft token IDs into `draft_ids_buf()`.
    pub fn launch_rank_top16_and_select(
        &self,
        rank_idx: usize,
        own_cand: *const i32,
        own_unary: *const f32,
        err_ptr: *mut i32,
    ) {
        let r = &self.ranks[rank_idx];
        // SAFETY: all selector and P2P buffers live on rank 0 / peer BAR1 for `self`'s lifetime.
        unsafe {
            if self.tp == 2 && rank_idx == 1 {
                hip::fk_df2_top16_p2p_send(
                    r.s,
                    own_cand,
                    own_unary,
                    r.p2p.peer_top16_buf,
                    r.p2p.peer_top16_flags,
                    r.p2p.top16_seq.ptr(),
                );
                return;
            }
            let (cand_ptr, unary_ptr) = if self.tp == 2 {
                hip::fk_df2_top16_p2p_merge(
                    r.s,
                    own_cand,
                    own_unary,
                    r.p2p.top16_buf.ptr(),
                    r.p2p.top16_flags.ptr(),
                    r.p2p.top16_seq.ptr(),
                    self.selector.sel_cand.ptr(),
                    self.selector.sel_unary.ptr(),
                    hip::P2P_DEFAULT_SPIN,
                    err_ptr,
                );
                (
                    self.selector.sel_cand.ptr() as *const i32,
                    self.selector.sel_unary.ptr() as *const f32,
                )
            } else {
                (own_cand, own_unary)
            };

            let anchor_ptr = r.draft_meta_buf.ptr().add(1);
            hip::fk_bf16_gemm(
                r.s,
                self.selector.hidden_proj.ptr(),
                r.h_draft.ptr(),
                self.selector.sel_h.ptr(),
                256,
                HIDDEN as i32,
                DF2_DRAFT_K as i32,
                256,
            );
            hip::fk_df2_selector_score(
                r.s,
                self.selector.pred_cb.ptr(),
                self.selector.succ_cb.ptr(),
                cand_ptr,
                unary_ptr,
                self.selector.sel_h.ptr(),
                anchor_ptr,
                self.selector.sel_scores.ptr(),
            );
            hip::fk_df2_walk(
                r.s,
                self.selector.sel_scores.ptr(),
                cand_ptr,
                self.selector.draft_ids.ptr(),
            );
        }
    }
}

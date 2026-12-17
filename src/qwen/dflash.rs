//! DFlash2-FITQ-t6 5-layer parallel block drafter on GPU 0 (reusing TP=2 target `lm_head`).

use std::path::Path;
use std::time::Instant;

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind};
use crate::hip::{self, DevBuf, Stream};
use crate::qwen::geom::QwenGeom;
use crate::qwen::{EPS, HIDDEN, VOCAB};

pub const DF2_LAYERS: usize = 5;
pub const DF2_BLOCK: usize = 8;
pub const DF2_DRAFT_K: usize = 7;
pub const DF2_WINDOW: usize = 2048;
pub const DF2_FF: usize = 6144;
pub const DF2_MASK_ID: i32 = 248_077;
pub const DF2_TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];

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

pub struct DFlash2Drafter {
    draft_graph: Option<(usize, usize, hip::CapturedGraph)>,
    dev: usize,
    s: Stream,
    fc: PackedDev,
    hidden_norm: DevBuf<u16>,
    norm: DevBuf<u16>,
    layers: Vec<Df2Layer>,
    sel_hidden_proj: DevBuf<u16>, // [256, 2048]
    sel_pred_cb: DevBuf<u16>,     // [248320, 256]
    sel_succ_cb: DevBuf<u16>,     // [248320, 256]
    // 2048-row sliding context KV rings per layer (fp16)
    kr: Vec<DevBuf<u16>>,
    vr: Vec<DevBuf<u16>>,
    // Scratch buffers (all on GPU 0)
    cat5: DevBuf<f32>,        // [MAX_CTX_STORE, 10240]
    ax: DevBuf<f32>,          // [MAX_CTX_STORE, 2048]
    axn: DevBuf<f32>,         // [MAX_CTX_STORE, 2048]
    ck: DevBuf<f32>,          // [MAX_CTX_STORE, 256]
    cv: DevBuf<f32>,          // [MAX_CTX_STORE, 256]
    h: DevBuf<f32>,           // [8, 2048]
    n_buf: DevBuf<f32>,       // [8, 2048]
    cf: DevBuf<f32>,          // [8, 512]
    a_buf: DevBuf<f32>,       // [8, 2048]
    q_buf: DevBuf<f32>,       // [8, 2048]
    bk_buf: DevBuf<f32>,      // [8, 256]
    bv_buf: DevBuf<f32>,      // [8, 256]
    ao_buf: DevBuf<f32>,      // [8, 2048]
    mg_buf: DevBuf<f32>,      // [8, 6144]
    mu_buf: DevBuf<f32>,      // [8, 6144]
    ma_buf: DevBuf<f32>,      // [8, 6144]
    pub h_draft: DevBuf<f32>, // [7, 2048]
    sel_h: DevBuf<f32>,       // [7, 256]
    sel_cand: DevBuf<i32>,    // [7 * 16]
    sel_unary: DevBuf<f32>,   // [7 * 16]
    sel_scores: DevBuf<f32>,  // [7 * 16 * 16]
    draft_ids: DevBuf<i32>,   // [7]
    // Quantization scratch for K up to 10240 (320 blocks) and xs = 64
    xq: DevBuf<i8>,
    xd: DevBuf<f32>,
    xtot: DevBuf<f32>,
    ctx_pos_buf: DevBuf<i32>,
    draft_meta_buf: DevBuf<i32>,
    host_ctx_pos: Box<[i32; 1]>,
    host_draft_meta: Box<[i32; 2]>,
}

pub const DF2_XS: usize = 256;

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

fn load_packed(fq: &Fitq, name: &str, s: Stream) -> Result<PackedDev, String> {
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
    let sin_name = sign_in
        .as_deref()
        .ok_or_else(|| format!("{name}: missing sign_in"))?;
    let sin_rec = fq.get(sin_name)?;
    let RecordKind::Signs { bits, .. } = &sin_rec.kind else {
        return Err(format!("{sin_name}: expected signs"));
    };
    let st_raw = fq.read_span(*streams).map_err(|e| format!("{name}: {e}"))?;
    let sr_raw = fq.read_span(*s_row).map_err(|e| format!("{name}: {e}"))?;
    let sin_raw = fq
        .read_span(*bits)
        .map_err(|e| format!("{sin_name}: {e}"))?;
    Ok(PackedDev {
        is_t6,
        streams: DevBuf::from_slice(&bytes_to_u32(&st_raw), s),
        s_row: DevBuf::from_slice(&bytes_to_u16(&sr_raw), s),
        unit: *unit,
        sign_in: DevBuf::from_slice(&bytes_to_u32(&sin_raw), s),
        rows: rec.shape[0],
        cols: rec.shape[1],
        rot_in: *rot_in,
    })
}

impl DFlash2Drafter {
    /// Load the DFlash2 block drafter. Its buffers and kernels are fixed to the
    /// Qwen4 geometry (`HIDDEN`, `EPS`, `VOCAB`), so reject any other model instead
    /// of drafting with wrong strides.
    pub fn load(path: &Path, dev: usize, s: Stream, geom: &QwenGeom) -> Result<Self, String> {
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
        let t0 = Instant::now();
        hip::set_device(dev);
        let fq_path = if path.is_dir() {
            path.join("drafter.fitq")
        } else {
            path.to_path_buf()
        };
        let fq = Fitq::open(&fq_path)?;

        let fc = load_packed(&fq, "fc.weight", s)?;
        let hidden_norm = load_bf16(&fq, "hidden_norm.weight", s)?;
        let norm = load_bf16(&fq, "norm.weight", s)?;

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
                q_proj: load_packed(&fq, &format!("{p}self_attn.q_proj.weight"), s)?,
                k_proj: load_packed(&fq, &format!("{p}self_attn.k_proj.weight"), s)?,
                v_proj: load_packed(&fq, &format!("{p}self_attn.v_proj.weight"), s)?,
                o_proj: load_packed(&fq, &format!("{p}self_attn.o_proj.weight"), s)?,
                gate_proj: load_packed(&fq, &format!("{p}mlp.gate_proj.weight"), s)?,
                up_proj: load_packed(&fq, &format!("{p}mlp.up_proj.weight"), s)?,
                down_proj: load_packed(&fq, &format!("{p}mlp.down_proj.weight"), s)?,
                attn_conv_kp: load_bf16(
                    &fq,
                    &format!("{p}attention_conv.kernel_projection.weight"),
                    s,
                )?,
                attn_conv_base: load_bf16(&fq, &format!("{p}attention_conv.base_kernel"), s)?,
                mlp_conv_kp: load_bf16(&fq, &format!("{p}mlp_conv.kernel_projection.weight"), s)?,
                mlp_conv_base: load_bf16(&fq, &format!("{p}mlp_conv.base_kernel"), s)?,
            });
            kr.push(DevBuf::zeroed(DF2_WINDOW * 256, s));
            vr.push(DevBuf::zeroed(DF2_WINDOW * 256, s));
        }

        let sel_hidden_proj = load_bf16(&fq, "candidate_selector.hidden_projection.weight", s)?;
        let sel_pred_cb = load_bf16(&fq, "candidate_selector.predecessor_codebook", s)?;
        let sel_succ_cb = load_bf16(&fq, "candidate_selector.successor_codebook", s)?;

        hip::sync(s);
        eprintln!(
            "dflash2: loaded 5-layer drafter on GPU {dev} in {:.2}s",
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            draft_graph: None,
            dev,
            s,
            fc,
            hidden_norm,
            norm,
            layers,
            sel_hidden_proj,
            sel_pred_cb,
            sel_succ_cb,
            kr,
            vr,
            cat5: DevBuf::new(DF2_XS * 10240),
            ax: DevBuf::new(DF2_XS * HIDDEN),
            axn: DevBuf::new(DF2_XS * HIDDEN),
            ck: DevBuf::new(DF2_XS * 256),
            cv: DevBuf::new(DF2_XS * 256),
            h: DevBuf::new(DF2_BLOCK * HIDDEN),
            n_buf: DevBuf::new(DF2_BLOCK * HIDDEN),
            cf: DevBuf::new(DF2_BLOCK * 512),
            a_buf: DevBuf::new(DF2_BLOCK * HIDDEN),
            q_buf: DevBuf::new(DF2_BLOCK * HIDDEN),
            bk_buf: DevBuf::new(DF2_BLOCK * 256),
            bv_buf: DevBuf::new(DF2_BLOCK * 256),
            ao_buf: DevBuf::new(DF2_BLOCK * HIDDEN),
            mg_buf: DevBuf::new(DF2_BLOCK * DF2_FF),
            mu_buf: DevBuf::new(DF2_BLOCK * DF2_FF),
            ma_buf: DevBuf::new(DF2_BLOCK * DF2_FF),
            h_draft: DevBuf::new(DF2_DRAFT_K * HIDDEN),
            sel_h: DevBuf::new(DF2_DRAFT_K * 256),
            sel_cand: DevBuf::new(DF2_DRAFT_K * 16),
            sel_unary: DevBuf::new(DF2_DRAFT_K * 16),
            sel_scores: DevBuf::new(DF2_DRAFT_K * 16 * 16),
            draft_ids: DevBuf::new(DF2_DRAFT_K),
            xq: DevBuf::new(320 * DF2_XS * 32),
            xd: DevBuf::new(320 * DF2_XS),
            xtot: DevBuf::new(DF2_XS),
            ctx_pos_buf: DevBuf::new(1),
            draft_meta_buf: DevBuf::new(2),
            host_ctx_pos: Box::new([0]),
            host_draft_meta: Box::new([0, 0]),
        })
    }

    fn run_packed(&self, w: &PackedDev, x: *const f32, y: *mut f32, b: usize) {
        let xs = DF2_XS as i32;
        unsafe {
            hip::fk_had_quant(
                self.s,
                x,
                w.sign_in.ptr(),
                w.cols as i32,
                w.rot_in as i32,
                b as i32,
                self.xq.ptr(),
                self.xd.ptr(),
                self.xtot.ptr(),
                xs,
            );
            let mut b_off = 0usize;
            while b_off < b {
                let n = (b - b_off).min(16);
                hip::fk_packed(
                    self.s,
                    w.is_t6,
                    w.streams.ptr(),
                    w.s_row.ptr(),
                    w.unit,
                    self.xq.ptr(),
                    self.xd.ptr(),
                    self.xtot.ptr(),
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

    /// Store `m` newly accepted target tap rows from `taps` (`[5, tap_stride_rows, 2048]` on GPU 0)
    /// into the 5 layers' 2048-row sliding context KV rings, starting at absolute sequence
    /// position `pos0`.
    pub fn store_context(
        &mut self,
        taps: *const f32,
        tap_stride_rows: usize,
        m: usize,
        pos0: usize,
    ) {
        if m == 0 {
            return;
        }
        assert!(m <= DF2_XS);
        hip::set_device(self.dev);
        // The position upload below is async and reads `host_ctx_pos` at execution time, so
        // drain the stream first: a previous `store_context` call's copy must finish before
        // this one overwrites the value.
        hip::sync(self.s);
        self.host_ctx_pos[0] = i32::try_from(pos0).expect("drafter ctx_pos overflow");
        // SAFETY: `self.host_ctx_pos` is heap-pinned on `self`; the `hip::sync` above
        // guarantees the prior copy completed, and this buffer outlives the engine.
        unsafe {
            self.ctx_pos_buf
                .upload(self.host_ctx_pos.as_slice(), self.s)
        };
        unsafe {
            hip::fk_df2_cat5(
                self.s,
                taps,
                tap_stride_rows as i32,
                self.cat5.ptr(),
                m as i32,
            );
        }
        self.run_packed(&self.fc, self.cat5.ptr(), self.ax.ptr(), m);
        unsafe {
            hip::fk_df2_rms(
                self.s,
                self.ax.ptr(),
                self.hidden_norm.ptr(),
                self.axn.ptr(),
                HIDDEN as i32,
                m as i32,
                EPS,
            );
        }
        for i in 0..DF2_LAYERS {
            let l = &self.layers[i];
            self.run_packed(&l.k_proj, self.axn.ptr(), self.ck.ptr(), m);
            self.run_packed(&l.v_proj, self.axn.ptr(), self.cv.ptr(), m);
            unsafe {
                hip::fk_df2_hnr(
                    self.s,
                    self.ck.ptr(),
                    256,
                    l.k_norm.ptr(),
                    m as i32,
                    2,
                    self.ctx_pos_buf.ptr(),
                    EPS,
                );
                hip::fk_df2_ring_write(
                    self.s,
                    self.ck.ptr(),
                    self.kr[i].ptr(),
                    m as i32,
                    self.ctx_pos_buf.ptr(),
                );
                hip::fk_df2_ring_write(
                    self.s,
                    self.cv.ptr(),
                    self.vr[i].ptr(),
                    m as i32,
                    self.ctx_pos_buf.ptr(),
                );
            }
        }
    }

    fn launch_draft_hidden_kernels(&self, embed_u8: *const u8, embed_scale: *const u16) {
        let pos0_ptr = self.draft_meta_buf.ptr();
        // SAFETY: `draft_meta_buf` has 2 elements `[pos0, anchor_id]` on `self.dev`.
        let anchor_ptr = unsafe { pos0_ptr.add(1) };
        unsafe {
            hip::fk_df2_embed_block(
                self.s,
                embed_u8,
                embed_scale,
                anchor_ptr,
                DF2_MASK_ID,
                self.h.ptr(),
            );
        }
        for i in 0..DF2_LAYERS {
            let l = &self.layers[i];
            unsafe {
                hip::fk_df2_rms(
                    self.s,
                    self.h.ptr(),
                    l.input_ln.ptr(),
                    self.n_buf.ptr(),
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    EPS,
                );
                hip::fk_bf16_gemm(
                    self.s,
                    l.attn_conv_kp.ptr(),
                    self.n_buf.ptr(),
                    self.cf.ptr(),
                    512,
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    512,
                );
                hip::fk_df2_conv(
                    self.s,
                    self.n_buf.ptr(),
                    self.cf.ptr(),
                    l.attn_conv_base.ptr(),
                    0,
                    self.a_buf.ptr(),
                    0,
                );
            }
            self.run_packed(&l.q_proj, self.a_buf.ptr(), self.q_buf.ptr(), DF2_BLOCK);
            self.run_packed(&l.k_proj, self.a_buf.ptr(), self.bk_buf.ptr(), DF2_BLOCK);
            self.run_packed(&l.v_proj, self.a_buf.ptr(), self.bv_buf.ptr(), DF2_BLOCK);
            unsafe {
                hip::fk_df2_hnr(
                    self.s,
                    self.q_buf.ptr(),
                    2048,
                    l.q_norm.ptr(),
                    DF2_BLOCK as i32,
                    16,
                    pos0_ptr,
                    EPS,
                );
                hip::fk_df2_hnr(
                    self.s,
                    self.bk_buf.ptr(),
                    256,
                    l.k_norm.ptr(),
                    DF2_BLOCK as i32,
                    2,
                    pos0_ptr,
                    EPS,
                );
                hip::fk_df2_attn(
                    self.s,
                    self.q_buf.ptr(),
                    self.kr[i].ptr(),
                    self.vr[i].ptr(),
                    self.bk_buf.ptr(),
                    self.bv_buf.ptr(),
                    self.ao_buf.ptr(),
                    pos0_ptr,
                );
            }
            self.run_packed(&l.o_proj, self.ao_buf.ptr(), self.a_buf.ptr(), DF2_BLOCK);
            unsafe {
                hip::fk_df2_conv(
                    self.s,
                    self.a_buf.ptr(),
                    self.cf.ptr(),
                    l.attn_conv_base.ptr(),
                    1,
                    self.h.ptr(),
                    1,
                );

                hip::fk_df2_rms(
                    self.s,
                    self.h.ptr(),
                    l.post_ln.ptr(),
                    self.n_buf.ptr(),
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    EPS,
                );
                hip::fk_bf16_gemm(
                    self.s,
                    l.mlp_conv_kp.ptr(),
                    self.n_buf.ptr(),
                    self.cf.ptr(),
                    512,
                    HIDDEN as i32,
                    DF2_BLOCK as i32,
                    512,
                );
                hip::fk_df2_conv(
                    self.s,
                    self.n_buf.ptr(),
                    self.cf.ptr(),
                    l.mlp_conv_base.ptr(),
                    0,
                    self.a_buf.ptr(),
                    0,
                );
            }
            self.run_packed(&l.gate_proj, self.a_buf.ptr(), self.mg_buf.ptr(), DF2_BLOCK);
            self.run_packed(&l.up_proj, self.a_buf.ptr(), self.mu_buf.ptr(), DF2_BLOCK);
            unsafe {
                hip::fk_shared_swiglu(
                    self.s,
                    self.mg_buf.ptr(),
                    self.mu_buf.ptr(),
                    self.ma_buf.ptr(),
                    (DF2_BLOCK * DF2_FF) as i32,
                );
            }
            self.run_packed(&l.down_proj, self.ma_buf.ptr(), self.a_buf.ptr(), DF2_BLOCK);
            unsafe {
                hip::fk_df2_conv(
                    self.s,
                    self.a_buf.ptr(),
                    self.cf.ptr(),
                    l.mlp_conv_base.ptr(),
                    1,
                    self.h.ptr(),
                    1,
                );
            }
        }
        // Final plain RMSNorm on draft rows 1..8 -> h_draft [7, 2048]
        unsafe {
            hip::fk_df2_rms(
                self.s,
                self.h.ptr().add(HIDDEN),
                self.norm.ptr(),
                self.h_draft.ptr(),
                HIDDEN as i32,
                DF2_DRAFT_K as i32,
                EPS,
            );
        }
    }

    /// Run the 5-layer DFlash2 draft block for `(anchor_id, pos0)`, leaving normalized `[7, 2048]`
    /// hidden states in `self.h_draft` ready for the target's shared TP=2 `lm_head`.
    pub fn draft_hidden(
        &mut self,
        embed_u8: *const u8,
        embed_scale: *const u16,
        anchor_id: u32,
        pos0: usize,
    ) {
        hip::set_device(self.dev);
        self.host_draft_meta[0] = i32::try_from(pos0).expect("drafter pos0 overflow");
        self.host_draft_meta[1] = i32::try_from(anchor_id).expect("drafter anchor_id overflow");
        // SAFETY: `self.host_draft_meta` is heap-pinned on `self`; `draft_tokens` synchronizes
        // `self.s` before returning and before the next `draft_hidden` call or drop.
        unsafe {
            self.draft_meta_buf
                .upload(self.host_draft_meta.as_slice(), self.s);
        }

        let key = (embed_u8 as usize, embed_scale as usize);
        let needs_capture = !matches!(&self.draft_graph, Some((u, sc, _)) if (*u, *sc) == key);
        if needs_capture {
            hip::sync(self.s);
            // SAFETY: `self.s` is idle after `hip::sync(self.s)`; all drafter buffers outlive
            // `self.draft_graph` (which is declared first on `Self`), and `embed_u8`/`embed_scale`
            // belong to `QwenEngine::ranks[0]` which outlives `self`.
            let graph = unsafe {
                hip::CapturedGraph::capture(self.s, |_| {
                    self.launch_draft_hidden_kernels(embed_u8, embed_scale);
                })
            };
            self.draft_graph = Some((key.0, key.1, graph));
        }

        let (_, _, graph) = self
            .draft_graph
            .as_ref()
            .expect("draft graph captured above");
        // SAFETY: `self.draft_meta_buf` upload was queued earlier on `self.s`, and all captured
        // drafter and rank-0 embedding allocations remain live.
        unsafe { graph.launch(self.s) };
    }

    /// Run candidate selector + greedy path walk on merged global top-16 `(cand, unary)` -> 7 draft tokens.
    pub fn select_drafts(&self, anchor_id: u32, cand: &[i32], unary: &[f32]) -> [u32; DF2_DRAFT_K] {
        hip::set_device(self.dev);
        let mut out_i32 = [0i32; DF2_DRAFT_K];
        unsafe {
            self.sel_cand.upload(cand, self.s);
            self.sel_unary.upload(unary, self.s);
            hip::fk_bf16_gemm(
                self.s,
                self.sel_hidden_proj.ptr(),
                self.h_draft.ptr(),
                self.sel_h.ptr(),
                256,
                HIDDEN as i32,
                DF2_DRAFT_K as i32,
                256,
            );
            hip::fk_df2_selector_score(
                self.s,
                self.sel_pred_cb.ptr(),
                self.sel_succ_cb.ptr(),
                self.sel_cand.ptr(),
                self.sel_unary.ptr(),
                self.sel_h.ptr(),
                anchor_id as i32,
                self.sel_scores.ptr(),
            );
            hip::fk_df2_walk(
                self.s,
                self.sel_scores.ptr(),
                self.sel_cand.ptr(),
                self.draft_ids.ptr(),
            );
            self.draft_ids.download(&mut out_i32, self.s);
            hip::sync(self.s);
        }
        let mut out = [0u32; DF2_DRAFT_K];
        for i in 0..DF2_DRAFT_K {
            out[i] = out_i32[i] as u32;
        }
        out
    }
}

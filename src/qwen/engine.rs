//! Qwen-family FITQ GPU inference engine (prefill + decode + score + debug dumps).

use std::collections::BTreeMap;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use crate::fitq::Fitq;
use crate::hip::{self, DevBuf, FinegrainedBuf, Stream};
use crate::qwen::dflash::{DF2_BLOCK, DF2_DRAFT_K, DF2_TAP_LAYERS, DFlash2Drafter};
use crate::qwen::geom::{QwenGeom, ShardPlan};
use crate::qwen::weights::{
    AttnWeights, HcWeights, Plain8Dev, Qwen4RankWeights, load_all_ranks, load_ple_hash_meta,
};
use crate::qwen::{
    EOS_ID, EPS, GDN_D, HC_DIM, HC_RANK, HIDDEN, IDX_BUDGET, IDX_DIM, IDX_GROUP, IDX_HEADS,
    IDX_NGROUPS, IDX_QK_OUT, MOE_INTER, N_EXPERTS, N_LAYERS, PLE_HEADS, PLE_SHARD_ROWS, PleHasher,
    QSA_D, SHARED_INTER, TOP_K, VOCAB, is_qsa_layer,
};
use crate::sched::{RowOut, ServeBackend};

const MAX_BATCH: usize = 64;

struct P2pRank {
    scratch: FinegrainedBuf<f32>,
    flags: FinegrainedBuf<u64>,
    seq_ctrs: DevBuf<u32>,
    peer_scratch: [*mut f32; 2],
    peer_flags: [*mut u64; 2],
}

struct RankState {
    dev: usize,
    s: Stream,
    w: Qwen4RankWeights,
    // Recurrent + KV states (single sequence for Stage 2; slot-indexed in Stage 3)
    ple_conv_state: DevBuf<f32>,             // [9 * 8192]
    gdn_conv_states: Vec<DevBuf<f32>>,       // per GDN layer: [3 * 4096]
    gdn_states: Vec<DevBuf<f32>>,            // per GDN layer: [16 * 128 * 128]
    qsa_kc: Vec<DevBuf<u16>>,                // per QSA layer: [max_ctx * 1 * 256] fp16
    qsa_vc: Vec<DevBuf<u16>>,                // per QSA layer: [max_ctx * 1 * 256] fp16
    idx_kc: Vec<DevBuf<u16>>, // per QSA layer: [max_groups * 128] fp16 compressed indexer keys
    idx_k_tail: Vec<DevBuf<f32>>, // per QSA layer: [4 * 128] fp32 partial-group accumulator
    verify_idx_tail_steps: Vec<DevBuf<f32>>, // per QSA layer: [DF2_BLOCK * 4 * 128] verify snapshots
    // Scratch buffers (sized for MAX_BATCH)
    tok_buf: DevBuf<i32>,
    ple_row_ids: DevBuf<i64>,
    h4: DevBuf<f32>,        // [B, 8192]
    hc_normed: DevBuf<f32>, // [B, 8192]
    hc_scaled: DevBuf<f32>, // [B, 8192]
    hc_lora: DevBuf<f32>,   // [B, 256]
    hc_mix_w: DevBuf<f32>,  // [B, 8192]
    hc_inj: DevBuf<f32>,    // [B, 4]
    mixed: DevBuf<f32>,     // [B, 2048]
    ple_emb: DevBuf<f32>,   // [B, 2048]
    ple_key: DevBuf<f32>,   // [B, 8192]
    ple_val: DevBuf<f32>,   // [B, 2048]
    ple_gv: DevBuf<f32>,    // [B, 8192]
    ple_gvn: DevBuf<f32>,   // [B, 8192]
    // Attention scratch
    qkv_in: DevBuf<f32>,         // [B, 6144] (GDN fused qkv+z or QSA qg)
    qkv_out: DevBuf<f32>,        // [B, 4096] (GDN conv out)
    q_rot: DevBuf<f32>,          // [B, 2048] (QSA q_rot)
    ab_buf: DevBuf<f32>,         // [B, 32] (GDN fused a+b)
    kv_buf: DevBuf<f32>,         // [B, 512] (QSA fused k+v)
    idx_qk: DevBuf<f32>,         // [B, 640] indexer qk GEMM out
    idx_q: DevBuf<f32>,          // [B, 4 * 128] normed + roped indexer queries
    idx_k_raw: DevBuf<f32>,      // [B, 128] raw indexer keys
    idx_scores: DevBuf<f32>,     // [B, idx_score_stride] group scores (stride = max_ctx/4)
    idx_sel: Vec<DevBuf<i32>>,   // per QSA layer: [B, IDX_NGROUPS] selected group ids (-1 padded)
    idx_sel_n: Vec<DevBuf<i32>>, // per QSA layer: [B] selected group count per row
    idx_pm: DevBuf<f32>,         // [B * hq_local * 8] split-K softmax maxes
    idx_pl: DevBuf<f32>,         // [B * hq_local * 8] split-K softmax sums
    idx_pacc: DevBuf<f32>,       // [B * hq_local * 8 * 256] split-K accumulators
    idx_score_stride: usize,     // max_ctx/4: scores row stride (all complete groups)
    attn_core: DevBuf<f32>,      // [B, 2048]
    own_out: DevBuf<f32>,        // [B, 2048]
    p2p: P2pRank,
    // Quantization scratch (for K up to 8192 -> 256 blocks, xs = MAX_BATCH * TOP_K = 512)
    xq: DevBuf<i8>,
    xd: DevBuf<f32>,
    xtot: DevBuf<f32>,
    // MoE scratch
    router_logits: DevBuf<f32>, // [B, 256]
    moe_tok_idx: DevBuf<i32>,   // [B * 8]
    moe_pair_idx: DevBuf<i32>,  // [0, 1, ..., B*8-1] constant
    moe_exp_ids: DevBuf<i32>,   // [B * 8]
    moe_weights: DevBuf<f32>,   // [B * 8]
    moe_n_groups: DevBuf<i32>,  // [1]
    moe_grp_exp: DevBuf<i32>,   // [B * 8]
    moe_grp_cnt: DevBuf<i32>,   // [B * 8]
    moe_grp_pairs: DevBuf<i32>, // [B * 8 * 16]
    moe_grp_toks: DevBuf<i32>,  // [B * 8 * 16]
    moe_gu_y: DevBuf<f32>,      // [B * 8, 512]
    moe_dn_y: DevBuf<f32>,      // [B * 8, 2048]
    sh_act: DevBuf<f32>,        // [B, 256]
    sh_gsc: DevBuf<f32>,        // [B, 1]
    // Logits scratch: [MAX_BATCH, vocab_n] -> allocate for 1 token or small chunks
    logits: DevBuf<f32>, // [MAX_BATCH, 124160] = 31.8 MB
    best: DevBuf<i32>,   // [MAX_BATCH * 2]
    err: DevBuf<i32>,
    // Speculative verification snapshots & DFlash2 taps / top-16 scratch
    verify_ple_gvn: DevBuf<f32>,         // [DF2_BLOCK * HC_DIM]
    verify_gdn_qkv: Vec<DevBuf<f32>>,    // per GDN layer: [DF2_BLOCK * 6144]
    verify_gdn_states: Vec<DevBuf<f32>>, // per GDN layer: [DF2_BLOCK * 16 * 128 * 128]
    tap_buf: DevBuf<f32>,                // [5 * MAX_BATCH * HIDDEN] (used on rank 0)
    top16_part_i: DevBuf<i32>,           // [DF2_DRAFT_K * 256]
    top16_part_v: DevBuf<f32>,           // [DF2_DRAFT_K * 256]
    top16_cand: DevBuf<i32>,             // [DF2_DRAFT_K * 16]
    top16_unary: DevBuf<f32>,            // [DF2_DRAFT_K * 16]
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        // Synchronize every rank's stream before dropping any rank's BAR1 `FinegrainedBuf` so no
        // peer GPU stream can DMA into freed fine-grained VRAM during sequential Vec teardown.
        self.sync_all();
        for r in &self.ranks {
            hip::set_device(r.dev);
            // SAFETY: `self.sync_all()` above drained `r.s`, and field drops (`DevBuf` /
            // `FinegrainedBuf`) only call synchronous `hipFree` without touching `r.s`.
            unsafe { hip::stream_destroy(r.s) };
        }
    }
}

pub struct Qwen4Engine {
    ranks: Vec<RankState>,
    #[allow(dead_code)] // geometry retained for the forward-pass family branches
    geom: QwenGeom,
    #[allow(dead_code)] // tensor-parallel size; retained for per-rank bookkeeping
    tp: usize,
    ple_hasher: PleHasher,
    drafter: Option<DFlash2Drafter>,
    last_verify_tokens: Vec<u32>,
    pos: usize,
    max_ctx: usize,
}

impl Qwen4Engine {
    pub fn load(model_dir: &Path, max_ctx: usize, tp: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let n_dev = hip::init();
        if tp == 0 {
            return Err("tp must be >= 1".into());
        }
        if n_dev < tp {
            return Err(format!("requested TP={tp} but only {n_dev} GPUs visible"));
        }
        let devs: Vec<usize> = (0..tp).collect();
        hip::enable_peer_mesh(&devs)?;

        let fq = Fitq::open(model_dir)?;
        let geom = QwenGeom::load(model_dir)?;
        geom.validate(&fq)?;
        let ple_meta = load_ple_hash_meta(&fq)?;
        let loaded = load_all_ranks(&fq, &geom, &devs)?;

        let xs = MAX_BATCH * TOP_K;
        let pair_iota: Vec<i32> = (0..xs as i32).collect();

        let mut ranks = Vec::with_capacity(tp);
        for (rank, (dev, s, w)) in loaded.into_iter().enumerate() {
            hip::set_device(dev);
            let plan = ShardPlan::new(&geom, tp, rank);
            let mut gdn_conv_states = Vec::new();
            let mut gdn_states = Vec::new();
            let mut verify_gdn_qkv = Vec::new();
            let mut verify_gdn_states = Vec::new();
            let mut qsa_kc = Vec::new();
            let mut qsa_vc = Vec::new();
            let mut idx_kc = Vec::new();
            let mut idx_k_tail = Vec::new();
            let mut verify_idx_tail_steps = Vec::new();
            let mut idx_sel = Vec::new();
            let mut idx_sel_n = Vec::new();
            let max_groups = max_ctx.div_ceil(IDX_GROUP);
            for l in 0..geom.n_layers {
                if geom.is_full_attn(l) {
                    let hkv = plan.attn_kv_heads;
                    qsa_kc.push(DevBuf::zeroed(max_ctx * hkv * QSA_D, s));
                    qsa_vc.push(DevBuf::zeroed(max_ctx * hkv * QSA_D, s));
                    idx_kc.push(DevBuf::zeroed(max_groups * IDX_DIM, s));
                    idx_k_tail.push(DevBuf::zeroed(IDX_GROUP * IDX_DIM, s));
                    verify_idx_tail_steps.push(DevBuf::new(DF2_BLOCK * IDX_GROUP * IDX_DIM));
                    idx_sel.push(DevBuf::new(MAX_BATCH * IDX_NGROUPS));
                    idx_sel_n.push(DevBuf::new(MAX_BATCH));
                } else {
                    let conv_dim = (2 * plan.gdn_key_heads + plan.gdn_value_heads) * GDN_D;
                    let qkvz_dim = conv_dim + plan.gdn_value_heads * GDN_D;
                    gdn_conv_states.push(DevBuf::zeroed(3 * conv_dim, s));
                    gdn_states.push(DevBuf::zeroed(plan.gdn_value_heads * GDN_D * GDN_D, s));
                    verify_gdn_qkv.push(DevBuf::new(DF2_BLOCK * qkvz_dim));
                    verify_gdn_states.push(DevBuf::new(
                        DF2_BLOCK * plan.gdn_value_heads * GDN_D * GDN_D,
                    ));
                }
            }
            let vocab_n = w.vocab_n;
            let rs = RankState {
                dev,
                s,
                w,
                ple_conv_state: DevBuf::zeroed(9 * HC_DIM, s),
                gdn_conv_states,
                gdn_states,
                qsa_kc,
                qsa_vc,
                idx_kc,
                idx_k_tail,
                verify_idx_tail_steps,
                tok_buf: DevBuf::new(MAX_BATCH),
                ple_row_ids: DevBuf::new(MAX_BATCH * PLE_HEADS),
                h4: DevBuf::new(MAX_BATCH * HC_DIM),
                hc_normed: DevBuf::new(MAX_BATCH * HC_DIM),
                hc_scaled: DevBuf::new(MAX_BATCH * HC_DIM),
                hc_lora: DevBuf::new(MAX_BATCH * HC_RANK),
                hc_mix_w: DevBuf::new(MAX_BATCH * HC_DIM),
                hc_inj: DevBuf::new(MAX_BATCH * 4),
                mixed: DevBuf::new(MAX_BATCH * HIDDEN),
                ple_emb: DevBuf::new(MAX_BATCH * HIDDEN),
                ple_key: DevBuf::new(MAX_BATCH * HC_DIM),
                ple_val: DevBuf::new(MAX_BATCH * HIDDEN),
                ple_gv: DevBuf::new(MAX_BATCH * HC_DIM),
                ple_gvn: DevBuf::new(MAX_BATCH * HC_DIM),
                qkv_in: DevBuf::new(
                    MAX_BATCH
                        * ((2 * plan.gdn_key_heads + 2 * plan.gdn_value_heads) * GDN_D)
                            .max(plan.attn_heads * 2 * QSA_D),
                ),
                qkv_out: DevBuf::new(
                    MAX_BATCH * (2 * plan.gdn_key_heads + plan.gdn_value_heads) * GDN_D,
                ),
                q_rot: DevBuf::new(MAX_BATCH * plan.attn_heads * QSA_D),
                ab_buf: DevBuf::new(MAX_BATCH * 2 * plan.gdn_value_heads),
                kv_buf: DevBuf::new(MAX_BATCH * 2 * plan.attn_kv_heads * QSA_D),
                idx_qk: DevBuf::new(MAX_BATCH * IDX_QK_OUT),
                idx_q: DevBuf::new(MAX_BATCH * IDX_HEADS * IDX_DIM),
                idx_k_raw: DevBuf::new(MAX_BATCH * IDX_DIM),
                idx_scores: DevBuf::new(MAX_BATCH * max_groups),
                idx_sel,
                idx_sel_n,
                idx_pm: DevBuf::new(MAX_BATCH * plan.attn_heads * 8),
                idx_pl: DevBuf::new(MAX_BATCH * plan.attn_heads * 8),
                idx_pacc: DevBuf::new(MAX_BATCH * plan.attn_heads * 8 * QSA_D),
                idx_score_stride: max_groups,
                attn_core: DevBuf::new(MAX_BATCH * plan.attn_heads * QSA_D),
                own_out: DevBuf::new(MAX_BATCH * HIDDEN),
                p2p: P2pRank {
                    scratch: FinegrainedBuf::zeroed(hip::p2p_scratch_len(tp), s),
                    flags: FinegrainedBuf::zeroed(hip::p2p_flags_len(tp), s),
                    seq_ctrs: DevBuf::zeroed(hip::P2P_MAX_BLOCKS, s),
                    peer_scratch: [ptr::null_mut(); 2],
                    peer_flags: [ptr::null_mut(); 2],
                },
                xq: DevBuf::new(256 * xs * 32),
                xd: DevBuf::new(256 * xs),
                xtot: DevBuf::new(xs),
                router_logits: DevBuf::new(MAX_BATCH * N_EXPERTS),
                moe_tok_idx: DevBuf::new(xs),
                moe_pair_idx: DevBuf::from_slice(&pair_iota, s),
                moe_exp_ids: DevBuf::new(xs),
                moe_weights: DevBuf::new(xs),
                moe_n_groups: DevBuf::new(1),
                moe_grp_exp: DevBuf::new(xs),
                moe_grp_cnt: DevBuf::new(xs),
                moe_grp_pairs: DevBuf::new(xs * 16),
                moe_grp_toks: DevBuf::new(xs * 16),
                moe_gu_y: DevBuf::new(xs * MOE_INTER),
                moe_dn_y: DevBuf::new(xs * HIDDEN),
                sh_act: DevBuf::new(MAX_BATCH * SHARED_INTER),
                sh_gsc: DevBuf::new(MAX_BATCH),
                logits: DevBuf::new(MAX_BATCH * vocab_n),
                best: DevBuf::new(MAX_BATCH * 2),
                err: DevBuf::zeroed(1, s),
                verify_ple_gvn: DevBuf::new(DF2_BLOCK * HC_DIM),
                verify_gdn_qkv,
                verify_gdn_states,
                tap_buf: DevBuf::new(5 * MAX_BATCH * HIDDEN),
                top16_part_i: DevBuf::new(DF2_DRAFT_K * 256),
                top16_part_v: DevBuf::new(DF2_DRAFT_K * 256),
                top16_cand: DevBuf::new(DF2_DRAFT_K * 16),
                top16_unary: DevBuf::new(DF2_DRAFT_K * 16),
            };
            hip::sync(s);
            ranks.push(rs);
        }

        let scratch_ptrs: Vec<*mut f32> = ranks.iter().map(|r| r.p2p.scratch.ptr()).collect();
        let flag_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.p2p.flags.ptr()).collect();
        for (i, r) in ranks.iter_mut().enumerate() {
            let mut slot = 0;
            for peer in 0..tp {
                if peer != i {
                    r.p2p.peer_scratch[slot] = scratch_ptrs[peer];
                    r.p2p.peer_flags[slot] = flag_ptrs[peer];
                    slot += 1;
                }
            }
        }

        hip::set_device(0);
        let (free0, tot0) = hip::mem_info();
        let mut mem_msg = format!(
            "qwen: loaded in {:.2}s (GPU0 {:.2}/{:.2} GiB free)",
            t0.elapsed().as_secs_f64(),
            free0 as f64 / (1u64 << 30) as f64,
            tot0 as f64 / (1u64 << 30) as f64,
        );
        for dev in 1..tp {
            hip::set_device(dev);
            let (free, tot) = hip::mem_info();
            mem_msg.push_str(&format!(
                ", GPU{dev} {:.2}/{:.2} GiB free",
                free as f64 / (1u64 << 30) as f64,
                tot as f64 / (1u64 << 30) as f64
            ));
        }
        eprintln!("{mem_msg}");

        Ok(Self {
            ranks,
            geom,
            tp,
            ple_hasher: PleHasher::new(ple_meta.mult, ple_meta.sizes, ple_meta.offs, EOS_ID),
            drafter: None,
            last_verify_tokens: Vec::new(),
            pos: 0,
            max_ctx,
        })
    }

    pub fn load_drafter(&mut self, drafter_path: &Path) -> Result<(), String> {
        let dr = DFlash2Drafter::load(drafter_path, self.ranks[0].dev, self.ranks[0].s)?;
        self.drafter = Some(dr);
        Ok(())
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn reset(&mut self) {
        self.sync_all();
        for r in &self.ranks {
            hip::set_device(r.dev);
            r.ple_conv_state.zero(r.s);
            for b in &r.gdn_conv_states {
                b.zero(r.s);
            }
            for b in &r.gdn_states {
                b.zero(r.s);
            }
            for b in &r.idx_k_tail {
                b.zero(r.s);
            }
            r.p2p.flags.zero(r.s);
            r.p2p.seq_ctrs.zero(r.s);
            r.err.zero(r.s);
        }
        self.sync_all();
        self.ple_hasher.reset();
        if let Some(dr) = &mut self.drafter {
            dr.reset();
        }
        self.pos = 0;
    }

    fn sync_all(&self) {
        for r in &self.ranks {
            hip::set_device(r.dev);
            hip::sync(r.s);
        }
    }

    fn reset_p2p_state(&self) {
        self.sync_all();
        for r in &self.ranks {
            hip::set_device(r.dev);
            r.p2p.flags.zero(r.s);
            r.p2p.seq_ctrs.zero(r.s);
            r.err.zero(r.s);
        }
        self.sync_all();
    }

    fn check_p2p_err(&self) -> Result<(), String> {
        let mut timed_out_dev = None;
        for r in &self.ranks {
            hip::set_device(r.dev);
            let mut err = [0i32; 1];
            // SAFETY: `err` remains live and unaccessed until `hip::sync(r.s)` below.
            unsafe { r.err.download(&mut err, r.s) };
            hip::sync(r.s);
            if err[0] != 0 && timed_out_dev.is_none() {
                timed_out_dev = Some(r.dev);
            }
        }
        if let Some(dev) = timed_out_dev {
            self.reset_p2p_state();
            return Err(format!("BAR1 P2P allreduce timed out on GPU {dev}"));
        }
        Ok(())
    }

    fn allreduce_ple_inplace(&self, b: usize) {
        assert!(b <= MAX_BATCH);
        let elems = b * HIDDEN;
        assert!(
            elems.is_multiple_of(4),
            "PLE allreduce element count {elems} must be a multiple of 4"
        );
        let n_elems = i32::try_from(elems).expect("PLE allreduce size overflow");
        let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
        for (i, r) in self.ranks.iter().enumerate() {
            hip::set_device(r.dev);
            // SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime and
            // `enable_peer_mesh` verified cross-GPU access before allocating `P2pRank`.
            unsafe {
                hip::fk_p2p_allreduce(
                    r.s,
                    r.ple_emb.ptr(),
                    ptr::null(),
                    r.ple_emb.ptr(),
                    r.p2p.scratch.ptr(),
                    r.p2p.flags.ptr(),
                    r.p2p.seq_ctrs.ptr(),
                    r.p2p.peer_scratch[0],
                    r.p2p.peer_flags[0],
                    r.p2p.peer_scratch[1],
                    r.p2p.peer_flags[1],
                    n_elems,
                    i32::try_from(i).expect("rank index overflow"),
                    tp,
                    hip::P2P_DEFAULT_SPIN,
                    r.err.ptr(),
                );
            }
        }
    }

    fn exchange_and_inject(&self, b: usize) {
        const {
            assert!(
                HIDDEN.is_multiple_of(4) && HIDDEN >= 4 && HIDDEN <= hip::P2P_CHUNK_ELEMS,
                "HIDDEN must be a 4-aligned vector width fitting in P2P_CHUNK_ELEMS"
            );
        }
        assert!(b <= MAX_BATCH);
        let b_i32 = i32::try_from(b).expect("batch size overflow");
        let hidden_i32 = i32::try_from(HIDDEN).expect("hidden size overflow");
        let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
        for (i, r) in self.ranks.iter().enumerate() {
            hip::set_device(r.dev);
            // SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime and
            // `enable_peer_mesh` verified cross-GPU access before allocating `P2pRank`.
            unsafe {
                hip::fk_p2p_allreduce_hc_inject(
                    r.s,
                    r.own_out.ptr(),
                    r.h4.ptr(),
                    r.hc_inj.ptr(),
                    r.p2p.scratch.ptr(),
                    r.p2p.flags.ptr(),
                    r.p2p.seq_ctrs.ptr(),
                    r.p2p.peer_scratch[0],
                    r.p2p.peer_flags[0],
                    r.p2p.peer_scratch[1],
                    r.p2p.peer_flags[1],
                    b_i32,
                    hidden_i32,
                    i32::try_from(i).expect("rank index overflow"),
                    tp,
                    hip::P2P_DEFAULT_SPIN,
                    r.err.ptr(),
                );
            }
        }
    }

    fn run_plain8(
        r: &RankState,
        w: &Plain8Dev,
        x: *const f32,
        y: *mut f32,
        b: usize,
        quantize: bool,
    ) {
        let xs = (MAX_BATCH * TOP_K) as i32;
        unsafe {
            if quantize {
                let sptr = w.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
                hip::fk_had_quant(
                    r.s,
                    x,
                    sptr,
                    w.cols as i32,
                    w.rot_in as i32,
                    b as i32,
                    r.xq.ptr(),
                    r.xd.ptr(),
                    r.xtot.ptr(),
                    xs,
                );
            }
            let mut b_off = 0usize;
            while b_off < b {
                let n = (b - b_off).min(16);
                hip::fk_plain8_tiled(
                    r.s,
                    w.u8_w.ptr(),
                    w.s_row.ptr(),
                    r.xq.ptr(),
                    r.xd.ptr(),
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
            if w.rot_out == 128 {
                let optr = w.out_signs.as_ref().map_or(std::ptr::null(), |b| b.ptr());
                hip::fk_had_out128(r.s, y, optr, w.rows as i32, b as i32, w.rows as i32);
            }
        }
    }

    fn run_hc_mix(r: &RankState, hc: &HcWeights, b: usize) {
        let xs = (MAX_BATCH * TOP_K) as i32;
        unsafe {
            let down_sin = hc
                .w_down
                .sign_in
                .as_ref()
                .map_or(std::ptr::null(), |b| b.ptr());
            let down_sout = hc
                .w_down
                .out_signs
                .as_ref()
                .map_or(std::ptr::null(), |b| b.ptr());
            let up_sin = hc
                .w_up
                .sign_in
                .as_ref()
                .map_or(std::ptr::null(), |b| b.ptr());
            let up_sout = hc
                .w_up
                .out_signs
                .as_ref()
                .map_or(std::ptr::null(), |b| b.ptr());
            // 1. Fused hc_norm + scaled + w_inject + sign_in + H_8192 + int8 quant
            hip::fk_hc_norm_quant_inject(
                r.s,
                r.h4.ptr(),
                hc.hc_norm.ptr(),
                hc.w_inject.ptr(),
                down_sin,
                r.hc_normed.ptr(),
                r.hc_inj.ptr(),
                r.xq.ptr(),
                r.xd.ptr(),
                r.xtot.ptr(),
                xs,
                b as i32,
            );
            // 2. Vectorized sdot4 plain8 w_down [256, 8192] (64 blocks x 4 waves -> saturates all 64 CUs)
            hip::fk_plain8_sdot4(
                r.s,
                hc.w_down.u8_w.ptr(),
                hc.w_down.s_row.ptr(),
                r.xq.ptr(),
                r.xd.ptr(),
                xs,
                r.hc_lora.ptr(),
                HC_RANK as i32,
                HC_DIM as i32,
                b as i32,
                HC_RANK as i32,
            );
            // 3. Fused H_128 unrot + SiLU + w_up sign_in + H_256 + int8 quant
            hip::fk_hc_lora_act_quant(
                r.s,
                r.hc_lora.ptr(),
                down_sout,
                up_sin,
                r.xq.ptr(),
                r.xd.ptr(),
                r.xtot.ptr(),
                xs,
                b as i32,
            );
            // 4. Fused w_up [8192, 256] + H_128 unrot + sigmoid + hc_mix_combine -> mixed [B, 2048]
            hip::fk_hc_up_combine(
                r.s,
                hc.w_up.u8_w.ptr(),
                hc.w_up.s_row.ptr(),
                up_sout,
                r.xq.ptr(),
                r.xd.ptr(),
                xs,
                r.hc_normed.ptr(),
                r.mixed.ptr(),
                b as i32,
            );
        }
    }

    fn dump_buf(r: &RankState, buf: &DevBuf<f32>, len: usize) -> Vec<f32> {
        hip::set_device(r.dev);
        let mut v = vec![0.0f32; len];
        unsafe { buf.download(&mut v, r.s) };
        hip::sync(r.s);
        v
    }

    /// Selected group ids for row `row` of the QSA attention at absolute layer `l`
    /// (rank 0) plus the selected count. Test/debug only: reads the last forward's selection scratch.
    #[cfg(test)]
    pub fn qsa_sel_debug(&self, l: usize, row: usize) -> (Vec<i32>, i32) {
        let slot = l / IDX_GROUP;
        let r = &self.ranks[0];
        hip::set_device(r.dev);
        let mut sel = vec![0i32; MAX_BATCH * IDX_NGROUPS];
        let mut n = vec![0i32; MAX_BATCH];
        // SAFETY: idx_sel and idx_sel_n are sized for MAX_BATCH * IDX_NGROUPS and MAX_BATCH on r.dev.
        unsafe {
            r.idx_sel[slot].download(&mut sel, r.s);
            r.idx_sel_n[slot].download(&mut n, r.s);
        }
        hip::sync(r.s);
        let start = row * IDX_NGROUPS;
        (sel[start..start + IDX_NGROUPS].to_vec(), n[row])
    }

    /// Compressed indexer keys for the QSA attention at absolute layer `l` (rank 0):
    /// first `n_groups` groups x 128 fp16.
    #[cfg(test)]
    pub fn qsa_idx_kc_debug(&self, l: usize, n_groups: usize) -> Vec<u16> {
        let slot = l / IDX_GROUP;
        let r = &self.ranks[0];
        hip::set_device(r.dev);
        let n = n_groups * IDX_DIM;
        let mut v = vec![0u16; n];
        unsafe { r.idx_kc[slot].download(&mut v, r.s) };
        hip::sync(r.s);
        v
    }

    /// Run one chunk (`1 <= tokens.len() <= MAX_BATCH`) through all 40 layers + final mixer +
    /// lm_head. Returns full `[B, VOCAB]` logits when `want_logits` is true.
    pub fn forward_chunk(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let capture_taps = self.drafter.is_some();
        let res = self.forward_inner(tokens, want_logits, true, capture_taps, dumps)?;
        if let Some(dr) = &mut self.drafter {
            dr.store_context(self.ranks[0].tap_buf.ptr(), MAX_BATCH, tokens.len());
        }
        self.pos += tokens.len();
        Ok(res)
    }

    /// Run a rollback-safe speculative verification block (`1 <= tokens.len() <= DF2_BLOCK`).
    /// Does NOT advance `self.pos` or commit PLE/GDN states; call `commit_verify` afterwards.
    pub fn verify_block(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        if tokens.is_empty() || tokens.len() > DF2_BLOCK {
            return Err(format!(
                "verify block len {} out of 1..={DF2_BLOCK}",
                tokens.len()
            ));
        }
        let capture_taps = self.drafter.is_some();
        let (am, _) = self.forward_inner(tokens, false, false, capture_taps, None)?;
        Ok(am)
    }

    /// Commit the first `n_accept` (`1..=tokens.len()`) tokens of the last `verify_block` call.
    pub fn commit_verify(&mut self, tokens: &[u32], n_accept: usize) {
        assert!((1..=tokens.len().min(DF2_BLOCK)).contains(&n_accept));
        let pos0 = self.pos;
        let _ = self.ple_hasher.hash_tokens(&tokens[..n_accept], true);

        for r in &self.ranks {
            hip::set_device(r.dev);
            // Per-rank GDN geometry from this rank's sharded weights.
            let gdn_dims: Vec<(usize, usize)> =
                r.w.layers
                    .iter()
                    .filter_map(|lw| match &lw.attn {
                        AttnWeights::Gdn(g) => Some((g.hk_local, g.hv_local)),
                        _ => None,
                    })
                    .collect();
            unsafe {
                hip::fk_commit_conv_ring(
                    r.s,
                    r.ple_conv_state.ptr(),
                    r.verify_ple_gvn.ptr(),
                    HC_DIM as i32,
                    HC_DIM as i32,
                    9,
                    pos0 as i32,
                    n_accept as i32,
                );
                for (i, &(hk, hv)) in gdn_dims.iter().enumerate() {
                    let state_elems = hv * GDN_D * GDN_D;
                    let conv_dim = (2 * hk + hv) * GDN_D;
                    let src_stride = conv_dim + hv * GDN_D;
                    hip::fk_commit_conv_ring(
                        r.s,
                        r.gdn_conv_states[i].ptr(),
                        r.verify_gdn_qkv[i].ptr(),
                        conv_dim as i32,
                        src_stride as i32,
                        3,
                        pos0 as i32,
                        n_accept as i32,
                    );
                    hip::copy_d2d(
                        r.gdn_states[i].ptr(),
                        r.verify_gdn_states[i]
                            .ptr()
                            .add((n_accept - 1) * state_elems),
                        state_elems,
                        r.s,
                    );
                }
                let tail_elems = IDX_GROUP * IDX_DIM;
                // SAFETY: n_accept is in 1..=DF2_BLOCK; verify_idx_tail_steps[i] holds DF2_BLOCK
                // consecutive post-step [4, 128] tail snapshots written during verify_block.
                for i in 0..r.idx_k_tail.len() {
                    hip::copy_d2d(
                        r.idx_k_tail[i].ptr(),
                        r.verify_idx_tail_steps[i]
                            .ptr()
                            .add((n_accept - 1) * tail_elems),
                        tail_elems,
                        r.s,
                    );
                }
            }
        }
        if let Some(dr) = &mut self.drafter {
            dr.store_context(self.ranks[0].tap_buf.ptr(), MAX_BATCH, n_accept);
        }
        self.pos += n_accept;
    }

    /// Run the DFlash2 drafter for `anchor`, returning up to `n` draft tokens (max 7).
    pub fn draft_tokens(&self, anchor: u32, n: usize) -> Vec<u32> {
        let Some(dr) = self.drafter.as_ref() else {
            return Vec::new();
        };
        let n = n.min(DF2_DRAFT_K);
        if n == 0 {
            return Vec::new();
        }
        let pos0 = self.pos;
        dr.draft_hidden(
            self.ranks[0].w.embed_u8.ptr(),
            self.ranks[0].w.embed_scale.ptr(),
            anchor,
            pos0,
        );
        hip::set_device(self.ranks[0].dev);
        unsafe {
            hip::copy_peer(
                self.ranks[1].mixed.ptr(),
                self.ranks[1].dev,
                dr.h_draft.ptr(),
                self.ranks[0].dev,
                DF2_DRAFT_K * HIDDEN,
                self.ranks[0].s,
            );
        }
        hip::sync(self.ranks[0].s);

        let h_draft_ptr0 = dr.h_draft.ptr();
        for (ri, r) in self.ranks.iter().enumerate() {
            hip::set_device(r.dev);
            let x_ptr = if ri == 0 { h_draft_ptr0 } else { r.mixed.ptr() };
            Self::run_plain8(r, &r.w.lm_head, x_ptr, r.logits.ptr(), DF2_DRAFT_K, true);
            unsafe {
                hip::fk_df2_top16(
                    r.s,
                    r.logits.ptr(),
                    DF2_DRAFT_K as i32,
                    r.w.vocab_n as i32,
                    r.w.vocab0 as i32,
                    r.top16_part_i.ptr(),
                    r.top16_part_v.ptr(),
                    r.top16_cand.ptr(),
                    r.top16_unary.ptr(),
                );
            }
        }

        let mut c0 = vec![0i32; DF2_DRAFT_K * 16];
        let mut u0 = vec![0.0f32; DF2_DRAFT_K * 16];
        let mut c1 = vec![0i32; DF2_DRAFT_K * 16];
        let mut u1 = vec![0.0f32; DF2_DRAFT_K * 16];
        for (ri, r) in self.ranks.iter().enumerate() {
            hip::set_device(r.dev);
            unsafe {
                if ri == 0 {
                    r.top16_cand.download(&mut c0, r.s);
                    r.top16_unary.download(&mut u0, r.s);
                } else {
                    r.top16_cand.download(&mut c1, r.s);
                    r.top16_unary.download(&mut u1, r.s);
                }
            }
            hip::sync(r.s);
        }

        let mut cand = vec![0i32; DF2_DRAFT_K * 16];
        let mut unary = vec![0.0f32; DF2_DRAFT_K * 16];
        for l in 0..DF2_DRAFT_K {
            let mut merged: [(f32, i32); 32] = [(f32::NEG_INFINITY, i32::MAX); 32];
            for j in 0..16 {
                merged[j] = (u0[l * 16 + j], c0[l * 16 + j]);
                merged[16 + j] = (u1[l * 16 + j], c1[l * 16 + j]);
            }
            merged.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for j in 0..16 {
                unary[l * 16 + j] = merged[j].0;
                cand[l * 16 + j] = merged[j].1;
            }
        }

        dr.select_drafts(anchor, &cand, &unary)[..n].to_vec()
    }

    /// Download one row of full `[VOCAB]` logits from the last forward/verify step.
    pub fn row_logits(&self, row: usize) -> Vec<f32> {
        assert!(
            row < MAX_BATCH,
            "logit row {row} exceeds MAX_BATCH {MAX_BATCH}"
        );
        let mut full = vec![0.0f32; VOCAB];
        for r in &self.ranks {
            hip::set_device(r.dev);
            let dst = &mut full[r.w.vocab0..r.w.vocab0 + r.w.vocab_n];
            unsafe {
                hip::download_ptr(dst, r.logits.ptr().add(row * r.w.vocab_n), r.s);
            }
            hip::sync(r.s);
        }
        full
    }

    /// Run one DFlash2 speculative decode step starting from `anchor`.
    /// Returns `(accepted_tokens, next_anchor)` where `accepted_tokens.len()` is `1..=8`
    /// and is 100% lossless greedy-identical to single-token decode.
    pub fn spec_step(&mut self, anchor: u32) -> Result<(Vec<u32>, u32), String> {
        if !self.has_drafter() {
            return Err("no drafter loaded".into());
        }
        let drafts = self.draft_tokens(anchor, DF2_DRAFT_K);

        let mut block = [0u32; DF2_BLOCK];
        block[0] = anchor;
        block[1..].copy_from_slice(&drafts);
        let target_out = self.verify_block(&block)?;

        let mut k = 0usize;
        while k < DF2_DRAFT_K && drafts[k] == target_out[k] {
            k += 1;
        }
        let n_accept = k + 1;
        let next_anchor = target_out[k];

        self.commit_verify(&block, n_accept);

        let mut emitted = Vec::with_capacity(n_accept);
        emitted.extend_from_slice(&drafts[..k]);
        emitted.push(next_anchor);
        Ok((emitted, next_anchor))
    }

    fn forward_inner(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        commit: bool,
        capture_taps: bool,
        mut dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let b = tokens.len();
        if b == 0 || b > MAX_BATCH {
            return Err(format!("chunk size {b} out of range 1..={MAX_BATCH}"));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= VOCAB) {
            return Err(format!("token id {bad} out of range (vocab size {VOCAB})"));
        }
        if self.pos + b > self.max_ctx {
            return Err(format!(
                "context {} exceeds max_ctx {}",
                self.pos + b,
                self.max_ctx
            ));
        }

        let pos0 = self.pos;
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let ple_ids = self.ple_hasher.hash_tokens(tokens, commit);

        for r in &self.ranks {
            hip::set_device(r.dev);
            unsafe {
                r.tok_buf.upload(&tok_i32, r.s);
                r.ple_row_ids.upload(&ple_ids, r.s);
                hip::fk_embed_int8row(
                    r.s,
                    r.w.embed_u8.ptr(),
                    r.w.embed_scale.ptr(),
                    r.tok_buf.ptr(),
                    r.h4.ptr(),
                    HIDDEN as i32,
                    b as i32,
                );
            }
        }
        if let Some(d) = dumps.as_deref_mut() {
            let h4 = Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * HC_DIM);
            let mut emb = Vec::with_capacity(b * HIDDEN);
            for t in 0..b {
                emb.extend_from_slice(&h4[t * HC_DIM..t * HC_DIM + HIDDEN]);
            }
            d.insert("embed".into(), emb);
        }

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let xs = (MAX_BATCH * TOP_K) as i32;

        for l in 0..N_LAYERS {
            // Layer 1 PLE (before attn HC)
            if self.ranks[0].w.layers[l].ple.is_some() {
                for r in &self.ranks {
                    hip::set_device(r.dev);
                    let ple = r.w.layers[l].ple.as_ref().unwrap();
                    unsafe {
                        hip::fk_ple_gather_t4(
                            r.s,
                            ple.shard_streams_ptrs.ptr() as *const *const u32,
                            ple.shard_scales_ptrs.ptr() as *const *const u16,
                            r.ple_row_ids.ptr(),
                            r.ple_emb.ptr(),
                            ple.shard_base as i32,
                            ple.n_local_shards as i32,
                            PLE_SHARD_ROWS as i32,
                            ple.unit,
                            b as i32,
                        );
                    }
                }
                self.allreduce_ple_inplace(b);
                for r in &self.ranks {
                    hip::set_device(r.dev);
                    let ple = r.w.layers[l].ple.as_ref().unwrap();
                    Self::run_plain8(r, &ple.key_proj, r.ple_emb.ptr(), r.ple_key.ptr(), b, true);
                    Self::run_plain8(
                        r,
                        &ple.value_proj,
                        r.ple_emb.ptr(),
                        r.ple_val.ptr(),
                        b,
                        false,
                    );
                    unsafe {
                        hip::fk_ple_gate(
                            r.s,
                            r.ple_key.ptr(),
                            r.ple_val.ptr(),
                            r.h4.ptr(),
                            ple.norm_key.ptr(),
                            ple.norm_query.ptr(),
                            ple.norm_conv.ptr(),
                            r.ple_gv.ptr(),
                            r.ple_gvn.ptr(),
                            b as i32,
                            EPS,
                        );
                        hip::fk_ple_conv_add(
                            r.s,
                            r.ple_gv.ptr(),
                            r.ple_gvn.ptr(),
                            ple.conv1d.ptr(),
                            r.ple_conv_state.ptr(),
                            r.h4.ptr(),
                            b as i32,
                            pos0 as i32,
                            if commit { 1 } else { 0 },
                        );
                        if !commit {
                            hip::copy_d2d(r.verify_ple_gvn.ptr(), r.ple_gvn.ptr(), b * HC_DIM, r.s);
                        }
                    }
                }
                if let Some(d) = dumps.as_deref_mut() {
                    d.insert(
                        "layer_1_after_ple".into(),
                        Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * HC_DIM),
                    );
                }
            }

            // Attention HC + GDN/QSA
            let is_qsa = is_qsa_layer(l);
            let tap_plane = if capture_taps {
                DF2_TAP_LAYERS.iter().position(|&tl| tl == l)
            } else {
                None
            };
            for (ri, r) in self.ranks.iter().enumerate() {
                hip::set_device(r.dev);
                let lw = &r.w.layers[l];
                Self::run_hc_mix(r, &lw.attn_hc, b);
                if ri == 0
                    && let Some(tp) = tap_plane
                {
                    unsafe {
                        hip::copy_d2d(
                            r.tap_buf.ptr().add(tp * MAX_BATCH * HIDDEN),
                            r.mixed.ptr(),
                            b * HIDDEN,
                            r.s,
                        );
                    }
                }
                match &lw.attn {
                    AttnWeights::Gdn(gdn) => {
                        let conv_dim = (2 * gdn.hk_local + gdn.hv_local) * GDN_D;
                        let qkvz_stride = gdn.in_proj_qkvz.rows;
                        let ab_stride = 2 * gdn.hv_local;
                        Self::run_plain8(
                            r,
                            &gdn.in_proj_qkvz,
                            r.mixed.ptr(),
                            r.qkv_in.ptr(),
                            b,
                            true,
                        );
                        unsafe {
                            if !commit {
                                hip::copy_d2d(
                                    r.verify_gdn_qkv[gdn_idx].ptr(),
                                    r.qkv_in.ptr(),
                                    b * qkvz_stride,
                                    r.s,
                                );
                            }
                            hip::fk_bf16_gemm(
                                r.s,
                                gdn.in_proj_ab.ptr(),
                                r.mixed.ptr(),
                                r.ab_buf.ptr(),
                                ab_stride as i32,
                                HIDDEN as i32,
                                b as i32,
                                ab_stride as i32,
                            );
                            hip::fk_gdn_conv(
                                r.s,
                                r.qkv_in.ptr(),
                                gdn.conv1d.ptr(),
                                r.gdn_conv_states[gdn_idx].ptr(),
                                r.qkv_out.ptr(),
                                conv_dim as i32,
                                qkvz_stride as i32,
                                b as i32,
                                pos0 as i32,
                                if commit { 1 } else { 0 },
                            );
                            let snap_ptr = if commit {
                                std::ptr::null_mut()
                            } else {
                                r.verify_gdn_states[gdn_idx].ptr()
                            };
                            hip::fk_gdn_step(
                                r.s,
                                r.gdn_states[gdn_idx].ptr(),
                                snap_ptr,
                                r.qkv_out.ptr(),
                                r.qkv_in.ptr().add(conv_dim),
                                r.ab_buf.ptr(),
                                r.ab_buf.ptr().add(gdn.hv_local),
                                gdn.a_log.ptr(),
                                gdn.dt_bias.ptr(),
                                gdn.norm_w.ptr(),
                                r.attn_core.ptr(),
                                gdn.hk_local as i32,
                                gdn.hv_local as i32,
                                qkvz_stride as i32,
                                ab_stride as i32,
                                b as i32,
                                EPS,
                                if commit { 1 } else { 0 },
                            );
                        }
                        Self::run_plain8(
                            r,
                            &gdn.out_proj,
                            r.attn_core.ptr(),
                            r.own_out.ptr(),
                            b,
                            true,
                        );
                    }
                    AttnWeights::Qsa(qsa) => {
                        let kv_half = qsa.hkv_local * QSA_D;
                        let kv_stride = 2 * kv_half;
                        Self::run_plain8(r, &qsa.q_proj, r.mixed.ptr(), r.qkv_in.ptr(), b, true);
                        unsafe {
                            hip::fk_bf16_gemm(
                                r.s,
                                qsa.kv_proj.ptr(),
                                r.mixed.ptr(),
                                r.kv_buf.ptr(),
                                kv_stride as i32,
                                HIDDEN as i32,
                                b as i32,
                                kv_stride as i32,
                            );
                            hip::fk_qsa_prep(
                                r.s,
                                r.qkv_in.ptr(),
                                r.kv_buf.ptr(),
                                r.kv_buf.ptr().add(kv_half),
                                qsa.q_norm.ptr(),
                                qsa.k_norm.ptr(),
                                r.q_rot.ptr(),
                                r.qsa_kc[qsa_idx].ptr(),
                                r.qsa_vc[qsa_idx].ptr(),
                                qsa.hq_local as i32,
                                qsa.hkv_local as i32,
                                kv_stride as i32,
                                pos0 as i32,
                                b as i32,
                                EPS,
                                1,
                            );
                            // SAFETY: all indexer scratch/state buffers are allocated on r.dev for
                            // MAX_BATCH and max_groups = max_ctx.div_ceil(IDX_GROUP), with pos0 + b <= max_ctx;
                            // when !commit, b <= DF2_BLOCK so verify_idx_tail_steps[qsa_idx] fits b snapshots.
                            hip::fk_bf16_gemm(
                                r.s,
                                qsa.idx_qk_proj.ptr(),
                                r.mixed.ptr(),
                                r.idx_qk.ptr(),
                                IDX_QK_OUT as i32,
                                HIDDEN as i32,
                                b as i32,
                                IDX_QK_OUT as i32,
                            );
                            hip::fk_qsa_idx_qk(
                                r.s,
                                r.idx_qk.ptr(),
                                qsa.idx_q_norm.ptr(),
                                r.idx_q.ptr(),
                                r.idx_k_raw.ptr(),
                                pos0 as i32,
                                b as i32,
                            );
                            hip::fk_qsa_idx_finalize(
                                r.s,
                                r.idx_k_raw.ptr(),
                                qsa.idx_k_norm.ptr(),
                                r.idx_k_tail[qsa_idx].ptr(),
                                if commit {
                                    std::ptr::null_mut()
                                } else {
                                    r.verify_idx_tail_steps[qsa_idx].ptr()
                                },
                                r.idx_kc[qsa_idx].ptr(),
                                pos0 as i32,
                                b as i32,
                                i32::from(commit),
                            );
                            if pos0 + b > IDX_BUDGET {
                                hip::fk_qsa_idx_score(
                                    r.s,
                                    r.idx_q.ptr(),
                                    r.idx_kc[qsa_idx].ptr(),
                                    r.idx_scores.ptr(),
                                    pos0 as i32,
                                    b as i32,
                                    r.idx_score_stride as i32,
                                );
                                hip::fk_qsa_idx_topk(
                                    r.s,
                                    r.idx_scores.ptr(),
                                    r.idx_sel[qsa_idx].ptr(),
                                    r.idx_sel_n[qsa_idx].ptr(),
                                    pos0 as i32,
                                    b as i32,
                                    r.idx_score_stride as i32,
                                );
                                hip::fk_qsa_attn_sparse(
                                    r.s,
                                    r.q_rot.ptr(),
                                    r.idx_sel[qsa_idx].ptr(),
                                    r.idx_sel_n[qsa_idx].ptr(),
                                    r.qsa_kc[qsa_idx].ptr(),
                                    r.qsa_vc[qsa_idx].ptr(),
                                    r.idx_pm.ptr(),
                                    r.idx_pl.ptr(),
                                    r.idx_pacc.ptr(),
                                    qsa.hq_local as i32,
                                    qsa.hkv_local as i32,
                                    pos0 as i32,
                                    b as i32,
                                );
                                hip::fk_qsa_attn_merge(
                                    r.s,
                                    r.idx_pm.ptr(),
                                    r.idx_pl.ptr(),
                                    r.idx_pacc.ptr(),
                                    r.qkv_in.ptr(),
                                    r.attn_core.ptr(),
                                    qsa.hq_local as i32,
                                    b as i32,
                                );
                            } else {
                                hip::fk_qsa_attn(
                                    r.s,
                                    r.q_rot.ptr(),
                                    r.qkv_in.ptr(),
                                    r.qsa_kc[qsa_idx].ptr(),
                                    r.qsa_vc[qsa_idx].ptr(),
                                    r.attn_core.ptr(),
                                    qsa.hq_local as i32,
                                    qsa.hkv_local as i32,
                                    pos0 as i32,
                                    b as i32,
                                );
                            }
                        }
                        Self::run_plain8(
                            r,
                            &qsa.o_proj,
                            r.attn_core.ptr(),
                            r.own_out.ptr(),
                            b,
                            true,
                        );
                    }
                }
            }
            if is_qsa {
                qsa_idx += 1;
            } else {
                gdn_idx += 1;
            }
            self.exchange_and_inject(b);
            if let Some(d) = dumps.as_deref_mut()
                && (l == 0 || is_qsa_layer(l))
            {
                d.insert(
                    format!("layer_{l}_after_attn"),
                    Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * HC_DIM),
                );
            }

            // MLP HC + MoE (routed top-8 + shared expert)
            let n_pairs = (b * TOP_K) as i32;
            for r in &self.ranks {
                hip::set_device(r.dev);
                let lw = &r.w.layers[l];
                let moe = &lw.moe;
                Self::run_hc_mix(r, &lw.mlp_hc, b);
                unsafe {
                    // Router + top-8
                    hip::fk_bf16_gemm(
                        r.s,
                        moe.router.ptr(),
                        r.mixed.ptr(),
                        r.router_logits.ptr(),
                        N_EXPERTS as i32,
                        HIDDEN as i32,
                        b as i32,
                        N_EXPERTS as i32,
                    );
                    hip::fk_moe_route(
                        r.s,
                        r.router_logits.ptr(),
                        r.moe_tok_idx.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.moe_weights.ptr(),
                        b as i32,
                    );
                    // Quantize mixed once for all 8 experts' gate_up
                    hip::fk_had_quant(
                        r.s,
                        r.mixed.ptr(),
                        moe.gu_sign_in.ptr(),
                        HIDDEN as i32,
                        HIDDEN as i32,
                        b as i32,
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                    );
                    // Routed experts: group by expert when B > 1 so shared experts decode once!
                    if b == 1 {
                        hip::fk_moe_pairs(
                            r.s,
                            moe.gu_streams.ptr(),
                            moe.gu_word_off.ptr(),
                            moe.gu_is_t6.ptr(),
                            moe.gu_srow.ptr(),
                            moe.gu_units.ptr(),
                            MOE_INTER as i32,
                            HIDDEN as i32,
                            n_pairs,
                            r.moe_tok_idx.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            r.moe_gu_y.ptr(),
                        );
                        hip::fk_moe_swiglu_had_quant(
                            r.s,
                            r.moe_gu_y.ptr(),
                            moe.gu_out_signs.ptr(),
                            moe.down_in_signs.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            n_pairs,
                        );
                        hip::fk_moe_pairs(
                            r.s,
                            moe.down_streams.ptr(),
                            moe.down_word_off.ptr(),
                            moe.down_is_t6.ptr(),
                            moe.down_srow.ptr(),
                            moe.down_units.ptr(),
                            HIDDEN as i32,
                            (MOE_INTER / 2) as i32,
                            n_pairs,
                            r.moe_pair_idx.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            r.moe_dn_y.ptr(),
                        );
                    } else {
                        let max_g = n_pairs.min(N_EXPERTS as i32 + (n_pairs / 16));
                        hip::fk_moe_group(
                            r.s,
                            r.moe_tok_idx.ptr(),
                            r.moe_exp_ids.ptr(),
                            n_pairs,
                            r.moe_n_groups.ptr(),
                            r.moe_grp_exp.ptr(),
                            r.moe_grp_cnt.ptr(),
                            r.moe_grp_pairs.ptr(),
                            r.moe_grp_toks.ptr(),
                        );
                        hip::fk_moe_grouped(
                            r.s,
                            moe.gu_streams.ptr(),
                            moe.gu_word_off.ptr(),
                            moe.gu_is_t6.ptr(),
                            moe.gu_srow.ptr(),
                            moe.gu_units.ptr(),
                            MOE_INTER as i32,
                            HIDDEN as i32,
                            max_g,
                            r.moe_n_groups.ptr(),
                            r.moe_grp_exp.ptr(),
                            r.moe_grp_cnt.ptr(),
                            r.moe_grp_pairs.ptr(),
                            r.moe_grp_toks.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            r.moe_gu_y.ptr(),
                        );
                        hip::fk_moe_swiglu_had_quant(
                            r.s,
                            r.moe_gu_y.ptr(),
                            moe.gu_out_signs.ptr(),
                            moe.down_in_signs.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            n_pairs,
                        );
                        hip::fk_moe_grouped(
                            r.s,
                            moe.down_streams.ptr(),
                            moe.down_word_off.ptr(),
                            moe.down_is_t6.ptr(),
                            moe.down_srow.ptr(),
                            moe.down_units.ptr(),
                            HIDDEN as i32,
                            (MOE_INTER / 2) as i32,
                            max_g,
                            r.moe_n_groups.ptr(),
                            r.moe_grp_exp.ptr(),
                            r.moe_grp_cnt.ptr(),
                            r.moe_grp_pairs.ptr(),
                            r.moe_grp_toks.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            r.moe_dn_y.ptr(),
                        );
                    }
                    // Fused H_128 unrot + weighted sum over top-8
                    hip::fk_moe_down_unrot_reduce(
                        r.s,
                        r.moe_dn_y.ptr(),
                        moe.down_out_signs.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.moe_weights.ptr(),
                        r.own_out.ptr(),
                        b as i32,
                    );
                    // Fused TP=2 shared expert (6 launches -> 2 launches)
                    let sh_local = (SHARED_INTER / 2) as i32;
                    hip::fk_shared_gate_up_swiglu(
                        r.s,
                        moe.shared_gate.ptr(),
                        moe.shared_up.ptr(),
                        moe.shared_gate_proj.ptr(),
                        r.mixed.ptr(),
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        sh_local,
                        HIDDEN as i32,
                        b as i32,
                    );
                    hip::fk_shared_down_add(
                        r.s,
                        moe.shared_down.ptr(),
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        r.own_out.ptr(),
                        HIDDEN as i32,
                        sh_local,
                        b as i32,
                    );
                }
            }
            self.exchange_and_inject(b);
            if let Some(d) = dumps.as_deref_mut()
                && matches!(l, 0 | 1 | 2 | 3 | 19 | 39)
            {
                d.insert(
                    format!("layer_{l}"),
                    Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * HC_DIM),
                );
            }
        }

        // Final hyper_connection_mixer (exact BF16) + lm_head (row-sharded plain8)
        for r in &self.ranks {
            hip::set_device(r.dev);
            let fhc = &r.w.final_hc;
            unsafe {
                hip::fk_hc_norm(
                    r.s,
                    r.h4.ptr(),
                    fhc.hc_norm.ptr(),
                    r.hc_normed.ptr(),
                    r.hc_scaled.ptr(),
                    b as i32,
                    EPS,
                );
                hip::fk_bf16_gemm(
                    r.s,
                    fhc.w_down.ptr(),
                    r.hc_scaled.ptr(),
                    r.hc_lora.ptr(),
                    HC_RANK as i32,
                    HC_DIM as i32,
                    b as i32,
                    HC_RANK as i32,
                );
                hip::fk_silu_inplace(r.s, r.hc_lora.ptr(), (b * HC_RANK) as i32);
                hip::fk_bf16_gemm(
                    r.s,
                    fhc.w_up.ptr(),
                    r.hc_lora.ptr(),
                    r.hc_mix_w.ptr(),
                    HC_DIM as i32,
                    HC_RANK as i32,
                    b as i32,
                    HC_DIM as i32,
                );
                hip::fk_hc_mix_combine(
                    r.s,
                    r.hc_mix_w.ptr(),
                    r.hc_normed.ptr(),
                    r.mixed.ptr(),
                    b as i32,
                );
            }
            Self::run_plain8(r, &r.w.lm_head, r.mixed.ptr(), r.logits.ptr(), b, true);
            unsafe {
                hip::fk_argmax(
                    r.s,
                    r.logits.ptr(),
                    r.w.vocab_n as i64,
                    r.w.vocab_n as i64,
                    b as i32,
                    r.best.ptr(),
                );
            }
        }
        if let Some(d) = dumps {
            d.insert(
                "final_mix".into(),
                Self::dump_buf(&self.ranks[0], &self.ranks[0].mixed, b * HIDDEN),
            );
        }

        // Gather argmax and P2P error status from all ranks
        let mut best_per_rank = Vec::with_capacity(self.ranks.len());
        let mut timed_out_dev = None;
        for r in &self.ranks {
            hip::set_device(r.dev);
            let mut host = vec![0i32; b * 2];
            let mut err = [0i32; 1];
            // SAFETY: `host` and `err` remain live and unaccessed until `hip::sync(r.s)` below.
            unsafe {
                r.best.download(&mut host, r.s);
                r.err.download(&mut err, r.s);
            }
            hip::sync(r.s);
            if err[0] != 0 && timed_out_dev.is_none() {
                timed_out_dev = Some(r.dev);
            }
            best_per_rank.push((r.w.vocab0, host));
        }
        if let Some(dev) = timed_out_dev {
            self.reset_p2p_state();
            return Err(format!("BAR1 P2P allreduce timed out on GPU {dev}"));
        }

        let mut argmax = Vec::with_capacity(b);
        for t in 0..b {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (v0, host) in &best_per_rank {
                let val = f32::from_bits(host[2 * t] as u32);
                let idx = host[2 * t + 1] as usize + v0;
                if val > best_val {
                    best_val = val;
                    best_id = idx as u32;
                }
            }
            argmax.push(best_id);
        }

        let logits_out = if want_logits {
            let mut full = vec![0.0f32; b * VOCAB];
            for r in &self.ranks {
                hip::set_device(r.dev);
                let mut part = vec![0.0f32; b * r.w.vocab_n];
                unsafe { r.logits.download(&mut part, r.s) };
                hip::sync(r.s);
                for t in 0..b {
                    full[t * VOCAB + r.w.vocab0..t * VOCAB + r.w.vocab0 + r.w.vocab_n]
                        .copy_from_slice(&part[t * r.w.vocab_n..(t + 1) * r.w.vocab_n]);
                }
            }
            full
        } else {
            Vec::new()
        };

        Ok((argmax, logits_out))
    }

    /// Profile one decode chunk (`tokens.len()` tokens) on GPU 0 using HIP events around each phase,
    /// returning `(phase_name, total_ms)` sorted in execution order.
    pub fn profile_chunk(&mut self, tokens: &[u32]) -> Result<Vec<(&'static str, f64)>, String> {
        let b = tokens.len();
        let pos0 = self.pos;
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let ple_ids = self.ple_hasher.hash_tokens(tokens, true);

        hip::set_device(self.ranks[0].dev);
        let e0 = hip::event_create();
        let e1 = hip::event_create();
        let mut acc: BTreeMap<&'static str, f64> = BTreeMap::new();

        macro_rules! timed {
            ($name:expr, $body:block) => {{
                hip::set_device(self.ranks[0].dev);
                hip::event_record(e0, self.ranks[0].s);
                $body
                hip::set_device(self.ranks[0].dev);
                hip::event_record(e1, self.ranks[0].s);
                let dt = hip::event_elapsed_ms(e0, e1) as f64;
                *acc.entry($name).or_insert(0.0) += dt;
            }};
        }

        timed!("01_embed", {
            for r in &self.ranks {
                hip::set_device(r.dev);
                unsafe {
                    r.tok_buf.upload(&tok_i32, r.s);
                    r.ple_row_ids.upload(&ple_ids, r.s);
                    hip::fk_embed_int8row(
                        r.s,
                        r.w.embed_u8.ptr(),
                        r.w.embed_scale.ptr(),
                        r.tok_buf.ptr(),
                        r.h4.ptr(),
                        HIDDEN as i32,
                        b as i32,
                    );
                }
            }
        });

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let xs = (MAX_BATCH * TOP_K) as i32;

        for l in 0..N_LAYERS {
            if self.ranks[0].w.layers[l].ple.is_some() {
                timed!("02_ple", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let ple = r.w.layers[l].ple.as_ref().unwrap();
                        unsafe {
                            hip::fk_ple_gather_t4(
                                r.s,
                                ple.shard_streams_ptrs.ptr() as *const *const u32,
                                ple.shard_scales_ptrs.ptr() as *const *const u16,
                                r.ple_row_ids.ptr(),
                                r.ple_emb.ptr(),
                                ple.shard_base as i32,
                                ple.n_local_shards as i32,
                                PLE_SHARD_ROWS as i32,
                                ple.unit,
                                b as i32,
                            );
                        }
                    }
                    self.allreduce_ple_inplace(b);
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let ple = r.w.layers[l].ple.as_ref().unwrap();
                        Self::run_plain8(
                            r,
                            &ple.key_proj,
                            r.ple_emb.ptr(),
                            r.ple_key.ptr(),
                            b,
                            true,
                        );
                        Self::run_plain8(
                            r,
                            &ple.value_proj,
                            r.ple_emb.ptr(),
                            r.ple_val.ptr(),
                            b,
                            false,
                        );
                        unsafe {
                            hip::fk_ple_gate(
                                r.s,
                                r.ple_key.ptr(),
                                r.ple_val.ptr(),
                                r.h4.ptr(),
                                ple.norm_key.ptr(),
                                ple.norm_query.ptr(),
                                ple.norm_conv.ptr(),
                                r.ple_gv.ptr(),
                                r.ple_gvn.ptr(),
                                b as i32,
                                EPS,
                            );
                            hip::fk_ple_conv_add(
                                r.s,
                                r.ple_gv.ptr(),
                                r.ple_gvn.ptr(),
                                ple.conv1d.ptr(),
                                r.ple_conv_state.ptr(),
                                r.h4.ptr(),
                                b as i32,
                                pos0 as i32,
                                1,
                            );
                        }
                    }
                });
            }

            timed!("03_hc_mix_attn", {
                for r in &self.ranks {
                    hip::set_device(r.dev);
                    Self::run_hc_mix(r, &r.w.layers[l].attn_hc, b);
                }
            });

            let is_qsa = is_qsa_layer(l);
            if !is_qsa {
                timed!("04_gdn_in_proj", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let AttnWeights::Gdn(gdn) = &r.w.layers[l].attn else {
                            unreachable!()
                        };
                        let ab_stride = (2 * gdn.hv_local) as i32;
                        Self::run_plain8(
                            r,
                            &gdn.in_proj_qkvz,
                            r.mixed.ptr(),
                            r.qkv_in.ptr(),
                            b,
                            true,
                        );
                        unsafe {
                            hip::fk_bf16_gemm(
                                r.s,
                                gdn.in_proj_ab.ptr(),
                                r.mixed.ptr(),
                                r.ab_buf.ptr(),
                                ab_stride,
                                HIDDEN as i32,
                                b as i32,
                                ab_stride,
                            );
                        }
                    }
                });
                timed!("05_gdn_conv_step", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let AttnWeights::Gdn(gdn) = &r.w.layers[l].attn else {
                            unreachable!()
                        };
                        let conv_dim = (2 * gdn.hk_local + gdn.hv_local) * GDN_D;
                        let qkvz_stride = gdn.in_proj_qkvz.rows as i32;
                        let ab_stride = (2 * gdn.hv_local) as i32;
                        unsafe {
                            hip::fk_gdn_conv(
                                r.s,
                                r.qkv_in.ptr(),
                                gdn.conv1d.ptr(),
                                r.gdn_conv_states[gdn_idx].ptr(),
                                r.qkv_out.ptr(),
                                conv_dim as i32,
                                qkvz_stride,
                                b as i32,
                                pos0 as i32,
                                1,
                            );
                            hip::fk_gdn_step(
                                r.s,
                                r.gdn_states[gdn_idx].ptr(),
                                std::ptr::null_mut(),
                                r.qkv_out.ptr(),
                                r.qkv_in.ptr().add(conv_dim),
                                r.ab_buf.ptr(),
                                r.ab_buf.ptr().add(gdn.hv_local),
                                gdn.a_log.ptr(),
                                gdn.dt_bias.ptr(),
                                gdn.norm_w.ptr(),
                                r.attn_core.ptr(),
                                gdn.hk_local as i32,
                                gdn.hv_local as i32,
                                qkvz_stride,
                                ab_stride,
                                b as i32,
                                EPS,
                                1,
                            );
                        }
                    }
                });
                timed!("06_gdn_out_proj", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let AttnWeights::Gdn(gdn) = &r.w.layers[l].attn else {
                            unreachable!()
                        };
                        Self::run_plain8(
                            r,
                            &gdn.out_proj,
                            r.attn_core.ptr(),
                            r.own_out.ptr(),
                            b,
                            true,
                        );
                    }
                });
                gdn_idx += 1;
            } else {
                timed!("07a_qsa_proj_prep", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let AttnWeights::Qsa(qsa) = &r.w.layers[l].attn else {
                            unreachable!()
                        };
                        let kv_half = qsa.hkv_local * QSA_D;
                        let kv_stride = (2 * kv_half) as i32;
                        Self::run_plain8(r, &qsa.q_proj, r.mixed.ptr(), r.qkv_in.ptr(), b, true);
                        // SAFETY: scratch and KV cache buffers are allocated on r.dev for MAX_BATCH and max_ctx.
                        unsafe {
                            hip::fk_bf16_gemm(
                                r.s,
                                qsa.kv_proj.ptr(),
                                r.mixed.ptr(),
                                r.kv_buf.ptr(),
                                kv_stride,
                                HIDDEN as i32,
                                b as i32,
                                kv_stride,
                            );
                            hip::fk_qsa_prep(
                                r.s,
                                r.qkv_in.ptr(),
                                r.kv_buf.ptr(),
                                r.kv_buf.ptr().add(kv_half),
                                qsa.q_norm.ptr(),
                                qsa.k_norm.ptr(),
                                r.q_rot.ptr(),
                                r.qsa_kc[qsa_idx].ptr(),
                                r.qsa_vc[qsa_idx].ptr(),
                                qsa.hq_local as i32,
                                qsa.hkv_local as i32,
                                kv_stride,
                                pos0 as i32,
                                b as i32,
                                EPS,
                                1,
                            );
                        }
                    }
                });
                timed!("07b_qsa_idx_prep", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let AttnWeights::Qsa(qsa) = &r.w.layers[l].attn else {
                            unreachable!()
                        };
                        // SAFETY: indexer buffers are sized for MAX_BATCH and max_groups on r.dev.
                        unsafe {
                            hip::fk_bf16_gemm(
                                r.s,
                                qsa.idx_qk_proj.ptr(),
                                r.mixed.ptr(),
                                r.idx_qk.ptr(),
                                IDX_QK_OUT as i32,
                                HIDDEN as i32,
                                b as i32,
                                IDX_QK_OUT as i32,
                            );
                            hip::fk_qsa_idx_qk(
                                r.s,
                                r.idx_qk.ptr(),
                                qsa.idx_q_norm.ptr(),
                                r.idx_q.ptr(),
                                r.idx_k_raw.ptr(),
                                pos0 as i32,
                                b as i32,
                            );
                            hip::fk_qsa_idx_finalize(
                                r.s,
                                r.idx_k_raw.ptr(),
                                qsa.idx_k_norm.ptr(),
                                r.idx_k_tail[qsa_idx].ptr(),
                                std::ptr::null_mut(),
                                r.idx_kc[qsa_idx].ptr(),
                                pos0 as i32,
                                b as i32,
                                1,
                            );
                        }
                    }
                });
                if pos0 + b > IDX_BUDGET {
                    timed!("07c_qsa_idx_sel", {
                        for r in &self.ranks {
                            hip::set_device(r.dev);
                            // SAFETY: idx_scores and idx_sel/idx_sel_n are sized for MAX_BATCH and idx_score_stride.
                            unsafe {
                                hip::fk_qsa_idx_score(
                                    r.s,
                                    r.idx_q.ptr(),
                                    r.idx_kc[qsa_idx].ptr(),
                                    r.idx_scores.ptr(),
                                    pos0 as i32,
                                    b as i32,
                                    r.idx_score_stride as i32,
                                );
                                hip::fk_qsa_idx_topk(
                                    r.s,
                                    r.idx_scores.ptr(),
                                    r.idx_sel[qsa_idx].ptr(),
                                    r.idx_sel_n[qsa_idx].ptr(),
                                    pos0 as i32,
                                    b as i32,
                                    r.idx_score_stride as i32,
                                );
                            }
                        }
                    });
                }
                timed!("07d_qsa_attn", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let AttnWeights::Qsa(qsa) = &r.w.layers[l].attn else {
                            unreachable!()
                        };
                        // SAFETY: attention and split-K scratch buffers are sized for MAX_BATCH and max_ctx on r.dev.
                        unsafe {
                            if pos0 + b > IDX_BUDGET {
                                hip::fk_qsa_attn_sparse(
                                    r.s,
                                    r.q_rot.ptr(),
                                    r.idx_sel[qsa_idx].ptr(),
                                    r.idx_sel_n[qsa_idx].ptr(),
                                    r.qsa_kc[qsa_idx].ptr(),
                                    r.qsa_vc[qsa_idx].ptr(),
                                    r.idx_pm.ptr(),
                                    r.idx_pl.ptr(),
                                    r.idx_pacc.ptr(),
                                    qsa.hq_local as i32,
                                    qsa.hkv_local as i32,
                                    pos0 as i32,
                                    b as i32,
                                );
                                hip::fk_qsa_attn_merge(
                                    r.s,
                                    r.idx_pm.ptr(),
                                    r.idx_pl.ptr(),
                                    r.idx_pacc.ptr(),
                                    r.qkv_in.ptr(),
                                    r.attn_core.ptr(),
                                    qsa.hq_local as i32,
                                    b as i32,
                                );
                            } else {
                                hip::fk_qsa_attn(
                                    r.s,
                                    r.q_rot.ptr(),
                                    r.qkv_in.ptr(),
                                    r.qsa_kc[qsa_idx].ptr(),
                                    r.qsa_vc[qsa_idx].ptr(),
                                    r.attn_core.ptr(),
                                    qsa.hq_local as i32,
                                    qsa.hkv_local as i32,
                                    pos0 as i32,
                                    b as i32,
                                );
                            }
                        }
                    }
                });
                timed!("07e_qsa_oproj", {
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let AttnWeights::Qsa(qsa) = &r.w.layers[l].attn else {
                            unreachable!()
                        };
                        Self::run_plain8(
                            r,
                            &qsa.o_proj,
                            r.attn_core.ptr(),
                            r.own_out.ptr(),
                            b,
                            true,
                        );
                    }
                });
                qsa_idx += 1;
            }

            timed!("08_xchg_inject_attn", {
                self.exchange_and_inject(b);
            });

            timed!("09_hc_mix_mlp", {
                for r in &self.ranks {
                    hip::set_device(r.dev);
                    Self::run_hc_mix(r, &r.w.layers[l].mlp_hc, b);
                }
            });

            let n_pairs = (b * TOP_K) as i32;
            timed!("10_moe_router", {
                for r in &self.ranks {
                    hip::set_device(r.dev);
                    let moe = &r.w.layers[l].moe;
                    unsafe {
                        hip::fk_bf16_gemm(
                            r.s,
                            moe.router.ptr(),
                            r.mixed.ptr(),
                            r.router_logits.ptr(),
                            N_EXPERTS as i32,
                            HIDDEN as i32,
                            b as i32,
                            N_EXPERTS as i32,
                        );
                        hip::fk_moe_route(
                            r.s,
                            r.router_logits.ptr(),
                            r.moe_tok_idx.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.moe_weights.ptr(),
                            b as i32,
                        );
                    }
                }
            });
            timed!("11_moe_routed", {
                for r in &self.ranks {
                    hip::set_device(r.dev);
                    let moe = &r.w.layers[l].moe;
                    unsafe {
                        hip::fk_had_quant(
                            r.s,
                            r.mixed.ptr(),
                            moe.gu_sign_in.ptr(),
                            HIDDEN as i32,
                            HIDDEN as i32,
                            b as i32,
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                        );
                        hip::fk_moe_pairs(
                            r.s,
                            moe.gu_streams.ptr(),
                            moe.gu_word_off.ptr(),
                            moe.gu_is_t6.ptr(),
                            moe.gu_srow.ptr(),
                            moe.gu_units.ptr(),
                            MOE_INTER as i32,
                            HIDDEN as i32,
                            n_pairs,
                            r.moe_tok_idx.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            r.moe_gu_y.ptr(),
                        );
                        hip::fk_moe_swiglu_had_quant(
                            r.s,
                            r.moe_gu_y.ptr(),
                            moe.gu_out_signs.ptr(),
                            moe.down_in_signs.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            n_pairs,
                        );
                        hip::fk_moe_pairs(
                            r.s,
                            moe.down_streams.ptr(),
                            moe.down_word_off.ptr(),
                            moe.down_is_t6.ptr(),
                            moe.down_srow.ptr(),
                            moe.down_units.ptr(),
                            HIDDEN as i32,
                            (MOE_INTER / 2) as i32,
                            n_pairs,
                            r.moe_pair_idx.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            r.moe_dn_y.ptr(),
                        );
                        hip::fk_moe_down_unrot_reduce(
                            r.s,
                            r.moe_dn_y.ptr(),
                            moe.down_out_signs.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.moe_weights.ptr(),
                            r.own_out.ptr(),
                            b as i32,
                        );
                    }
                }
            });
            timed!("12_moe_shared", {
                let sh_local = (SHARED_INTER / 2) as i32;
                for r in &self.ranks {
                    hip::set_device(r.dev);
                    let moe = &r.w.layers[l].moe;
                    unsafe {
                        hip::fk_shared_gate_up_swiglu(
                            r.s,
                            moe.shared_gate.ptr(),
                            moe.shared_up.ptr(),
                            moe.shared_gate_proj.ptr(),
                            r.mixed.ptr(),
                            r.sh_act.ptr(),
                            r.sh_gsc.ptr(),
                            sh_local,
                            HIDDEN as i32,
                            b as i32,
                        );
                        hip::fk_shared_down_add(
                            r.s,
                            moe.shared_down.ptr(),
                            r.sh_act.ptr(),
                            r.sh_gsc.ptr(),
                            r.own_out.ptr(),
                            HIDDEN as i32,
                            sh_local,
                            b as i32,
                        );
                    }
                }
            });
            timed!("13_xchg_inject_mlp", {
                self.exchange_and_inject(b);
            });
        }

        timed!("14_final_hc_head", {
            for r in &self.ranks {
                hip::set_device(r.dev);
                let fhc = &r.w.final_hc;
                unsafe {
                    hip::fk_hc_norm(
                        r.s,
                        r.h4.ptr(),
                        fhc.hc_norm.ptr(),
                        r.hc_normed.ptr(),
                        r.hc_scaled.ptr(),
                        b as i32,
                        EPS,
                    );
                    hip::fk_bf16_gemm(
                        r.s,
                        fhc.w_down.ptr(),
                        r.hc_scaled.ptr(),
                        r.hc_lora.ptr(),
                        HC_RANK as i32,
                        HC_DIM as i32,
                        b as i32,
                        HC_RANK as i32,
                    );
                    hip::fk_silu_inplace(r.s, r.hc_lora.ptr(), (b * HC_RANK) as i32);
                    hip::fk_bf16_gemm(
                        r.s,
                        fhc.w_up.ptr(),
                        r.hc_lora.ptr(),
                        r.hc_mix_w.ptr(),
                        HC_DIM as i32,
                        HC_RANK as i32,
                        b as i32,
                        HC_DIM as i32,
                    );
                    hip::fk_hc_mix_combine(
                        r.s,
                        r.hc_mix_w.ptr(),
                        r.hc_normed.ptr(),
                        r.mixed.ptr(),
                        b as i32,
                    );
                }
                Self::run_plain8(r, &r.w.lm_head, r.mixed.ptr(), r.logits.ptr(), b, true);
                unsafe {
                    hip::fk_argmax(
                        r.s,
                        r.logits.ptr(),
                        r.w.vocab_n as i64,
                        r.w.vocab_n as i64,
                        b as i32,
                        r.best.ptr(),
                    );
                }
            }
        });

        self.sync_all();
        hip::set_device(self.ranks[0].dev);
        hip::event_destroy(e0);
        hip::event_destroy(e1);
        self.check_p2p_err()?;
        self.pos += b;
        Ok(acc.into_iter().collect())
    }

    /// Fine-grained microsecond breakdown of every individual kernel in Layer 0 (B=1) on GPU 0.
    pub fn microbench_layer0(&mut self) -> Vec<(&'static str, f64)> {
        let r = &self.ranks[0];
        hip::set_device(r.dev);
        let e0 = hip::event_create();
        let e1 = hip::event_create();
        let lw = &r.w.layers[0];
        let hc = &lw.attn_hc;
        let AttnWeights::Gdn(gdn) = &lw.attn else {
            unreachable!()
        };
        let moe = &lw.moe;
        let xs = (MAX_BATCH * TOP_K) as i32;
        let reps = 50;

        macro_rules! measure {
            ($name:expr, $body:block) => {{
                $body
                hip::sync(r.s);
                hip::event_record(e0, r.s);
                for _ in 0..reps {
                    $body
                }
                hip::event_record(e1, r.s);
                let us = (hip::event_elapsed_ms(e0, e1) as f64) * 1000.0 / reps as f64;
                ($name, us)
            }};
        }

        let down_sin = hc.w_down.sign_in.as_ref().unwrap().ptr();
        let down_sout = hc.w_down.out_signs.as_ref().unwrap().ptr();
        let up_sin = hc.w_up.sign_in.as_ref().unwrap().ptr();
        let up_sout = hc.w_up.out_signs.as_ref().unwrap().ptr();
        let sh_local = (SHARED_INTER / 2) as i32;

        let out = vec![
            measure!("hc_norm_quant_inject (8192)", {
                unsafe {
                    hip::fk_hc_norm_quant_inject(
                        r.s,
                        r.h4.ptr(),
                        hc.hc_norm.ptr(),
                        hc.w_inject.ptr(),
                        down_sin,
                        r.hc_normed.ptr(),
                        r.hc_inj.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        1,
                    );
                }
            }),
            measure!("hc_w_down sdot4 [256,8192]", {
                unsafe {
                    hip::fk_plain8_sdot4(
                        r.s,
                        hc.w_down.u8_w.ptr(),
                        hc.w_down.s_row.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        r.hc_lora.ptr(),
                        HC_RANK as i32,
                        HC_DIM as i32,
                        1,
                        HC_RANK as i32,
                    );
                }
            }),
            measure!("hc_lora_act_quant (256)", {
                unsafe {
                    hip::fk_hc_lora_act_quant(
                        r.s,
                        r.hc_lora.ptr(),
                        down_sout,
                        up_sin,
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        1,
                    );
                }
            }),
            measure!("hc_up_combine [8192,256]", {
                unsafe {
                    hip::fk_hc_up_combine(
                        r.s,
                        hc.w_up.u8_w.ptr(),
                        hc.w_up.s_row.ptr(),
                        up_sout,
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        r.hc_normed.ptr(),
                        r.mixed.ptr(),
                        1,
                    );
                }
            }),
            measure!("gdn had_quant (2048)", {
                unsafe {
                    hip::fk_had_quant(
                        r.s,
                        r.mixed.ptr(),
                        gdn.in_proj_qkvz.sign_in.as_ref().unwrap().ptr(),
                        HIDDEN as i32,
                        HIDDEN as i32,
                        1,
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                    );
                }
            }),
            measure!("gdn tiled qkvz [6144,2048]", {
                unsafe {
                    hip::fk_plain8_tiled(
                        r.s,
                        gdn.in_proj_qkvz.u8_w.ptr(),
                        gdn.in_proj_qkvz.s_row.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        0,
                        r.qkv_in.ptr(),
                        6144,
                        2048,
                        1,
                        6144,
                    );
                }
            }),
            measure!("gdn had_out128 (6144)", {
                unsafe {
                    hip::fk_had_out128(
                        r.s,
                        r.qkv_in.ptr(),
                        gdn.in_proj_qkvz.out_signs.as_ref().unwrap().ptr(),
                        6144,
                        1,
                        6144,
                    );
                }
            }),
            measure!("gdn step (hv=16)", {
                unsafe {
                    hip::fk_gdn_step(
                        r.s,
                        r.gdn_states[0].ptr(),
                        std::ptr::null_mut(),
                        r.qkv_out.ptr(),
                        r.qkv_in.ptr().add(4096),
                        r.ab_buf.ptr(),
                        r.ab_buf.ptr().add(16),
                        gdn.a_log.ptr(),
                        gdn.dt_bias.ptr(),
                        gdn.norm_w.ptr(),
                        r.attn_core.ptr(),
                        8,
                        16,
                        6144,
                        32,
                        1,
                        EPS,
                        0,
                    );
                }
            }),
            measure!("moe router bf16 [256,2048]", {
                unsafe {
                    hip::fk_bf16_gemm(
                        r.s,
                        moe.router.ptr(),
                        r.mixed.ptr(),
                        r.router_logits.ptr(),
                        256,
                        2048,
                        1,
                        256,
                    );
                }
            }),
            measure!("moe route top8", {
                unsafe {
                    hip::fk_moe_route(
                        r.s,
                        r.router_logits.ptr(),
                        r.moe_tok_idx.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.moe_weights.ptr(),
                        1,
                    );
                }
            }),
            measure!("moe gate_up 8x[512,2048]", {
                unsafe {
                    hip::fk_moe_pairs(
                        r.s,
                        moe.gu_streams.ptr(),
                        moe.gu_word_off.ptr(),
                        moe.gu_is_t6.ptr(),
                        moe.gu_srow.ptr(),
                        moe.gu_units.ptr(),
                        512,
                        2048,
                        8,
                        r.moe_tok_idx.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        r.moe_gu_y.ptr(),
                    );
                }
            }),
            measure!("moe swiglu_had_quant 8x", {
                unsafe {
                    hip::fk_moe_swiglu_had_quant(
                        r.s,
                        r.moe_gu_y.ptr(),
                        moe.gu_out_signs.ptr(),
                        moe.down_in_signs.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        8,
                    );
                }
            }),
            measure!("moe down 8x[2048,256]", {
                unsafe {
                    hip::fk_moe_pairs(
                        r.s,
                        moe.down_streams.ptr(),
                        moe.down_word_off.ptr(),
                        moe.down_is_t6.ptr(),
                        moe.down_srow.ptr(),
                        moe.down_units.ptr(),
                        2048,
                        256,
                        8,
                        r.moe_pair_idx.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        r.xtot.ptr(),
                        xs,
                        r.moe_dn_y.ptr(),
                    );
                }
            }),
            measure!("moe down_unrot_reduce", {
                unsafe {
                    hip::fk_moe_down_unrot_reduce(
                        r.s,
                        r.moe_dn_y.ptr(),
                        moe.down_out_signs.ptr(),
                        r.moe_exp_ids.ptr(),
                        r.moe_weights.ptr(),
                        r.own_out.ptr(),
                        1,
                    );
                }
            }),
            measure!("shared gate_up_swiglu", {
                unsafe {
                    hip::fk_shared_gate_up_swiglu(
                        r.s,
                        moe.shared_gate.ptr(),
                        moe.shared_up.ptr(),
                        moe.shared_gate_proj.ptr(),
                        r.mixed.ptr(),
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        sh_local,
                        2048,
                        1,
                    );
                }
            }),
            measure!("shared down_add", {
                unsafe {
                    hip::fk_shared_down_add(
                        r.s,
                        moe.shared_down.ptr(),
                        r.sh_act.ptr(),
                        r.sh_gsc.ptr(),
                        r.own_out.ptr(),
                        2048,
                        sh_local,
                        1,
                    );
                }
            }),
        ];
        hip::event_destroy(e0);
        hip::event_destroy(e1);
        out
    }

    /// Prefill an arbitrary-length prompt in chunks of `MAX_BATCH`, returning the greedy next token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if tokens.is_empty() {
            return Err("prefill requires at least 1 token".into());
        }
        let mut next = 0u32;
        for chunk in tokens.chunks(MAX_BATCH) {
            let (am, _) = self.forward_chunk(chunk, false, None)?;
            next = *am.last().ok_or("empty argmax from non-empty chunk")?;
        }
        Ok(next)
    }

    /// Score prompt NLL over `tokens[1..]` (exact log-softmax on GPU logits).
    pub fn score(&mut self, tokens: &[u32]) -> Result<(f64, usize), String> {
        if tokens.len() < 2 {
            return Err("score requires at least 2 tokens".into());
        }
        self.reset();
        let mut total_nll = 0.0f64;
        let mut count = 0usize;
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + MAX_BATCH).min(tokens.len());
            let (_, logits) = self.forward_chunk(&tokens[off..end], true, None)?;
            for t in 0..(end - off) {
                let global_t = off + t;
                if global_t + 1 >= tokens.len() {
                    break;
                }
                let row = &logits[t * VOCAB..(t + 1) * VOCAB];
                let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f64 = row.iter().map(|&v| ((v - max_l) as f64).exp()).sum();
                let target = tokens[global_t + 1] as usize;
                let lp = (row[target] - max_l) as f64 - sum_exp.ln();
                total_nll -= lp;
                count += 1;
            }
            off = end;
        }
        Ok((total_nll / count as f64, count))
    }
}

impl ServeBackend for Qwen4Engine {
    fn reset(&mut self, _slot: usize) {
        Qwen4Engine::reset(self);
    }

    fn step(&mut self, groups: &[(usize, &[u32], bool)]) -> Vec<RowOut> {
        assert_eq!(
            groups.len(),
            1,
            "Qwen4Engine serve currently supports n_slots = 1"
        );
        let (_, tokens, commit) = groups[0];
        if commit {
            let mut last_am = Vec::new();
            for chunk in tokens.chunks(MAX_BATCH) {
                let (am, _) = self
                    .forward_chunk(chunk, false, None)
                    .expect("qwen4 prefill chunk");
                last_am = am;
            }
            last_am.into_iter().map(|token| RowOut { token }).collect()
        } else {
            self.last_verify_tokens.clear();
            self.last_verify_tokens.extend_from_slice(tokens);
            let am = self.verify_block(tokens).expect("qwen4 verify block");
            am.into_iter().map(|token| RowOut { token }).collect()
        }
    }

    fn draft(&mut self, lasts: &[(usize, u32)], n: usize) -> Vec<Vec<u32>> {
        assert_eq!(lasts.len(), 1);
        vec![self.draft_tokens(lasts[0].1, n)]
    }

    fn accept(&mut self, _slot: usize, n: usize) {
        let toks = std::mem::take(&mut self.last_verify_tokens);
        self.commit_verify(&toks, n);
    }

    fn logits(&self, row: usize) -> Vec<f32> {
        self.row_logits(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::ChatTemplate;
    use crate::tokenizer::Tokenizer;

    #[test]
    #[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
    fn qwen4_prefill_vs_decode_state_parity() {
        let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        let tok = Tokenizer::from_qwen4_dir(dir).unwrap();
        let tmpl = ChatTemplate::qwen4();
        let msgs = serde_json::json!([{"role": "user", "content": "What is the capital of France? Answer in one word."}]);
        let mut kw = serde_json::Map::new();
        kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
        let ids = tmpl.encode(&tok, &msgs, None, &kw).unwrap();

        let mut eng = Qwen4Engine::load(dir, 512, 2).unwrap();
        let mut dumps_all = BTreeMap::new();
        let (am_all, logits_all) = eng.forward_chunk(&ids, true, Some(&mut dumps_all)).unwrap();
        let last_all = &logits_all[(ids.len() - 1) * VOCAB..];

        // Now reset, prefill first 17 tokens, then step token-by-token for the rest.
        eng.reset();
        eng.forward_chunk(&ids[..17], false, None).unwrap();
        let mut last_step = Vec::new();
        let mut dumps_17 = BTreeMap::new();
        let mut dumps_step = BTreeMap::new();
        let mut step_am = 0u32;
        for (idx, &t) in ids[17..].iter().enumerate() {
            let is_first = idx == 0;
            let is_last = 17 + idx + 1 == ids.len();
            let dump_ref = if is_first {
                Some(&mut dumps_17)
            } else if is_last {
                Some(&mut dumps_step)
            } else {
                None
            };
            let (am, lg) = eng.forward_chunk(&[t], is_last, dump_ref).unwrap();
            step_am = am[0];
            if is_last {
                last_step = lg;
            }
        }

        eprintln!("--- tok 17 (first single step) ---");
        for (k, v_step) in &dumps_17 {
            let v_all = &dumps_all[k];
            let dim = v_step.len();
            let slice = &v_all[17 * dim..18 * dim];
            let mx = slice
                .iter()
                .zip(v_step.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            eprintln!("  {k:20}: max_abs={mx:.7}");
        }
        eprintln!("--- tok 34 (last single step) ---");

        for (k, v_step) in &dumps_step {
            let v_all = &dumps_all[k];
            let dim = v_step.len();
            let tail = &v_all[v_all.len() - dim..];
            let (mut d, mut na, mut nb, mut mx) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
            for (&a, &b) in tail.iter().zip(v_step.iter()) {
                d += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
                mx = mx.max((a - b).abs());
            }
            let c = d / (na.sqrt() * nb.sqrt() + 1e-12);
            eprintln!("  {k:20}: cos={c:.7} max_abs={mx:.6}");
        }

        assert_eq!(
            step_am,
            *am_all.last().unwrap(),
            "top-1 mismatch between prefill and decode"
        );
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&a, &b) in last_all.iter().zip(last_step.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        eprintln!("prefill-vs-decode parity: top1={step_am} cos={cos:.7} max_abs={max_abs:.5}");
        assert!(cos > 0.99999, "prefill vs decode cosine too low: {cos}");
    }

    #[test]
    #[ignore = "requires 2x ROCm GPUs, Qwen4-35B-A3B-FITQ and DFlash2 drafter on disk"]
    fn qwen4_dflash2_lossless_greedy_parity() {
        let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        let dr_dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6");
        let tok = Tokenizer::from_qwen4_dir(dir).unwrap();
        let tmpl = ChatTemplate::qwen4();
        let msgs = serde_json::json!([{"role": "user", "content": "Write a 3-line Python factorial function."}]);
        let mut kw = serde_json::Map::new();
        kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
        let ids = tmpl.encode(&tok, &msgs, None, &kw).unwrap();

        let mut eng = Qwen4Engine::load(dir, 512, 2).unwrap();
        // Baseline B=1 greedy
        let mut next = eng.prefill(&ids).unwrap();
        let mut base = vec![next];
        while base.len() < 48 && next != tok.eos && next != tok.bos {
            next = eng.forward_chunk(&[next], false, None).unwrap().0[0];
            base.push(next);
        }

        // DFlash2 speculative greedy
        eng.load_drafter(dr_dir).unwrap();
        eng.reset();
        let mut next = eng.prefill(&ids).unwrap();
        let mut spec = vec![next];
        while spec.len() < 48 && next != tok.eos && next != tok.bos {
            let (acc, nxt) = eng.spec_step(next).unwrap();
            for t in acc {
                if spec.len() >= 48 {
                    break;
                }
                spec.push(t);
                if t == tok.eos || t == tok.bos {
                    next = t;
                    break;
                }
            }
            if next != tok.eos && next != tok.bos {
                next = nxt;
            }
        }
        assert_eq!(
            spec, base,
            "DFlash2 speculative output must match B=1 greedy token-for-token"
        );
    }

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            d += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        d / (na.sqrt() * nb.sqrt() + 1e-12)
    }

    fn read_f32_le(path: &str) -> Vec<f32> {
        let b = std::fs::read(path).unwrap_or_else(|e| {
            panic!("read {path}: {e} — run `1337-engine qsa-oracle <model-dir> full 6000` first")
        });
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn read_i32_le(path: &str) -> Vec<i32> {
        let b = std::fs::read(path).unwrap_or_else(|e| {
            panic!("read {path}: {e} — run `1337-engine qsa-oracle <model-dir> full 6000` first")
        });
        b.chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn read_u16_le(path: &str) -> Vec<u16> {
        let b = std::fs::read(path).unwrap_or_else(|e| {
            panic!("read {path}: {e} — run `1337-engine qsa-oracle <model-dir> full 6000` first")
        });
        b.chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn half_to_f32(h: u16) -> f32 {
        let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exp = (h >> 10) & 0x1f;
        let frac = h & 0x3ff;
        let v = if exp == 0 {
            (frac as f32) / 1024.0 * 2f32.powi(-14)
        } else if exp == 31 {
            if frac == 0 { f32::INFINITY } else { f32::NAN }
        } else {
            (1.0 + (frac as f32) / 1024.0) * 2f32.powi(exp as i32 - 15)
        };
        sign * v
    }

    fn synthetic_ids(n: usize) -> Vec<u32> {
        (0..n)
            .map(|i| ((i as u64) * 2654435761 + 12345) % 200000 + 100)
            .map(|v| v as u32)
            .collect()
    }

    #[test]
    #[ignore = "requires 2x ROCm GPUs, Qwen4-35B-A3B-FITQ checkpoint, and /tmp/qsa_oracle dumps from `1337-engine qsa-oracle <model-dir> full 6000`"]
    fn qwen4_qsa_indexer_oracle_match() {
        let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string("/tmp/qsa_oracle/meta.json").unwrap())
                .unwrap();
        let ids: Vec<u32> = meta["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let n = ids.len();
        assert!(
            n > IDX_BUDGET,
            "oracle prompt must cross the indexer budget"
        );

        let mut eng = Qwen4Engine::load(dir, n + 8, 2).unwrap();
        let chunks: Vec<&[u32]> = ids.chunks(MAX_BATCH).collect();
        let mut lg = Vec::new();
        let mut dumps = BTreeMap::new();
        for (i, c) in chunks.iter().enumerate() {
            let last = i + 1 == chunks.len();
            let d = if last { Some(&mut dumps) } else { None };
            let (_, l) = eng.forward_chunk(c, last, d).unwrap();
            lg = l;
        }

        let last_len = chunks.last().unwrap().len();
        let n_groups = n.div_ceil(4);

        // Every QSA layer is checked where the indexer acts: selected group set at the final
        // position, compressed indexer keys, and the post-attention hidden. Layer 3 (the first QSA
        // layer) is the sharp check. Later layers inherit the engine-vs-oracle hidden drift
        // (~0.4 % rms after layer 3 from fp16 KV and quantised activations) and the model
        // amplifies it: perturbing the oracle's own hidden by 0.4 % rms after layer 3 reproduces
        // this profile (selection flips growing 2 -> 106 across the QSA layers, same argmax, final
        // logits cos 0.951), so set equality is asserted at layer 3 and sanity bounds elsewhere.
        let mut sel_mismatch_layers = Vec::new();
        let mut layer3 = (false, 0.0f64, 0.0f64);
        let mut min_hidden_cos = 1.0f64;
        let mut min_kc_cos = 1.0f64;
        for l in (0..N_LAYERS).filter(|&l| is_qsa_layer(l)) {
            let (sel, nsel) = eng.qsa_sel_debug(l, last_len - 1);
            let orow = read_i32_le(&format!("/tmp/qsa_oracle/layer{l}_topk_groups_last.i32"));
            let mut eng_set: Vec<i32> = sel[..nsel as usize].to_vec();
            eng_set.sort_unstable();
            let mut or_set: Vec<i32> = orow.iter().copied().filter(|&g| g >= 0).collect();
            or_set.sort_unstable();
            let missing = or_set.iter().filter(|g| !eng_set.contains(g)).count();
            let extra = eng_set.iter().filter(|g| !or_set.contains(g)).count();
            let order_mm = sel[..nsel as usize]
                .iter()
                .zip(&orow[..nsel as usize])
                .filter(|(a, b)| a != b)
                .count();
            eprintln!(
                "qsa oracle: layer {l} selection nsel={nsel} oracle_n={} missing={missing} extra={extra} order_mm={order_mm}",
                or_set.len()
            );
            if missing > 0 || extra > 0 {
                sel_mismatch_layers.push(l);
            }

            let or_hidden = read_f32_le(&format!("/tmp/qsa_oracle/layer{l}_after_attn_last.f32"));
            let eng_after = &dumps[&format!("layer_{l}_after_attn")];
            let hidden_cos = cos_sim(&eng_after[(last_len - 1) * HC_DIM..], &or_hidden);
            min_hidden_cos = min_hidden_cos.min(hidden_cos);
            eprintln!("qsa oracle: layer {l} after-attn cos={hidden_cos:.7}");

            let eng_kc = eng.qsa_idx_kc_debug(l, n_groups);
            let or_kc: Vec<f32> = read_u16_le(&format!("/tmp/qsa_oracle/layer{l}_idx_kc.f16"))
                .iter()
                .map(|&h| half_to_f32(h))
                .collect();
            let eng_f32: Vec<f32> = eng_kc.iter().map(|&h| half_to_f32(h)).collect();
            let kc_cos = cos_sim(&eng_f32, &or_kc);
            min_kc_cos = min_kc_cos.min(kc_cos);
            eprintln!("qsa oracle: layer {l} idx_kc cos={kc_cos:.7} ({n_groups} groups)");
            if l == 3 {
                layer3 = (missing == 0 && extra == 0, hidden_cos, kc_cos);
            }
        }

        let oracle_logits = read_f32_le("/tmp/qsa_oracle/logits_last.f32");
        let eng_last = &lg[(last_len - 1) * VOCAB..];
        let logits_cos = cos_sim(eng_last, &oracle_logits);
        let argmax = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| {
                    if x > b.1 { (i, x) } else { b }
                })
                .0
        };
        let eng_top1 = argmax(eng_last);
        let oracle_top1 = argmax(&oracle_logits);
        eprintln!(
            "qsa oracle: top1 eng={eng_top1} oracle={oracle_top1} final-logits cos={logits_cos:.7}"
        );

        eprintln!("qsa oracle: selection mismatch layers={sel_mismatch_layers:?}");
        assert!(
            layer3.0,
            "selected group set differs from the oracle at QSA layer 3"
        );
        assert!(
            layer3.2 > 0.999,
            "layer-3 idx_kc cosine vs oracle too low: {}",
            layer3.2
        );
        assert!(
            layer3.1 > 0.999,
            "layer-3 post-attn hidden cosine vs oracle too low: {}",
            layer3.1
        );
        assert!(
            min_kc_cos > 0.9,
            "idx_kc cosine vs oracle too low: {min_kc_cos}"
        );
        assert!(
            min_hidden_cos > 0.85,
            "post-attn hidden cosine vs oracle too low: {min_hidden_cos}"
        );
        assert_eq!(
            eng_top1, oracle_top1,
            "final argmax token differs from the oracle"
        );
    }

    #[test]
    #[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
    fn qwen4_qsa_budget_boundary_parity() {
        let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        let split = IDX_BUDGET - 6; // non-multiple of 4, starts before budget
        let step_n = 20usize; // crosses IDX_BUDGET mid-streaming
        let total = split + step_n;
        let ids = synthetic_ids(total);

        let mut eng = Qwen4Engine::load(dir, total + 16, 2).unwrap();

        // Arm A: chunked prefill up to split, then one chunk covering the 20 tokens across budget.
        eng.prefill(&ids[..split]).unwrap();
        let mut dumps_a = BTreeMap::new();
        let (_, lg_a) = eng
            .forward_chunk(&ids[split..total], true, Some(&mut dumps_a))
            .unwrap();
        let (sel_a, nsel_a) = eng.qsa_sel_debug(3, 0);
        let kc_a = eng.qsa_idx_kc_debug(3, total / IDX_GROUP);

        // Arm B: same prefill up to split, then 1-token streaming across the budget boundary.
        eng.reset();
        eng.prefill(&ids[..split]).unwrap();
        let mut lg_b = Vec::with_capacity(step_n * VOCAB);
        let mut after_b: Vec<Vec<f32>> = Vec::new();
        let mut dumps_b = BTreeMap::new();
        for (i, &t) in ids[split..total].iter().enumerate() {
            if i < 6 {
                dumps_b.clear();
                let (_, lg) = eng.forward_chunk(&[t], true, Some(&mut dumps_b)).unwrap();
                lg_b.extend_from_slice(&lg);
                after_b.push(dumps_b["layer_3_after_attn"].clone());
            } else {
                let (_, lg) = eng.forward_chunk(&[t], true, None).unwrap();
                lg_b.extend_from_slice(&lg);
            }
        }
        let mut sel_sorted = sel_a[..nsel_a as usize].to_vec();
        sel_sorted.sort_unstable();
        let want: Vec<i32> = (0..(split + 1) as i32 / 4).collect();
        assert_eq!(
            sel_sorted, want,
            "arm A row 0 must select every complete group (nsel={nsel_a})"
        );
        let kc_b = eng.qsa_idx_kc_debug(3, total / IDX_GROUP);

        let kc_a_f: Vec<f32> = kc_a.iter().map(|&h| half_to_f32(h)).collect();
        let kc_b_f: Vec<f32> = kc_b.iter().map(|&h| half_to_f32(h)).collect();
        let kc_cos = cos_sim(&kc_a_f, &kc_b_f);
        eprintln!("qsa boundary parity idx_kc cos={kc_cos:.7}");
        assert!(
            kc_cos > 0.99999,
            "boundary parity idx_kc cosine too low: {kc_cos}"
        );

        // Rows 0..5 (positions 2042..2047) are dense in arm B while arm A's chunk of 20 sends them
        // down the sparse path with every complete group selected. The sparse split-K sum matches
        // the dense output to fp32 rounding (<1e-7) at the first QSA layer; the MoE's int8
        // activation quantisation turns that rounding into a ~1e-4 jump and routing flips grow it
        // to ~1e-1 cosine loss by the logits, so parity is asserted on the QSA output and the
        // logit cosines are reported only.
        let after_a = &dumps_a["layer_3_after_attn"];
        let mut worst = (0usize, 0.0f32);
        for (r, vb) in after_b.iter().enumerate() {
            let va = &after_a[r * HC_DIM..(r + 1) * HC_DIM];
            let mx = va
                .iter()
                .zip(vb)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "qsa boundary parity pos={} sparse-vs-dense layer-3 after-attn max_abs={mx:.3e}",
                split + r
            );
            if mx > worst.1 {
                worst = (r, mx);
            }
        }
        assert!(
            worst.1 < 1e-5,
            "boundary row {} sparse QSA output differs from dense by {}",
            worst.0,
            worst.1
        );

        for r in 0..step_n {
            let c = cos_sim(
                &lg_a[r * VOCAB..(r + 1) * VOCAB],
                &lg_b[r * VOCAB..(r + 1) * VOCAB],
            );
            eprintln!("qsa boundary logits row={r}: cos={c:.7}");
        }
    }

    #[test]
    #[ignore = "requires 2x ROCm GPUs, Qwen4-35B-A3B-FITQ and DFlash2-FITQ-t6 checkpoints on disk"]
    fn qwen4_qsa_verify_rollback_parity() {
        let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        let dr_dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6");
        let ids = synthetic_ids(5024);
        let cut = 4992;

        let mut eng = Qwen4Engine::load(dir, 5120, 2).unwrap();

        // Part 1: verify_block + partial commit_verify(3) across a 4-token group boundary.
        eng.prefill(&ids[..cut]).unwrap();
        let (_, lg_a) = eng.forward_chunk(&ids[cut..cut + 8], true, None).unwrap();
        let kc_a = eng.qsa_idx_kc_debug(3, (cut + 8) / IDX_GROUP);

        eng.reset();
        eng.prefill(&ids[..cut]).unwrap();
        eng.verify_block(&ids[cut..cut + 8]).unwrap();
        eng.commit_verify(&ids[cut..cut + 8], 3);
        let (_, lg_b) = eng
            .forward_chunk(&ids[cut + 3..cut + 8], true, None)
            .unwrap();
        let kc_b = eng.qsa_idx_kc_debug(3, (cut + 8) / IDX_GROUP);

        let g = cut / IDX_GROUP;
        let kc_a_g: Vec<f32> = kc_a[g * IDX_DIM..(g + 1) * IDX_DIM]
            .iter()
            .map(|&h| half_to_f32(h))
            .collect();
        let kc_b_g: Vec<f32> = kc_b[g * IDX_DIM..(g + 1) * IDX_DIM]
            .iter()
            .map(|&h| half_to_f32(h))
            .collect();
        let kc_cos = cos_sim(&kc_a_g, &kc_b_g);
        eprintln!("qsa verify-rollback group {g} idx_kc cos={kc_cos:.7}");
        assert!(
            kc_cos > 0.99999,
            "verify-rollback idx_kc group {g} corrupted: cos={kc_cos}"
        );

        for r in 0..5 {
            let c = cos_sim(
                &lg_a[(r + 3) * VOCAB..(r + 4) * VOCAB],
                &lg_b[r * VOCAB..(r + 1) * VOCAB],
            );
            eprintln!("qsa verify-rollback row {r}: cos={c:.7}");
            assert!(c > 0.99999, "verify-rollback row {r} cosine too low: {c}");
        }

        // Part 2: DFlash2 speculative decoding lossless greedy parity at pos = 5000.
        let n_gen = 32usize;
        eng.reset();
        let mut cur = eng.prefill(&ids[..5000]).unwrap();
        let mut greedy = Vec::with_capacity(n_gen);
        for _ in 0..n_gen {
            greedy.push(cur);
            cur = eng.forward_chunk(&[cur], false, None).unwrap().0[0];
        }

        eng.load_drafter(dr_dir).unwrap();
        eng.reset();
        let mut last = eng.prefill(&ids[..5000]).unwrap();
        let mut spec = Vec::with_capacity(n_gen);
        let mut steps = 0usize;
        while spec.len() < n_gen {
            spec.push(last);
            let (emitted, next_anchor) = eng.spec_step(last).unwrap();
            steps += 1;
            for &t in &emitted[..emitted.len() - 1] {
                if spec.len() < n_gen {
                    spec.push(t);
                }
            }
            last = next_anchor;
        }
        eprintln!(
            "qsa dflash2 @ pos=5000: {n_gen} tokens in {steps} steps ({:.2} tok/step)",
            n_gen as f64 / steps as f64
        );
        assert_eq!(
            spec, greedy,
            "DFlash2 spec_step diverged from greedy at pos=5000"
        );
    }

    #[test]
    #[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
    fn qwen4_qsa_decode_latency_flat() {
        let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        let max_ctx = 65536 + 512;
        let ids = synthetic_ids(max_ctx);
        let mut eng = Qwen4Engine::load(dir, max_ctx, 2).unwrap();
        let mut tps_at = Vec::new();
        let mut attn_ms_at = Vec::new();
        for &ctx in &[1024usize, 8192, 32768, 65536] {
            let have = eng.pos;
            if ctx > have {
                eng.prefill(&ids[have..ctx]).unwrap();
            }
            // Profile 1 decode step to inspect QSA indexer + sparse-attn ms/layer.
            let prof = eng.profile_chunk(&[ids[ctx]]).unwrap();
            let qsa_idx_ms: f64 = prof
                .iter()
                .filter(|(k, _)| *k == "07b_qsa_idx_prep" || *k == "07c_qsa_idx_sel")
                .map(|(_, v)| *v)
                .sum();
            let qsa_attn_ms = prof
                .iter()
                .find(|(k, _)| *k == "07d_qsa_attn")
                .map(|(_, v)| *v)
                .unwrap_or(0.0);
            let t0 = Instant::now();
            let mut next = ids[ctx + 1];
            for _ in 0..32 {
                next = eng.forward_chunk(&[next], false, None).unwrap().0[0];
            }
            let tps = 32.0 / t0.elapsed().as_secs_f64();
            eprintln!(
                "qsa latency ctx={ctx}: {tps:.1} tok/s (idx={:.3} ms/layer, attn={:.3} ms/layer)",
                qsa_idx_ms / 10.0,
                qsa_attn_ms / 10.0,
            );
            tps_at.push((ctx, tps));
            attn_ms_at.push((ctx, qsa_attn_ms / 10.0));
        }
        // The sparse attention itself is flat past the budget (8K and 64K both attend 512 groups +
        // tail). Whole-step throughput still drops with context because the indexer scores every
        // complete group and top-k tile-sorts them: idx goes 0.079 -> 0.42 ms/layer from 8K to 64K,
        // which is the entire 81.5 -> 63.2 tok/s difference. Gate the budget guarantee (attention
        // cost) tightly and the end-to-end ratio loosely.
        let (attn8, attn64) = (attn_ms_at[1].1, attn_ms_at[3].1);
        assert!(
            attn64 <= attn8 * 1.5 + 0.02,
            "sparse attention cost grew with context: 8K={attn8:.3} 64K={attn64:.3} ms/layer"
        );
        let t8 = tps_at[1].1;
        let t64 = tps_at[3].1;
        assert!(
            t64 > t8 / 1.4,
            "decode throughput dropped too far past the budget: 8K={t8:.1} 64K={t64:.1} tok/s"
        );
    }
}

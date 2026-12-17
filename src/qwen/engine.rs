//! Qwen-family FITQ GPU inference engine: load, state, and shared helpers.

use std::collections::HashMap;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use crate::fitq::Fitq;
use crate::hip::{self, CapturedGraph, DevBuf, Event, FinegrainedBuf, Stream};
use crate::qwen::PleHasher;
use crate::qwen::dflash::{DF2_DRAFT_K, DF2_WINDOW, DF2_XS, DFlash2Drafter};
use crate::qwen::forward::{GraphKey, HeadMode};
use crate::qwen::geom::{
    AttnKind, FfnKind, IDX_SEL_STRIDE, MoeShardMode, PlePlacement, QwenGeom, ResidualKind,
    ShardPlan,
};
use crate::qwen::weights::{
    HcWeights, PairedProj, Plain8Dev, ProjDev, QwenRankWeights, ResidualWeights, load_all_ranks,
    load_ple_hash_meta_at,
};
use crate::sampler::{Rng, SampleParams, sample_from_top_candidates};
use crate::sched::{RowOut, SampleTopK, ServeBackend, StepMode};

pub(crate) const MAX_BATCH: usize = 512;
pub(crate) const VERIFY_MAX_BATCH: usize = 16;
const SAMPLE_PARTS: usize = 64;
pub(super) const SAMPLE_K_MAX: usize = 256;
pub(super) const SAMPLE_ROWS_MAX: usize = VERIFY_MAX_BATCH;

/// Per-rank top-K candidates downloaded alongside `best` after each scored forward.
pub(super) struct RankTopK {
    pub(super) ids: Vec<i32>,
    pub(super) vals: Vec<f32>,
    pub(super) stats: Vec<f32>,
    pub(super) k_shard: usize,
}

pub(super) struct P2pRank {
    pub(super) scratch: FinegrainedBuf<f32>,
    pub(super) flags: FinegrainedBuf<u64>,
    pub(super) seq_ctrs: DevBuf<u32>,
    pub(super) peer_scratch: [*mut f32; 2],
    pub(super) peer_flags: [*mut u64; 2],
    pub(super) bf16_scratch: FinegrainedBuf<u64>,
    pub(super) bf16_flags: FinegrainedBuf<u64>,
    pub(super) bf16_push_seq: DevBuf<u32>,
    pub(super) bf16_recv_seq: DevBuf<u32>,
    pub(super) bf16_arrival: DevBuf<u32>,
    pub(super) bf16_row_hash: DevBuf<u32>,
    pub(super) peer_bf16_scratch: [*mut u64; 2],
    pub(super) peer_bf16_flags: [*mut u64; 2],
}

pub(super) struct RankState {
    pub(super) dev: usize,
    pub(super) s: Stream,
    pub(super) w: QwenRankWeights,
    pub(super) xs: i32,
    pub(super) n_gdn_layers: usize,
    pub(super) n_qsa_layers: usize,
    pub(super) gdn_hk_local: usize,
    pub(super) gdn_hv_local: usize,
    pub(super) gdn_conv_dim: usize,
    pub(super) gdn_state_elems: usize,
    pub(super) idx_tail_elems: usize,
    pub(super) ple_conv_state: DevBuf<f32>,
    pub(super) gdn_conv_states: DevBuf<f32>,
    pub(super) gdn_states: DevBuf<u16>,
    pub(super) qsa_kc: Vec<DevBuf<u16>>,
    pub(super) qsa_vc: Vec<DevBuf<u16>>,
    pub(super) idx_kc: Vec<DevBuf<u16>>,
    pub(super) idx_k_tail: DevBuf<f32>,
    pub(super) verify_idx_tail_steps: DevBuf<f32>,
    pub(super) tok_buf: DevBuf<i32>,
    pub(super) pos_buf: DevBuf<i32>,
    pub(super) commit_meta_buf: DevBuf<i32>,
    pub(super) host_commit_meta: Box<[i32; 2]>,
    pub(super) ple_row_ids: DevBuf<i64>,
    pub(super) h4: DevBuf<f32>,
    pub(super) hc_normed: DevBuf<f32>,
    pub(super) hc_scaled: DevBuf<f32>,
    pub(super) hc_lora: DevBuf<f32>,
    pub(super) hc_mix_w: DevBuf<f32>,
    pub(super) hc_inj: DevBuf<f32>,
    pub(super) mixed: DevBuf<f32>,
    pub(super) ple_emb: DevBuf<f32>,
    pub(super) ple_key: DevBuf<f32>,
    pub(super) ple_val: DevBuf<f32>,
    pub(super) ple_gv: DevBuf<f32>,
    pub(super) ple_gvn: DevBuf<f32>,
    pub(super) qkv_in: DevBuf<f32>,
    pub(super) qkv_out: DevBuf<f32>,
    pub(super) q_rot: DevBuf<f32>,
    pub(super) ab_buf: DevBuf<f32>,
    pub(super) kv_buf: DevBuf<f32>,
    pub(super) idx_qk: DevBuf<f32>,
    pub(super) idx_q: DevBuf<f32>,
    pub(super) idx_k_raw: DevBuf<f32>,
    pub(super) idx_scores: DevBuf<f32>,
    pub(super) idx_sel: Vec<DevBuf<i32>>,
    pub(super) idx_sel_n: Vec<DevBuf<i32>>,
    pub(super) idx_pm: DevBuf<f32>,
    pub(super) idx_pl: DevBuf<f32>,
    pub(super) idx_pacc: DevBuf<f32>,
    pub(super) idx_score_stride: usize,
    pub(super) attn_core: DevBuf<f32>,
    pub(super) own_out: DevBuf<f32>,
    pub(super) p2p: P2pRank,
    pub(super) xq: DevBuf<i8>,
    pub(super) xd: DevBuf<f32>,
    pub(super) xtot: DevBuf<f32>,
    pub(super) router_logits: DevBuf<f32>,
    pub(super) moe_tok_idx: DevBuf<i32>,
    pub(super) moe_pair_idx: DevBuf<i32>,
    pub(super) moe_exp_ids: DevBuf<i32>,
    pub(super) moe_weights: DevBuf<f32>,
    pub(super) moe_n_groups: DevBuf<i32>,
    pub(super) moe_grp_exp: DevBuf<i32>,
    pub(super) moe_grp_cnt: DevBuf<i32>,
    pub(super) moe_grp_pairs: DevBuf<i32>,
    pub(super) moe_grp_toks: DevBuf<i32>,
    pub(super) moe_gu_y: DevBuf<f32>,
    pub(super) moe_dn_y: DevBuf<f32>,
    pub(super) sh_act: DevBuf<f32>,
    pub(super) sh_gsc: DevBuf<f32>,
    pub(super) dense_gu: DevBuf<f32>,
    pub(super) dense_act: DevBuf<f32>,
    pub(super) logits: DevBuf<f32>,
    pub(super) best: DevBuf<i32>,
    pub(super) err: DevBuf<i32>,
    pub(super) verify_ple_gvn: DevBuf<f32>,
    pub(super) verify_gdn_conv_in: DevBuf<f32>,
    pub(super) verify_gdn_k: DevBuf<f32>,
    pub(super) verify_gdn_v: DevBuf<f32>,
    pub(super) verify_gdn_db: DevBuf<f32>,
    pub(super) tap_buf: DevBuf<f32>,
    pub(super) top16_part_i: DevBuf<i32>,
    pub(super) top16_part_v: DevBuf<f32>,
    pub(super) top16_cand: DevBuf<i32>,
    pub(super) top16_unary: DevBuf<f32>,
    pub(super) sample_part_i: DevBuf<i32>,
    pub(super) sample_part_v: DevBuf<f32>,
    pub(super) sample_part_stats: DevBuf<f32>,
    pub(super) sample_out_i: DevBuf<i32>,
    pub(super) sample_out_v: DevBuf<f32>,
    pub(super) sample_out_stats: DevBuf<f32>,
    pub(super) sdma_send_f16: DevBuf<u16>,
    pub(super) sdma_recv_f16: [DevBuf<u16>; 2],
    pub(super) sdma_own_ready: Event,
    pub(super) sdma_recv_done: Event,
    pub(super) gdn_wy_w: DevBuf<u16>,
    pub(super) gdn_wy_u: DevBuf<f32>,
    pub(super) gdn_wy_q: DevBuf<u16>,
    pub(super) gdn_wy_k: DevBuf<u16>,
    pub(super) gdn_wy_qk: DevBuf<u16>,
    pub(super) gdn_wy_g_end: DevBuf<f32>,
}

impl Drop for QwenEngine {
    fn drop(&mut self) {
        self.sync_all();
        self.graphs.clear();
        self.commit_graphs.clear();
        self.draft_graphs.clear();
        self.drafter = None;
        for r in &self.ranks {
            hip::set_device(r.dev);
            hip::event_destroy(r.sdma_own_ready);
            hip::event_destroy(r.sdma_recv_done);
            // SAFETY: `self.sync_all()` above drained `r.s`, `self.graphs` are already destroyed,
            // and remaining field drops only call `hipFree`.
            unsafe { hip::stream_destroy(r.s) };
        }
    }
}

pub struct QwenEngine {
    pub(super) graphs: HashMap<GraphKey, Vec<CapturedGraph>>,
    pub(super) commit_graphs: Vec<CapturedGraph>,
    pub(super) draft_graphs: Vec<CapturedGraph>,
    pub(super) ranks: Vec<RankState>,
    pub(super) geom: QwenGeom,
    pub(super) ple_hasher: Option<PleHasher>,
    pub(super) drafter: Option<DFlash2Drafter>,
    pub(super) last_verify_tokens: Vec<u32>,
    pub(super) last_scored_rows: usize,
    pub(super) pos: usize,
    pub(super) max_ctx: usize,
    pub(super) prompt_len: Option<usize>,
    pub(super) pending_taps: Option<(usize, usize, usize)>,
    pub(super) sample_cache: Vec<RankTopK>,
}

impl QwenEngine {
    pub fn load(
        model_dir: &Path,
        max_ctx: usize,
        tp: usize,
        ple_placement: PlePlacement,
    ) -> Result<Self, String> {
        Self::load_with_moe_override(model_dir, max_ctx, tp, ple_placement, None)
    }

    pub fn load_with_moe_override(
        model_dir: &Path,
        max_ctx: usize,
        tp: usize,
        ple_placement: PlePlacement,
        moe_override: Option<MoeShardMode>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let n_dev = hip::init();
        if !(1..=3).contains(&tp) {
            return Err(format!("TP={tp} unsupported (expected 1, 2, or 3)"));
        }
        if n_dev < tp {
            return Err(format!("requested TP={tp} but only {n_dev} GPUs visible"));
        }
        let devs: Vec<usize> = (0..tp).collect();
        hip::enable_peer_mesh(&devs)?;

        let fq = Fitq::open(model_dir)?;
        let geom = QwenGeom::from_config_and_fitq(model_dir, &fq, ple_placement)?;
        let plans: Vec<ShardPlan> = (0..tp)
            .map(|rank| match moe_override {
                Some(mode) => ShardPlan::with_moe_mode(&geom, tp, rank, mode),
                None => ShardPlan::new(&geom, tp, rank),
            })
            .collect::<Result<_, _>>()?;
        let moe_mode = plans[0].moe_mode;
        let ple_hasher = match geom.ple {
            Some(ple) => {
                let m = load_ple_hash_meta_at(&fq, &geom.tensor_prefix, ple.layer)?;
                Some(PleHasher::new(
                    m.mult,
                    m.sizes,
                    m.offs,
                    geom.eos_token_id as i64,
                ))
            }
            None => None,
        };
        let loaded = load_all_ranks(&fq, &geom, &plans, &devs)?;

        let (n_experts, top_k, moe_inter, shared_inter) = match geom.ffn {
            FfnKind::Moe {
                n_experts,
                top_k,
                moe_inter,
                shared_inter,
            } => (n_experts, top_k, moe_inter, shared_inter),
            FfnKind::DenseSwiGlu { .. } => (0, 0, 0, 0),
        };
        let xs = MAX_BATCH * top_k.max(1);
        let pair_iota: Vec<i32> = (0..xs as i32).collect();

        let hidden = geom.hidden;
        let hc_dim = geom.hc_dim();
        let hc_rank = geom.hc_rank();
        let has_hc = matches!(geom.residual, ResidualKind::HyperConn4 { .. });
        let has_ple = geom.ple.is_some();
        let ple_heads = geom.ple.map_or(0, |p| p.n_heads);
        let ple_embed = geom.ple.map_or(0, |p| p.embed_dim);
        let (idx_hq, idx_dim, idx_group, has_idx) = match geom.attn {
            AttnKind::Qsa {
                idx_hq,
                idx_dim,
                idx_group,
                ..
            } => (idx_hq, idx_dim, idx_group, true),
            AttnKind::DenseGqa => (0, 0, 1, false),
        };
        let idx_qk_out = (idx_hq + 1) * idx_dim;
        let max_groups = if has_idx {
            max_ctx.div_ceil(idx_group)
        } else {
            0
        };

        let mut ranks = Vec::with_capacity(tp);
        for (rank, (dev, s, w)) in loaded.into_iter().enumerate() {
            hip::set_device(dev);
            let plan = &plans[rank];
            let mut n_gdn_layers = 0usize;
            let mut n_qsa_layers = 0usize;
            let mut qsa_kc = Vec::new();
            let mut qsa_vc = Vec::new();
            let mut idx_kc = Vec::new();
            let mut idx_sel = Vec::new();
            let mut idx_sel_n = Vec::new();
            for l in 0..geom.n_layers {
                if geom.is_full_attn(l) {
                    qsa_kc.push(DevBuf::zeroed(max_ctx * plan.hkv_local * geom.head_dim, s));
                    qsa_vc.push(DevBuf::zeroed(max_ctx * plan.hkv_local * geom.head_dim, s));
                    if has_idx {
                        n_qsa_layers += 1;
                        idx_kc.push(DevBuf::zeroed(max_groups * idx_dim, s));
                        idx_sel.push(DevBuf::new(MAX_BATCH * IDX_SEL_STRIDE));
                        idx_sel_n.push(DevBuf::new(MAX_BATCH));
                    }
                } else {
                    n_gdn_layers += 1;
                }
            }
            let gdn_conv_dim = plan.gdn_conv_dim(&geom);
            let gdn_state_elems = plan.gdn_hv_local * geom.gdn_d * geom.gdn_d;
            let idx_tail_elems = if has_idx { idx_group * idx_dim } else { 0 };
            let gdn_conv_states =
                DevBuf::zeroed(n_gdn_layers * (geom.gdn_conv_k - 1) * gdn_conv_dim, s);
            let gdn_states = DevBuf::zeroed(n_gdn_layers * gdn_state_elems, s);
            let verify_gdn_conv_in = DevBuf::new(n_gdn_layers * VERIFY_MAX_BATCH * gdn_conv_dim);
            let verify_gdn_k =
                DevBuf::new(n_gdn_layers * VERIFY_MAX_BATCH * plan.gdn_hk_local * geom.gdn_d);
            let verify_gdn_v =
                DevBuf::new(n_gdn_layers * VERIFY_MAX_BATCH * plan.gdn_hv_local * geom.gdn_d);
            let verify_gdn_db =
                DevBuf::new(n_gdn_layers * VERIFY_MAX_BATCH * 2 * plan.gdn_hv_local);
            let idx_k_tail = DevBuf::zeroed(n_qsa_layers * idx_tail_elems, s);
            let verify_idx_tail_steps =
                DevBuf::new(n_qsa_layers * VERIFY_MAX_BATCH * idx_tail_elems);
            let moe_inter_local = if n_experts == 0 {
                0
            } else if plan.moe_mode == MoeShardMode::OwnedExperts {
                moe_inter
            } else {
                moe_inter / tp
            };
            let dense_inter_local = plan.dense_inter_len();
            let max_k = hc_dim
                .max(hidden)
                .max(plan.gdn_hv_local * geom.gdn_d)
                .max(plan.hq_local * geom.head_dim)
                .max(moe_inter_local)
                .max(dense_inter_local);
            let max_k_blks = max_k.div_ceil(32);
            let vocab_n = w.vocab_n;
            let rs = RankState {
                dev,
                s,
                w,
                xs: xs as i32,
                n_gdn_layers,
                n_qsa_layers,
                gdn_hk_local: plan.gdn_hk_local,
                gdn_hv_local: plan.gdn_hv_local,
                gdn_conv_dim,
                gdn_state_elems,
                idx_tail_elems,
                ple_conv_state: DevBuf::zeroed(if has_ple { 9 * hc_dim } else { 0 }, s),
                gdn_conv_states,
                gdn_states,
                qsa_kc,
                qsa_vc,
                idx_kc,
                idx_k_tail,
                verify_idx_tail_steps,
                tok_buf: DevBuf::new(MAX_BATCH),
                pos_buf: DevBuf::new(1),
                commit_meta_buf: DevBuf::new(2),
                host_commit_meta: Box::new([0, 0]),
                ple_row_ids: DevBuf::new(MAX_BATCH * ple_heads),
                h4: DevBuf::new(MAX_BATCH * hc_dim),
                hc_normed: DevBuf::new(if has_hc { MAX_BATCH * hc_dim } else { 0 }),
                hc_scaled: DevBuf::new(if has_hc { MAX_BATCH * hc_dim } else { 0 }),
                hc_lora: DevBuf::new(MAX_BATCH * hc_rank),
                hc_mix_w: DevBuf::new(if has_hc { MAX_BATCH * hc_dim } else { 0 }),
                hc_inj: DevBuf::new(if has_hc { MAX_BATCH * 4 } else { 0 }),
                mixed: DevBuf::new(MAX_BATCH * hidden),
                ple_emb: DevBuf::new(MAX_BATCH * ple_embed),
                ple_key: DevBuf::new(if has_ple { MAX_BATCH * hc_dim } else { 0 }),
                ple_val: DevBuf::new(if has_ple { MAX_BATCH * hidden } else { 0 }),
                ple_gv: DevBuf::new(if has_ple { MAX_BATCH * hc_dim } else { 0 }),
                ple_gvn: DevBuf::new(if has_ple { MAX_BATCH * hc_dim } else { 0 }),
                qkv_in: DevBuf::new(
                    MAX_BATCH
                        * plan
                            .gdn_qkvz_dim(&geom)
                            .max(plan.hq_local * 2 * geom.head_dim),
                ),
                qkv_out: DevBuf::new(MAX_BATCH * plan.gdn_conv_dim(&geom)),
                q_rot: DevBuf::new(MAX_BATCH * plan.hq_local * geom.head_dim),
                ab_buf: DevBuf::new(MAX_BATCH * 2 * plan.gdn_hv_local),
                kv_buf: DevBuf::new(MAX_BATCH * 2 * plan.hkv_local * geom.head_dim),
                idx_qk: DevBuf::new(if has_idx { MAX_BATCH * idx_qk_out } else { 0 }),
                idx_q: DevBuf::new(if has_idx {
                    MAX_BATCH * idx_hq * idx_dim
                } else {
                    0
                }),
                idx_k_raw: DevBuf::new(if has_idx { MAX_BATCH * idx_dim } else { 0 }),
                idx_scores: DevBuf::new(MAX_BATCH * max_groups),
                idx_sel,
                idx_sel_n,
                idx_pm: DevBuf::new(if has_idx {
                    MAX_BATCH * plan.hq_local * 8
                } else {
                    0
                }),
                idx_pl: DevBuf::new(if has_idx {
                    MAX_BATCH * plan.hq_local * 8
                } else {
                    0
                }),
                idx_pacc: DevBuf::new(if has_idx {
                    MAX_BATCH * plan.hq_local * 8 * geom.head_dim
                } else {
                    0
                }),
                idx_score_stride: max_groups,
                attn_core: DevBuf::new(
                    MAX_BATCH * (plan.hq_local * geom.head_dim).max(plan.gdn_hv_local * geom.gdn_d),
                ),
                own_out: DevBuf::new(MAX_BATCH * hidden),
                p2p: P2pRank {
                    scratch: FinegrainedBuf::zeroed(hip::p2p_scratch_len(tp), s),
                    flags: FinegrainedBuf::zeroed(hip::p2p_flags_len(tp), s),
                    seq_ctrs: DevBuf::zeroed(hip::P2P_MAX_BLOCKS, s),
                    peer_scratch: [ptr::null_mut(); 2],
                    peer_flags: [ptr::null_mut(); 2],
                    bf16_scratch: FinegrainedBuf::zeroed(
                        if tp > 1 {
                            2 * tp * VERIFY_MAX_BATCH * (hidden / 4)
                        } else {
                            0
                        },
                        s,
                    ),
                    bf16_flags: FinegrainedBuf::zeroed(
                        if tp > 1 { 2 * tp * VERIFY_MAX_BATCH } else { 0 },
                        s,
                    ),
                    bf16_push_seq: DevBuf::zeroed(usize::from(tp > 1), s),
                    bf16_recv_seq: DevBuf::zeroed(if tp > 1 { VERIFY_MAX_BATCH } else { 0 }, s),
                    bf16_arrival: DevBuf::zeroed(usize::from(tp > 1), s),
                    bf16_row_hash: DevBuf::zeroed(if tp > 1 { 2 * VERIFY_MAX_BATCH } else { 0 }, s),
                    peer_bf16_scratch: [ptr::null_mut(); 2],
                    peer_bf16_flags: [ptr::null_mut(); 2],
                },
                xq: DevBuf::new(max_k_blks * xs * 32),
                xd: DevBuf::new(max_k_blks * xs),
                xtot: DevBuf::new(xs),
                router_logits: DevBuf::new(MAX_BATCH * n_experts),
                moe_tok_idx: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
                moe_pair_idx: DevBuf::from_slice(if n_experts > 0 { &pair_iota } else { &[] }, s),
                moe_exp_ids: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
                moe_weights: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
                moe_n_groups: DevBuf::new(usize::from(n_experts > 0)),
                moe_grp_exp: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
                moe_grp_cnt: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
                moe_grp_pairs: DevBuf::new(if n_experts > 0 { xs * 16 } else { 0 }),
                moe_grp_toks: DevBuf::new(if n_experts > 0 { xs * 16 } else { 0 }),
                moe_gu_y: DevBuf::new(xs * 2 * moe_inter_local),
                moe_dn_y: DevBuf::new(if n_experts > 0 { xs * hidden } else { 0 }),
                sh_act: DevBuf::new(MAX_BATCH * shared_inter),
                sh_gsc: DevBuf::new(if shared_inter > 0 { MAX_BATCH } else { 0 }),
                dense_gu: DevBuf::new(MAX_BATCH * 2 * dense_inter_local),
                dense_act: DevBuf::new(MAX_BATCH * dense_inter_local),
                logits: DevBuf::new(MAX_BATCH * vocab_n),
                best: DevBuf::new(MAX_BATCH * 2),
                err: DevBuf::zeroed(1, s),
                verify_ple_gvn: DevBuf::new(if has_ple {
                    VERIFY_MAX_BATCH * hc_dim
                } else {
                    0
                }),
                verify_gdn_conv_in,
                verify_gdn_k,
                verify_gdn_v,
                verify_gdn_db,
                tap_buf: DevBuf::new(5 * MAX_BATCH * hidden),
                top16_part_i: DevBuf::new(DF2_DRAFT_K * 256),
                top16_part_v: DevBuf::new(DF2_DRAFT_K * 256),
                top16_cand: DevBuf::new(DF2_DRAFT_K * 16),
                top16_unary: DevBuf::new(DF2_DRAFT_K * 16),
                sample_part_i: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_PARTS * SAMPLE_K_MAX),
                sample_part_v: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_PARTS * SAMPLE_K_MAX),
                sample_part_stats: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_PARTS * 2),
                sample_out_i: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_K_MAX),
                sample_out_v: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_K_MAX),
                sample_out_stats: DevBuf::new(SAMPLE_ROWS_MAX * 2),
                sdma_send_f16: DevBuf::new(if tp > 1 { MAX_BATCH * hidden } else { 0 }),
                sdma_recv_f16: [
                    DevBuf::new(if tp > 1 { MAX_BATCH * hidden } else { 0 }),
                    DevBuf::new(if tp > 2 { MAX_BATCH * hidden } else { 0 }),
                ],
                sdma_own_ready: hip::event_create_notiming(),
                sdma_recv_done: hip::event_create_notiming(),
                gdn_wy_w: DevBuf::new(if plan.gdn_hv_local > 0 {
                    MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
                } else {
                    0
                }),
                gdn_wy_u: DevBuf::new(if plan.gdn_hv_local > 0 {
                    MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
                } else {
                    0
                }),
                gdn_wy_q: DevBuf::new(if plan.gdn_hv_local > 0 {
                    MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
                } else {
                    0
                }),
                gdn_wy_k: DevBuf::new(if plan.gdn_hv_local > 0 {
                    MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
                } else {
                    0
                }),
                gdn_wy_qk: DevBuf::new(if plan.gdn_hv_local > 0 {
                    MAX_BATCH.div_ceil(64) * plan.gdn_hv_local * 64 * 64
                } else {
                    0
                }),
                gdn_wy_g_end: DevBuf::new(if plan.gdn_hv_local > 0 {
                    MAX_BATCH.div_ceil(64) * plan.gdn_hv_local
                } else {
                    0
                }),
            };
            hip::sync(s);
            ranks.push(rs);
        }

        let scratch_ptrs: Vec<*mut f32> = ranks.iter().map(|r| r.p2p.scratch.ptr()).collect();
        let flag_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.p2p.flags.ptr()).collect();
        let bf16_scratch_ptrs: Vec<*mut u64> =
            ranks.iter().map(|r| r.p2p.bf16_scratch.ptr()).collect();
        let bf16_flag_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.p2p.bf16_flags.ptr()).collect();
        for (i, r) in ranks.iter_mut().enumerate() {
            let mut slot = 0;
            for peer in 0..tp {
                if peer != i {
                    r.p2p.peer_scratch[slot] = scratch_ptrs[peer];
                    r.p2p.peer_flags[slot] = flag_ptrs[peer];
                    r.p2p.peer_bf16_scratch[slot] = bf16_scratch_ptrs[peer];
                    r.p2p.peer_bf16_flags[slot] = bf16_flag_ptrs[peer];
                    slot += 1;
                }
            }
        }

        hip::set_device(0);
        let (free0, tot0) = hip::mem_info();
        let mut mem_msg = format!(
            "qwen ({}, TP={tp}, moe={moe_mode:?}): loaded in {:.2}s (GPU0 {:.2}/{:.2} GiB free",
            geom.model_type,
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
        mem_msg.push(')');
        eprintln!("{mem_msg}");

        Ok(Self {
            graphs: HashMap::new(),
            commit_graphs: Vec::new(),
            draft_graphs: Vec::new(),
            ranks,
            geom,
            ple_hasher,
            drafter: None,
            last_verify_tokens: Vec::new(),
            last_scored_rows: 0,
            pos: 0,
            max_ctx,
            prompt_len: None,
            pending_taps: None,
            sample_cache: Vec::new(),
        })
    }

    pub fn geom(&self) -> &QwenGeom {
        &self.geom
    }

    pub fn tp(&self) -> usize {
        self.ranks.len()
    }

    pub fn load_drafter(&mut self, drafter_path: &Path) -> Result<(), String> {
        self.draft_graphs.clear();
        let devs_and_streams: Vec<(usize, Stream)> =
            self.ranks.iter().map(|r| (r.dev, r.s)).collect();
        let dr = DFlash2Drafter::load(drafter_path, &devs_and_streams, &self.geom)?;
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
            r.gdn_conv_states.zero(r.s);
            r.gdn_states.zero(r.s);
            r.idx_k_tail.zero(r.s);
            r.p2p.flags.zero(r.s);
            r.p2p.seq_ctrs.zero(r.s);
            r.p2p.bf16_flags.zero(r.s);
            r.p2p.bf16_push_seq.zero(r.s);
            r.p2p.bf16_recv_seq.zero(r.s);
            r.p2p.bf16_arrival.zero(r.s);
            r.p2p.bf16_row_hash.zero(r.s);
            r.err.zero(r.s);
        }
        if let Some(dr) = &self.drafter {
            dr.reset_p2p();
        }
        self.sync_all();
        if let Some(h) = &mut self.ple_hasher {
            h.reset();
        }
        self.pending_taps = None;
        self.prompt_len = None;
        self.sample_cache.clear();
        self.last_scored_rows = 0;
        self.pos = 0;
    }

    pub(super) fn sync_all(&self) {
        for r in &self.ranks {
            hip::set_device(r.dev);
            hip::sync(r.s);
        }
    }

    pub(super) fn reset_p2p_state(&self) {
        self.sync_all();
        for r in &self.ranks {
            hip::set_device(r.dev);
            r.p2p.flags.zero(r.s);
            r.p2p.seq_ctrs.zero(r.s);
            r.p2p.bf16_flags.zero(r.s);
            r.p2p.bf16_push_seq.zero(r.s);
            r.p2p.bf16_recv_seq.zero(r.s);
            r.p2p.bf16_arrival.zero(r.s);
            r.p2p.bf16_row_hash.zero(r.s);
            r.err.zero(r.s);
        }
        if let Some(dr) = &self.drafter {
            dr.reset_p2p();
        }
        self.sync_all();
    }

    pub(super) fn can_use_p2p_bf16(&self, b: usize) -> bool {
        self.ranks.len() > 1 && b <= VERIFY_MAX_BATCH && self.geom.hidden.is_multiple_of(128)
    }

    pub(super) fn can_fuse_hc_recv(&self, b: usize) -> bool {
        self.can_use_p2p_bf16(b)
            && matches!(self.geom.residual, ResidualKind::HyperConn4 { .. })
            && self.geom.hidden == 2048
    }

    pub(super) fn push_residual_bf16_rank(
        &self,
        rank_idx: usize,
        b: usize,
        out_signs: *const u32,
        do_had_out128: bool,
    ) {
        let r = &self.ranks[rank_idx];
        hip::set_device(r.dev);
        // SAFETY: peer BAR1 BF16 scratch/flag pointers remain valid for `self.ranks`' lifetime.
        unsafe {
            hip::fk_p2p_push_bf16(
                r.s,
                r.own_out.ptr(),
                out_signs,
                i32::from(do_had_out128),
                r.p2p.bf16_push_seq.ptr(),
                r.p2p.bf16_arrival.ptr(),
                r.p2p.bf16_row_hash.ptr(),
                r.p2p.peer_bf16_scratch[0],
                r.p2p.peer_bf16_flags[0],
                r.p2p.peer_bf16_scratch[1],
                r.p2p.peer_bf16_flags[1],
                self.geom.hidden as i32,
                b as i32,
                rank_idx as i32,
                self.ranks.len() as i32,
            );
        }
    }

    pub(super) fn recv_residual_bf16_rank(&self, rank_idx: usize, b: usize) {
        let r = &self.ranks[rank_idx];
        let hc_inject = matches!(self.geom.residual, ResidualKind::HyperConn4 { .. });
        hip::set_device(r.dev);
        // SAFETY: local BAR1 BF16 scratch/flags and `r.h4` live on `r.dev` for `self`'s lifetime.
        unsafe {
            hip::fk_p2p_recv_bf16(
                r.s,
                r.own_out.ptr(),
                r.h4.ptr(),
                if hc_inject {
                    r.hc_inj.ptr()
                } else {
                    ptr::null()
                },
                r.p2p.bf16_scratch.ptr(),
                r.p2p.bf16_flags.ptr(),
                r.p2p.bf16_recv_seq.ptr(),
                self.geom.hidden as i32,
                b as i32,
                rank_idx as i32,
                self.ranks.len() as i32,
                i32::from(hc_inject),
                hip::P2P_DEFAULT_SPIN,
                r.err.ptr(),
            );
        }
    }

    pub(super) fn allreduce_ple_inplace_rank(&self, rank_idx: usize, b: usize) {
        assert!(b <= MAX_BATCH);
        let embed_dim = self.geom.ple.map_or(self.geom.hidden, |p| p.embed_dim);
        let elems = b * embed_dim;
        assert!(
            elems.is_multiple_of(4),
            "PLE allreduce element count {elems} must be a multiple of 4"
        );
        let n_elems = i32::try_from(elems).expect("PLE allreduce size overflow");
        let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
        let r = &self.ranks[rank_idx];
        hip::set_device(r.dev);
        // SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime.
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
                i32::try_from(rank_idx).expect("rank index overflow"),
                tp,
                hip::P2P_DEFAULT_SPIN,
                r.err.ptr(),
            );
        }
    }

    pub(super) fn allreduce_ple_inplace(&self, b: usize) {
        for i in 0..self.ranks.len() {
            self.allreduce_ple_inplace_rank(i, b);
        }
    }

    pub(super) fn exchange_and_inject_rank(&self, rank_idx: usize, b: usize) {
        let hidden = self.geom.hidden;
        assert!(
            hidden.is_multiple_of(4) && (4..=hip::P2P_CHUNK_ELEMS).contains(&hidden),
            "hidden {hidden} must be a 4-aligned vector width fitting in P2P_CHUNK_ELEMS"
        );
        assert!(b <= MAX_BATCH);
        let b_i32 = i32::try_from(b).expect("batch size overflow");
        let hidden_i32 = i32::try_from(hidden).expect("hidden size overflow");
        let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
        let r = &self.ranks[rank_idx];
        hip::set_device(r.dev);
        // SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime.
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
                i32::try_from(rank_idx).expect("rank index overflow"),
                tp,
                hip::P2P_DEFAULT_SPIN,
                r.err.ptr(),
            );
        }
    }

    pub(super) fn exchange_and_add_residual_rank(&self, rank_idx: usize, b: usize) {
        let elems = b * self.geom.hidden;
        assert!(b <= MAX_BATCH && elems.is_multiple_of(4));
        let n_elems = i32::try_from(elems).expect("allreduce size overflow");
        let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
        let r = &self.ranks[rank_idx];
        hip::set_device(r.dev);
        // SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime.
        unsafe {
            hip::fk_p2p_allreduce(
                r.s,
                r.own_out.ptr(),
                r.h4.ptr(),
                r.h4.ptr(),
                r.p2p.scratch.ptr(),
                r.p2p.flags.ptr(),
                r.p2p.seq_ctrs.ptr(),
                r.p2p.peer_scratch[0],
                r.p2p.peer_flags[0],
                r.p2p.peer_scratch[1],
                r.p2p.peer_flags[1],
                n_elems,
                i32::try_from(rank_idx).expect("rank index overflow"),
                tp,
                hip::P2P_DEFAULT_SPIN,
                r.err.ptr(),
            );
        }
    }

    pub(super) fn exchange_residual_rank(&self, rank_idx: usize, b: usize) {
        match self.geom.residual {
            ResidualKind::HyperConn4 { .. } => self.exchange_and_inject_rank(rank_idx, b),
            ResidualKind::RmsNorm => self.exchange_and_add_residual_rank(rank_idx, b),
        }
    }

    pub(super) fn exchange_residual(&self, b: usize) {
        let tp = self.ranks.len();
        if tp > 1 && b >= 64 {
            let hidden = self.geom.hidden;
            let elems = b * hidden;
            let elems_i32 = i32::try_from(elems).expect("allreduce size overflow");
            for r in &self.ranks {
                hip::set_device(r.dev);
                // SAFETY: `own_out` and `sdma_send_f16` hold `MAX_BATCH * hidden` elements on `r.dev`.
                unsafe {
                    hip::fk_f32_to_f16_clamp(
                        r.s,
                        r.own_out.ptr(),
                        r.sdma_send_f16.ptr(),
                        elems_i32,
                    );
                }
                hip::event_record(r.sdma_own_ready, r.s);
            }
            for (i, r) in self.ranks.iter().enumerate() {
                hip::set_device(r.dev);
                let mut slot = 0usize;
                for (p, peer) in self.ranks.iter().enumerate() {
                    if p == i {
                        continue;
                    }
                    hip::stream_wait_event(r.s, peer.sdma_own_ready);
                    // SAFETY: `peer.sdma_send_f16` and `r.sdma_recv_f16[slot]` hold `MAX_BATCH * hidden` u16s.
                    unsafe {
                        hip::copy_peer(
                            r.sdma_recv_f16[slot].ptr(),
                            r.dev,
                            peer.sdma_send_f16.ptr(),
                            peer.dev,
                            elems,
                            r.s,
                        );
                    }
                    slot += 1;
                }
                hip::event_record(r.sdma_recv_done, r.s);
            }
            let tp_i32 = i32::try_from(tp).expect("TP rank count overflow");
            let b_i32 = i32::try_from(b).expect("batch size overflow");
            let hidden_i32 = i32::try_from(hidden).expect("hidden size overflow");
            for (i, r) in self.ranks.iter().enumerate() {
                hip::set_device(r.dev);
                for (p, peer) in self.ranks.iter().enumerate() {
                    if p != i {
                        hip::stream_wait_event(r.s, peer.sdma_recv_done);
                    }
                }
                let p0 = r.sdma_recv_f16[0].ptr();
                let p1 = if tp > 2 {
                    r.sdma_recv_f16[1].ptr()
                } else {
                    std::ptr::null()
                };
                // SAFETY: `sdma_recv_f16` holds peer contributions completed on `r.s` above.
                unsafe {
                    match self.geom.residual {
                        ResidualKind::HyperConn4 { .. } => hip::fk_sdma_reduce_hc_inject_f16(
                            r.s,
                            r.own_out.ptr(),
                            p0,
                            p1,
                            r.h4.ptr(),
                            r.hc_inj.ptr(),
                            b_i32,
                            hidden_i32,
                            tp_i32,
                        ),
                        ResidualKind::RmsNorm => hip::fk_sdma_reduce_add_f16(
                            r.s,
                            r.own_out.ptr(),
                            p0,
                            p1,
                            r.h4.ptr(),
                            r.h4.ptr(),
                            elems_i32,
                            tp_i32,
                        ),
                    }
                }
            }
            return;
        }
        for i in 0..tp {
            self.exchange_residual_rank(i, b);
        }
    }

    pub(super) fn run_plain8(
        r: &RankState,
        w: &Plain8Dev,
        x: *const f32,
        y: *mut f32,
        b: usize,
        quantize: bool,
    ) {
        Self::run_plain8_strided(r, w, x, y, w.rows, b, quantize);
    }

    pub(super) fn run_plain8_strided(
        r: &RankState,
        w: &Plain8Dev,
        x: *const f32,
        y: *mut f32,
        y_stride: usize,
        b: usize,
        quantize: bool,
    ) {
        Self::run_plain8_strided_opt(r, w, x, y, y_stride, b, quantize, false);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_plain8_strided_opt(
        r: &RankState,
        w: &Plain8Dev,
        x: *const f32,
        y: *mut f32,
        y_stride: usize,
        b: usize,
        quantize: bool,
        skip_had_out128: bool,
    ) {
        debug_assert!(y_stride >= w.rows);
        let xs = i32::try_from(b).expect("batch size overflow");
        // SAFETY: `x`, `y`, `w`, and rank scratch buffers are allocated on `r.dev` for `MAX_BATCH`.
        unsafe {
            if quantize && w.rot_in == 128 && b <= 16 {
                let sptr = w.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
                hip::fk_plain8_tiled_had128(
                    r.s,
                    w.u8_w.ptr(),
                    w.s_row.ptr(),
                    x,
                    sptr,
                    y,
                    w.rows as i64,
                    w.cols as i32,
                    b as i32,
                    y_stride as i32,
                );
            } else {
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
                        std::ptr::null_mut(),
                        xs,
                    );
                }
                if b <= 16 {
                    hip::fk_plain8_tiled(
                        r.s,
                        w.u8_w.ptr(),
                        w.s_row.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        0,
                        y,
                        w.rows as i64,
                        w.cols as i32,
                        b as i32,
                        y_stride as i32,
                    );
                } else {
                    hip::fk_plain8_tiled_m64(
                        r.s,
                        w.u8_w.ptr(),
                        w.s_row.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        0,
                        y,
                        w.rows as i64,
                        w.cols as i32,
                        b as i32,
                        y_stride as i32,
                    );
                }
            }
            if w.rot_out == 128 && !skip_had_out128 {
                let optr = w.out_signs.as_ref().map_or(std::ptr::null(), |b| b.ptr());
                hip::fk_had_out128(r.s, y, optr, w.rows as i32, b as i32, y_stride as i32);
            }
        }
    }

    /// Run an output projection whose `rot_out=128` unrotation can be deferred into a posted
    /// BF16 BAR1 push. Returns `Some(out_signs_ptr)` if `had_out128` was deferred.
    pub(super) fn run_out_proj_maybe_defer_had(
        r: &RankState,
        w: &ProjDev,
        x: *const f32,
        y: *mut f32,
        b: usize,
        defer_had: bool,
    ) -> Option<*const u32> {
        if defer_had
            && let ProjDev::Plain8(p) = w
            && p.rot_out == 128
        {
            Self::run_plain8_strided_opt(r, p, x, y, p.rows, b, true, true);
            return Some(p.out_signs.as_ref().map_or(std::ptr::null(), |s| s.ptr()));
        }
        Self::run_proj(r, w, x, y, b, true);
        None
    }

    pub(super) fn run_proj(
        r: &RankState,
        w: &ProjDev,
        x: *const f32,
        y: *mut f32,
        b: usize,
        quantize: bool,
    ) {
        Self::run_proj_strided(r, w, x, y, w.rows(), b, quantize);
    }

    pub(super) fn run_proj_strided(
        r: &RankState,
        w: &ProjDev,
        x: *const f32,
        y: *mut f32,
        y_stride: usize,
        b: usize,
        quantize: bool,
    ) {
        debug_assert!(y_stride >= w.rows());
        match w {
            // SAFETY: `x`, `y`, and `e.w` live on `r.dev` and hold `[b, e.cols]` / `[b, y_stride]`.
            ProjDev::Exact(e) => unsafe {
                hip::fk_bf16_gemm(
                    r.s,
                    e.w.ptr(),
                    x,
                    y,
                    e.rows as i32,
                    e.cols as i32,
                    b as i32,
                    y_stride as i32,
                );
            },
            ProjDev::Plain8(p) => Self::run_plain8_strided(r, p, x, y, y_stride, b, quantize),
            ProjDev::Packed(p) => {
                let xs = i32::try_from(b).expect("batch size overflow");
                // SAFETY: `x`, `y`, `p`, and rank scratch buffers live on `r.dev` for `MAX_BATCH`.
                unsafe {
                    if quantize {
                        let sptr = p.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
                        hip::fk_had_quant(
                            r.s,
                            x,
                            sptr,
                            p.cols as i32,
                            p.rot_in as i32,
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
                        hip::fk_packed(
                            r.s,
                            i32::from(p.is_t6),
                            p.streams.ptr(),
                            p.s_row.ptr(),
                            p.unit,
                            r.xq.ptr(),
                            r.xd.ptr(),
                            r.xtot.ptr(),
                            xs,
                            b_off as i32,
                            y.add(b_off * y_stride),
                            p.rows as i64,
                            p.cols as i32,
                            n as i32,
                            y_stride as i32,
                        );
                        b_off += n;
                    }
                    if p.rot_out == 128 {
                        let optr = p.out_signs.as_ref().map_or(std::ptr::null(), |b| b.ptr());
                        hip::fk_had_out128(r.s, y, optr, p.rows as i32, b as i32, y_stride as i32);
                    }
                }
            }
        }
    }

    pub(super) fn run_paired_proj(
        r: &RankState,
        w: &PairedProj,
        x: *const f32,
        y: *mut f32,
        half_rows: usize,
        b: usize,
    ) {
        let stride = 2 * half_rows;
        match w {
            PairedProj::Concat(p) => {
                assert_eq!(
                    p.rows(),
                    stride,
                    "concat proj writes {} rows into a {stride}-row buffer",
                    p.rows()
                );
                Self::run_proj_strided(r, p, x, y, stride, b, true);
            }
            PairedProj::Split { first, second } => {
                // The kernels index `y[row * y_stride + col]`, so a mismatch here
                // walks into the neighbouring batch row instead of faulting.
                assert_eq!(
                    first.rows(),
                    half_rows,
                    "split proj first half has {} rows, buffer holds {half_rows}",
                    first.rows()
                );
                assert_eq!(
                    second.rows(),
                    half_rows,
                    "split proj second half has {} rows, buffer holds {half_rows}",
                    second.rows()
                );
                // Both halves share `x`, so the trailing Hadamard transform runs
                // twice. k_proj and v_proj differ in `rot_out`, so their quantized
                // inputs differ and the second pass cannot reuse the first.
                Self::run_proj_strided(r, first, x, y, stride, b, true);
                // SAFETY: `y` holds `[b, 2 * half_rows]`, so `y.add(half_rows)` is in-bounds for every row.
                let y_second = unsafe { y.add(half_rows) };
                Self::run_proj_strided(r, second, x, y_second, stride, b, true);
            }
        }
    }

    pub(super) fn run_residual_norm(
        r: &RankState,
        res: &ResidualWeights,
        b: usize,
        geom: &QwenGeom,
        p2p_recv: Option<(usize, usize)>,
    ) {
        match res {
            ResidualWeights::HyperConn(hc) => Self::run_hc_mix(r, hc, b, geom, p2p_recv),
            // SAFETY: `r.h4`, `nw`, and `r.mixed` are allocated on `r.dev` for `MAX_BATCH * hidden`.
            ResidualWeights::RmsNorm(nw) => unsafe {
                debug_assert!(p2p_recv.is_none());
                hip::fk_rmsnorm(
                    r.s,
                    r.h4.ptr(),
                    nw.ptr(),
                    r.mixed.ptr(),
                    geom.hidden as i32,
                    b as i32,
                    geom.rms_norm_eps,
                    1,
                );
            },
        }
    }

    pub(super) fn run_hc_mix(
        r: &RankState,
        hc: &HcWeights,
        b: usize,
        geom: &QwenGeom,
        p2p_recv: Option<(usize, usize)>,
    ) {
        let xs = i32::try_from(b).expect("batch size overflow");
        let h = geom.hidden as i32;
        let hc_dim = geom.hc_dim() as i32;
        let hc_rank = geom.hc_rank() as i32;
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
            if let Some((rank_idx, tp)) = p2p_recv
                && h == 2048
                && hc.w_down.rot_in == 8192
            {
                hip::fk_hc_norm_quant_inject_p2p_bf16(
                    r.s,
                    r.h4.ptr(),
                    hc.hc_norm.ptr(),
                    hc.w_inject.ptr(),
                    down_sin,
                    r.hc_normed.ptr(),
                    r.hc_inj.ptr(),
                    r.xq.ptr(),
                    r.xd.ptr(),
                    std::ptr::null_mut(),
                    xs,
                    r.own_out.ptr(),
                    r.p2p.bf16_scratch.ptr(),
                    r.p2p.bf16_flags.ptr(),
                    r.p2p.bf16_recv_seq.ptr(),
                    rank_idx as i32,
                    tp as i32,
                    b as i32,
                    hip::P2P_DEFAULT_SPIN,
                    r.err.ptr(),
                );
            } else {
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
                    std::ptr::null_mut(),
                    xs,
                    h,
                    hc.w_down.rot_in as i32,
                    b as i32,
                    geom.rms_norm_eps,
                );
            }
            if b >= 64 {
                hip::fk_plain8_tiled_m64(
                    r.s,
                    hc.w_down_tiled.ptr(),
                    hc.w_down.s_row.ptr(),
                    r.xq.ptr(),
                    r.xd.ptr(),
                    xs,
                    0,
                    r.hc_lora.ptr(),
                    hc_rank as i64,
                    hc_dim,
                    b as i32,
                    hc_rank,
                );
            } else {
                hip::fk_plain8_sdot4(
                    r.s,
                    hc.w_down.u8_w.ptr(),
                    hc.w_down.s_row.ptr(),
                    r.xq.ptr(),
                    r.xd.ptr(),
                    xs,
                    r.hc_lora.ptr(),
                    hc_rank,
                    hc_dim,
                    b as i32,
                    hc_rank,
                );
            }
            let can_fuse_lora =
                b <= 16 && hc_rank == 256 && hc.w_down.rot_out == 128 && hc.w_up.rot_in == 256;
            if can_fuse_lora {
                hip::fk_hc_lora_up_combine(
                    r.s,
                    hc.w_up.u8_w.ptr(),
                    hc.w_up.s_row.ptr(),
                    up_sout,
                    r.hc_lora.ptr(),
                    down_sout,
                    up_sin,
                    r.hc_normed.ptr(),
                    r.mixed.ptr(),
                    h,
                    hc_rank,
                    b as i32,
                );
            } else {
                hip::fk_hc_lora_act_quant(
                    r.s,
                    r.hc_lora.ptr(),
                    down_sout,
                    up_sin,
                    r.xq.ptr(),
                    r.xd.ptr(),
                    r.xtot.ptr(),
                    xs,
                    hc_rank,
                    hc.w_down.rot_out as i32,
                    hc.w_up.rot_in as i32,
                    b as i32,
                );
                if b >= 64 {
                    hip::fk_plain8_tiled_m64(
                        r.s,
                        hc.w_up_tiled.ptr(),
                        hc.w_up.s_row.ptr(),
                        r.xq.ptr(),
                        r.xd.ptr(),
                        xs,
                        0,
                        r.hc_mix_w.ptr(),
                        hc_dim as i64,
                        hc_rank,
                        b as i32,
                        hc_dim,
                    );
                    if hc.w_up.rot_out == 128 {
                        hip::fk_had_out128(
                            r.s,
                            r.hc_mix_w.ptr(),
                            up_sout,
                            hc_dim,
                            b as i32,
                            hc_dim,
                        );
                    }
                    hip::fk_hc_mix_combine(
                        r.s,
                        r.hc_mix_w.ptr(),
                        r.hc_normed.ptr(),
                        r.mixed.ptr(),
                        h,
                        b as i32,
                    );
                } else {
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
                        h,
                        hc_rank,
                        b as i32,
                    );
                }
            }
        }
    }

    pub(super) fn dump_buf(r: &RankState, buf: &DevBuf<f32>, len: usize) -> Vec<f32> {
        hip::set_device(r.dev);
        let mut v = vec![0.0f32; len];
        unsafe { buf.download(&mut v, r.s) };
        hip::sync(r.s);
        v
    }

    #[cfg(test)]
    pub fn qsa_sel_debug(&self, l: usize, row: usize) -> (Vec<i32>, i32) {
        let AttnKind::Qsa {
            budget, idx_group, ..
        } = self.geom.attn
        else {
            panic!("qsa_sel_debug called on non-QSA model");
        };
        let idx_ngroups = budget / idx_group;
        let slot = (0..l).filter(|&i| self.geom.is_full_attn(i)).count();
        let r = &self.ranks[0];
        hip::set_device(r.dev);
        let mut sel = vec![0i32; MAX_BATCH * idx_ngroups];
        let mut n = vec![0i32; MAX_BATCH];
        // SAFETY: idx_sel and idx_sel_n are sized for MAX_BATCH * idx_ngroups and MAX_BATCH on r.dev.
        unsafe {
            r.idx_sel[slot].download(&mut sel, r.s);
            r.idx_sel_n[slot].download(&mut n, r.s);
        }
        hip::sync(r.s);
        let start = row * idx_ngroups;
        (sel[start..start + idx_ngroups].to_vec(), n[row])
    }

    #[cfg(test)]
    pub fn qsa_idx_kc_debug(&self, l: usize, n_groups: usize) -> Vec<u16> {
        let AttnKind::Qsa { idx_dim, .. } = self.geom.attn else {
            panic!("qsa_idx_kc_debug called on non-QSA model");
        };
        let slot = (0..l).filter(|&i| self.geom.is_full_attn(i)).count();
        let r = &self.ranks[0];
        hip::set_device(r.dev);
        let mut v = vec![0u16; n_groups * idx_dim];
        unsafe { r.idx_kc[slot].download(&mut v, r.s) };
        hip::sync(r.s);
        v
    }

    /// Rows of a `b`-token chunk whose taps belong in the drafter's sliding context window,
    /// as `(row_offset, row_count)` relative to the chunk. `None` when the chunk lies entirely
    /// before the window (or no prompt is in flight, in which case every row counts).
    pub(super) fn tap_window(&self, b: usize) -> Option<(usize, usize)> {
        let Some(p) = self.prompt_len else {
            return Some((0, b));
        };
        let end = self.pos + b;
        let start = p.saturating_sub(DF2_WINDOW);
        if end <= start {
            return None;
        }
        let row_off = start.saturating_sub(self.pos);
        Some((row_off, end - start.max(self.pos)))
    }

    /// Store the taps captured by the previous committed forward into the drafter's context
    /// rings, in `DF2_XS`-row slices. Called at the start of the next forward so the store
    /// lands after the caller has had its chance to stream tokens.
    pub(super) fn flush_pending_taps(&mut self) {
        let Some((row_off, rows, pos0)) = self.pending_taps.take() else {
            return;
        };
        let Some(dr) = self.drafter.as_mut() else {
            return;
        };
        let hidden = self.geom.hidden;
        let mut done = 0;
        while done < rows {
            let n = (rows - done).min(DF2_XS);
            let need_sync = done > 0;
            for (ri, r) in self.ranks.iter().enumerate() {
                // SAFETY: `tap_buf` holds `5 * MAX_BATCH * hidden` floats on each rank; the
                // window rows were captured by the previous forward on `r.s`.
                let base = unsafe { r.tap_buf.ptr().add((row_off + done) * hidden) };
                dr.store_context_rank(ri, base, MAX_BATCH, n, pos0 + done, need_sync);
            }
            done += n;
        }
    }

    fn prefill_chunks(
        &mut self,
        tokens: &[u32],
        score_last: bool,
        sample_k: SampleTopK,
    ) -> Result<Vec<u32>, String> {
        if tokens.is_empty() {
            return Err("prefill requires at least 1 token".into());
        }
        let n_chunks = tokens.len().div_ceil(MAX_BATCH);
        let mut last_am = Vec::new();
        for (ci, chunk) in tokens.chunks(MAX_BATCH).enumerate() {
            let head = if score_last && ci + 1 == n_chunks {
                HeadMode::LastRow { sample_k }
            } else {
                HeadMode::None
            };
            let (am, _) = self.forward_chunk_with_head(chunk, head, None)?;
            if score_last && ci + 1 == n_chunks {
                last_am = am;
            }
        }
        if score_last {
            self.prompt_len = None;
        }
        Ok(last_am)
    }

    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
        self.prompt_len = Some(tokens.len());
        let am = self.prefill_chunks(tokens, true, SampleTopK::None)?;
        am.last()
            .copied()
            .ok_or_else(|| "empty argmax from final prefill chunk".into())
    }

    pub fn score(&mut self, tokens: &[u32]) -> Result<(f64, usize), String> {
        if tokens.len() < 2 {
            return Err("score requires at least 2 tokens".into());
        }
        self.reset();
        self.prompt_len = Some(tokens.len());
        let vocab = self.geom.vocab;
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
                let row = &logits[t * vocab..(t + 1) * vocab];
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

    /// B=1 decode step with in-kernel state commit: no verify snapshots, no rollback pass.
    fn decode_one(&mut self, token: u32, sample_k: SampleTopK) -> Result<u32, String> {
        let (am, _) =
            self.forward_chunk_with_head(&[token], HeadMode::LastRow { sample_k }, None)?;
        am.first()
            .copied()
            .ok_or_else(|| "decode step scored no rows".to_string())
    }

    /// Sample one token for `row` from the per-rank top-K candidates downloaded with the last
    /// scored forward (or a single-row GPU reduction when the last forward ran without
    /// pre-batched sampling). Returns `None` without advancing `rng` when `top_k > 256` or when
    /// `top_k == 0` with neither `top_p` nor `min_p` bounded by top-256.
    pub fn sample_row_gpu(&self, row: usize, params: &SampleParams, rng: &mut Rng) -> Option<u32> {
        assert!(
            row < self.last_scored_rows,
            "sample_row_gpu({row}) out of bounds (last_scored_rows={})",
            self.last_scored_rows
        );
        if params.top_k > SAMPLE_K_MAX {
            return None;
        }
        let k_req = if params.top_k > 0 {
            params.top_k.min(self.geom.vocab)
        } else {
            SAMPLE_K_MAX.min(self.geom.vocab)
        };
        if k_req == 0 {
            return None;
        }

        let mut merged: Vec<(u32, f32)> = Vec::with_capacity(self.ranks.len() * k_req);
        let mut shard_stats: Vec<(f64, f64)> = Vec::with_capacity(self.ranks.len());

        let cache_ready = self.sample_cache.len() == self.ranks.len()
            && self.sample_cache.iter().zip(&self.ranks).all(|(c, r)| {
                c.k_shard >= k_req.min(r.w.vocab_n)
                    && (row + 1) * c.k_shard <= c.ids.len()
                    && (row + 1) * 2 <= c.stats.len()
            });

        if cache_ready {
            for c in &self.sample_cache {
                let k = c.k_shard;
                for j in 0..k {
                    let id = c.ids[row * k + j];
                    if id >= 0 && (id as usize) < self.geom.vocab {
                        merged.push((id as u32, c.vals[row * k + j]));
                    }
                }
                shard_stats.push((c.stats[2 * row] as f64, c.stats[2 * row + 1] as f64));
            }
        } else {
            for r in &self.ranks {
                let k_shard = k_req.min(r.w.vocab_n);
                hip::set_device(r.dev);
                // SAFETY: `row < self.last_scored_rows <= MAX_BATCH` and `r.logits` holds
                // `MAX_BATCH * r.w.vocab_n` floats; all `sample_*` buffers live on `r.dev`.
                unsafe {
                    let row_ptr = r.logits.ptr().add(row * r.w.vocab_n);
                    hip::fk_sample_topk_shard(
                        r.s,
                        row_ptr,
                        r.w.vocab_n as i32,
                        r.w.vocab0 as i32,
                        k_shard as i32,
                        r.sample_part_i.ptr(),
                        r.sample_part_v.ptr(),
                        r.sample_part_stats.ptr(),
                        r.sample_out_i.ptr(),
                        r.sample_out_v.ptr(),
                        r.sample_out_stats.ptr(),
                        1,
                    );
                }
            }
            for r in &self.ranks {
                let k_shard = k_req.min(r.w.vocab_n);
                hip::set_device(r.dev);
                let mut ids = vec![0i32; k_shard];
                let mut vals = vec![0.0f32; k_shard];
                let mut stats = [0.0f32; 2];
                // SAFETY: host buffers remain live and unaccessed until `hip::sync(r.s)` below.
                unsafe {
                    r.sample_out_i.download(&mut ids, r.s);
                    r.sample_out_v.download(&mut vals, r.s);
                    r.sample_out_stats.download(&mut stats, r.s);
                }
                hip::sync(r.s);
                shard_stats.push((stats[0] as f64, stats[1] as f64));
                for (&id, &v) in ids.iter().zip(&vals) {
                    if id >= 0 && (id as usize) < self.geom.vocab {
                        merged.push((id as u32, v));
                    }
                }
            }
        }

        merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        merged.truncate(k_req);

        let mut global_max = f64::NEG_INFINITY;
        for &(m, _) in &shard_stats {
            if m > global_max {
                global_max = m;
            }
        }
        let mut global_sum_exp = 0.0f64;
        if global_max.is_finite() {
            for &(m, l) in &shard_stats {
                if m.is_finite() {
                    global_sum_exp += l * (m - global_max).exp();
                }
            }
        }

        sample_from_top_candidates(&merged, global_max, global_sum_exp, params, rng)
    }
}

impl ServeBackend for QwenEngine {
    fn reset(&mut self, _slot: usize) {
        QwenEngine::reset(self);
    }

    fn prefill_len(&mut self, prompt_len: usize) {
        self.prompt_len = Some(prompt_len);
    }

    fn step(&mut self, groups: &[(usize, &[u32], StepMode)]) -> Vec<RowOut> {
        assert_eq!(
            groups.len(),
            1,
            "QwenEngine serve currently supports n_slots = 1"
        );
        let (_, tokens, mode) = groups[0];
        match mode {
            StepMode::PrefillOnly => {
                self.prefill_chunks(tokens, false, SampleTopK::None)
                    .expect("qwen prefill chunk");
                Vec::new()
            }
            StepMode::PrefillLast(sample_k) => self
                .prefill_chunks(tokens, true, sample_k)
                .expect("qwen prefill final chunk")
                .into_iter()
                .map(|token| RowOut { token })
                .collect(),
            StepMode::VerifyAll(sample_k) => {
                self.last_verify_tokens.clear();
                self.last_verify_tokens.extend_from_slice(tokens);
                let am = self
                    .verify_block_with_sample(tokens, sample_k)
                    .expect("qwen verify block");
                am.into_iter().map(|token| RowOut { token }).collect()
            }
            StepMode::DecodeOne(sample_k) => {
                assert_eq!(tokens.len(), 1, "DecodeOne scores exactly one row");
                let token = self
                    .decode_one(tokens[0], sample_k)
                    .expect("qwen decode step");
                vec![RowOut { token }]
            }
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

    fn sample_row(&self, row: usize, params: &SampleParams, rng: &mut Rng) -> Option<u32> {
        self.sample_row_gpu(row, params, rng)
    }
}

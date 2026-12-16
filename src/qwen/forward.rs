//! Qwen per-chunk forward pass: embedding, layers, final mixer and logits.

use std::collections::BTreeMap;

use crate::hip;
use crate::qwen::dflash::DF2_TAP_LAYERS;
use crate::qwen::geom::{AttnKind, FfnKind, GdnGateAct};
use crate::qwen::is_parity_layer;
use crate::qwen::weights::{AttnWeights, FfnWeights, FinalNormWeights};

use super::engine::{MAX_BATCH, QwenEngine};

/// Per-kernel timing recorder used by `profile_chunk`. All events are placed on
/// rank 0's stream; nothing is recorded unless a `Tracer` is supplied.
pub(super) struct Tracer {
    acc: BTreeMap<&'static str, f64>,
    e0: hip::Event,
    e1: hip::Event,
    dev: usize,
    stream: hip::Stream,
}

impl Tracer {
    pub(super) fn new(dev: usize, stream: hip::Stream) -> Self {
        hip::set_device(dev);
        Self {
            acc: BTreeMap::new(),
            e0: hip::event_create(),
            e1: hip::event_create(),
            dev,
            stream,
        }
    }

    fn begin(&mut self) {
        hip::set_device(self.dev);
        hip::event_record(self.e0, self.stream);
    }

    fn end(&mut self, name: &'static str) {
        hip::set_device(self.dev);
        hip::event_record(self.e1, self.stream);
        let dt = hip::event_elapsed_ms(self.e0, self.e1) as f64;
        *self.acc.entry(name).or_insert(0.0) += dt;
    }

    pub(super) fn finish(mut self) -> Vec<(&'static str, f64)> {
        let mut out: Vec<(&'static str, f64)> = std::mem::take(&mut self.acc).into_iter().collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }
}

impl Drop for Tracer {
    fn drop(&mut self) {
        hip::set_device(self.dev);
        hip::event_destroy(self.e0);
        hip::event_destroy(self.e1);
    }
}

macro_rules! k {
    ($tr:expr, $name:expr, $body:block) => {{
        let __tr: &mut Option<&mut Tracer> = &mut $tr;
        if __tr.is_none() {
            $body;
        } else {
            let t = __tr.as_deref_mut().expect("checked non-empty above");
            t.begin();
            $body;
            t.end($name);
        }
    }};
}

/// Controls which rows run through final norm, `lm_head`, and `fk_argmax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeadMode {
    /// Skip final norm, `lm_head`, and argmax (intermediate prefill chunks).
    None,
    /// Score only row `b - 1`, writing it into row 0 of `r.mixed`, `r.logits`, and `r.best`.
    LastRow,
    /// Score all `b` rows into rows `0..b` of `r.mixed`, `r.logits`, and `r.best`.
    AllRows { want_logits: bool },
}

impl QwenEngine {
    /// Run one chunk (`1 <= tokens.len() <= MAX_BATCH`) through all layers + final mixer +
    /// lm_head. Returns full `[B, VOCAB]` logits when `want_logits` is true.
    pub fn forward_chunk(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        self.forward_chunk_with_head(tokens, HeadMode::AllRows { want_logits }, dumps)
    }

    pub(super) fn forward_chunk_with_head(
        &mut self,
        tokens: &[u32],
        head: HeadMode,
        dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let capture_taps = self.drafter.is_some();
        let res = self.forward_inner(tokens, head, true, capture_taps, dumps, None)?;
        if let Some(dr) = &mut self.drafter {
            dr.store_context(self.ranks[0].tap_buf.ptr(), MAX_BATCH, tokens.len());
        }
        self.pos += tokens.len();
        Ok(res)
    }

    /// Run one chunk through every layer, plus optional final mixer and `lm_head` per `head`.
    ///
    /// `tr` records per-kernel timings on rank 0's stream when supplied; it only
    /// observes the launches, so the traced and untraced paths do identical work.
    pub(super) fn forward_inner(
        &mut self,
        tokens: &[u32],
        head: HeadMode,
        commit: bool,
        capture_taps: bool,
        mut dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
        mut tr: Option<&mut Tracer>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let b = tokens.len();
        if b == 0 || b > MAX_BATCH {
            return Err(format!("chunk size {b} out of range 1..={MAX_BATCH}"));
        }
        let vocab = self.geom.vocab;
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(format!("token id {bad} out of range (vocab size {vocab})"));
        }
        if self.pos + b > self.max_ctx {
            return Err(format!(
                "context {} exceeds max_ctx {}",
                self.pos + b,
                self.max_ctx
            ));
        }

        let pos0 = self.pos;
        let hidden = self.geom.hidden;
        let hc_dim = self.geom.hc_dim();
        let hc_rank = self.geom.hc_rank();
        let hc_streams = self.geom.hc_streams();
        let eps = self.geom.rms_norm_eps;
        let gate_is_silu = i32::from(self.geom.gdn_gate_act == GdnGateAct::Silu);
        let gdn_d = self.geom.gdn_d;
        let head_dim = self.geom.head_dim;

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let ple_ids = self
            .ple_hasher
            .as_mut()
            .map(|h| h.hash_tokens(tokens, commit));

        k!(tr, "01_embed", {
            for r in &self.ranks {
                hip::set_device(r.dev);
                unsafe {
                    r.tok_buf.upload(&tok_i32, r.s);
                    if let Some(ids) = &ple_ids {
                        r.ple_row_ids.upload(ids, r.s);
                    }
                    hip::fk_embed_int8row(
                        r.s,
                        r.w.embed_u8.ptr(),
                        r.w.embed_scale.ptr(),
                        r.tok_buf.ptr(),
                        r.h4.ptr(),
                        hidden as i32,
                        b as i32,
                        hc_streams as i32,
                    );
                }
            }
        });
        if let Some(d) = dumps.as_deref_mut() {
            let h4 = Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim);
            let mut emb = Vec::with_capacity(b * hidden);
            for t in 0..b {
                emb.extend_from_slice(&h4[t * hc_dim..t * hc_dim + hidden]);
            }
            d.insert("embed".into(), emb);
        }

        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;

        for l in 0..self.geom.n_layers {
            if let Some(ple_cfg) = self.geom.ple
                && ple_cfg.layer == l
            {
                k!(tr, "02_ple", {
                    let mut needs_ar = false;
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let ple = r.w.layers[l]
                            .ple
                            .as_ref()
                            .expect("PLE weights at ple_layer");
                        needs_ar = ple.needs_allreduce;
                        unsafe {
                            hip::fk_ple_gather_t4(
                                r.s,
                                ple.shard_streams_ptrs.ptr() as *const *const u32,
                                ple.shard_scales_ptrs.ptr() as *const *const u16,
                                r.ple_row_ids.ptr(),
                                r.ple_emb.ptr(),
                                ple.shard_base as i32,
                                ple.n_local_shards as i32,
                                ple_cfg.shard_rows as i32,
                                ple_cfg.n_heads as i32,
                                ple.unit,
                                b as i32,
                            );
                        }
                    }
                    if needs_ar {
                        self.allreduce_ple_inplace(b);
                    }
                    for r in &self.ranks {
                        hip::set_device(r.dev);
                        let ple = r.w.layers[l]
                            .ple
                            .as_ref()
                            .expect("PLE weights at ple_layer");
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
                                hidden as i32,
                                b as i32,
                                eps,
                            );
                            hip::fk_ple_conv_add(
                                r.s,
                                r.ple_gv.ptr(),
                                r.ple_gvn.ptr(),
                                ple.conv1d.ptr(),
                                r.ple_conv_state.ptr(),
                                r.h4.ptr(),
                                hc_dim as i32,
                                b as i32,
                                pos0 as i32,
                                i32::from(commit),
                            );
                            if !commit {
                                hip::copy_d2d(
                                    r.verify_ple_gvn.ptr(),
                                    r.ple_gvn.ptr(),
                                    b * hc_dim,
                                    r.s,
                                );
                            }
                        }
                    }
                });
                if let Some(d) = dumps.as_deref_mut() {
                    d.insert(
                        format!("layer_{l}_after_ple"),
                        Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim),
                    );
                }
            }

            let is_full = self.geom.is_full_attn(l);
            let tap_plane = if capture_taps {
                DF2_TAP_LAYERS.iter().position(|&tl| tl == l)
            } else {
                None
            };
            for (ri, r) in self.ranks.iter().enumerate() {
                hip::set_device(r.dev);
                let lw = &r.w.layers[l];
                k!(tr, "03_hc_mix_attn", {
                    Self::run_residual_norm(r, &lw.attn_res, b, &self.geom);
                    if ri == 0
                        && let Some(tp_slot) = tap_plane
                    {
                        unsafe {
                            hip::copy_d2d(
                                r.tap_buf.ptr().add(tp_slot * MAX_BATCH * hidden),
                                r.mixed.ptr(),
                                b * hidden,
                                r.s,
                            );
                        }
                    }
                });
                match &lw.attn {
                    AttnWeights::Gdn(gdn) => {
                        let conv_dim = (2 * gdn.hk_local + gdn.hv_local) * gdn_d;
                        let qkvz_stride = gdn.in_proj_qkvz.rows();
                        let ab_stride = 2 * gdn.hv_local;
                        k!(tr, "04_gdn_in_proj", {
                            Self::run_proj(
                                r,
                                &gdn.in_proj_qkvz,
                                r.mixed.ptr(),
                                r.qkv_in.ptr(),
                                b,
                                true,
                            );
                        });
                        k!(tr, "05_gdn_conv_step", {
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
                                    hidden as i32,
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
                                    i32::from(commit),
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
                                    eps,
                                    i32::from(commit),
                                    gate_is_silu,
                                );
                            }
                        });
                        k!(tr, "06_gdn_out_proj", {
                            Self::run_proj(
                                r,
                                &gdn.out_proj,
                                r.attn_core.ptr(),
                                r.own_out.ptr(),
                                b,
                                true,
                            );
                        });
                    }
                    AttnWeights::Full(attn) => {
                        let kv_half = attn.hkv_local * head_dim;
                        let kv_stride = 2 * kv_half;
                        k!(tr, "07a_qsa_proj_prep", {
                            Self::run_proj(r, &attn.q_proj, r.mixed.ptr(), r.qkv_in.ptr(), b, true);
                            Self::run_paired_proj(
                                r,
                                &attn.kv_proj,
                                r.mixed.ptr(),
                                r.kv_buf.ptr(),
                                kv_half,
                                b,
                            );
                        });
                        unsafe {
                            k!(tr, "07a_qsa_proj_prep", {
                                hip::fk_qsa_prep(
                                    r.s,
                                    r.qkv_in.ptr(),
                                    r.kv_buf.ptr(),
                                    r.kv_buf.ptr().add(kv_half),
                                    attn.q_norm.ptr(),
                                    attn.k_norm.ptr(),
                                    r.q_rot.ptr(),
                                    r.qsa_kc[qsa_idx].ptr(),
                                    r.qsa_vc[qsa_idx].ptr(),
                                    attn.hq_local as i32,
                                    attn.hkv_local as i32,
                                    kv_stride as i32,
                                    pos0 as i32,
                                    self.geom.rotary_dim as i32,
                                    self.geom.rope_theta,
                                    b as i32,
                                    eps,
                                    1,
                                );
                            });
                            let mut ran_sparse = false;
                            if let (
                                Some(idx),
                                AttnKind::Qsa {
                                    budget,
                                    idx_hq,
                                    idx_dim,
                                    ..
                                },
                            ) = (&attn.indexer, self.geom.attn)
                            {
                                k!(tr, "07b_qsa_idx_prep", {
                                    let idx_qk_out = ((idx_hq + 1) * idx_dim) as i32;
                                    hip::fk_bf16_gemm(
                                        r.s,
                                        idx.qk_proj.ptr(),
                                        r.mixed.ptr(),
                                        r.idx_qk.ptr(),
                                        idx_qk_out,
                                        hidden as i32,
                                        b as i32,
                                        idx_qk_out,
                                    );
                                    hip::fk_qsa_idx_qk(
                                        r.s,
                                        r.idx_qk.ptr(),
                                        idx.q_norm.ptr(),
                                        r.idx_q.ptr(),
                                        r.idx_k_raw.ptr(),
                                        pos0 as i32,
                                        b as i32,
                                    );
                                    hip::fk_qsa_idx_finalize(
                                        r.s,
                                        r.idx_k_raw.ptr(),
                                        idx.k_norm.ptr(),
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
                                });
                                if pos0 + b > budget {
                                    k!(tr, "07c_qsa_idx_sel", {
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
                                    });
                                    k!(tr, "07d_qsa_attn", {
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
                                            attn.hq_local as i32,
                                            attn.hkv_local as i32,
                                            attn.q_head_start as i32,
                                            attn.kv_head_start as i32,
                                            attn.kv_group_size as i32,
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
                                            attn.hq_local as i32,
                                            b as i32,
                                        );
                                    });
                                    ran_sparse = true;
                                }
                            }
                            if !ran_sparse {
                                k!(tr, "07d_qsa_attn", {
                                    hip::fk_qsa_attn(
                                        r.s,
                                        r.q_rot.ptr(),
                                        r.qkv_in.ptr(),
                                        r.qsa_kc[qsa_idx].ptr(),
                                        r.qsa_vc[qsa_idx].ptr(),
                                        r.attn_core.ptr(),
                                        attn.hq_local as i32,
                                        attn.hkv_local as i32,
                                        attn.q_head_start as i32,
                                        attn.kv_head_start as i32,
                                        attn.kv_group_size as i32,
                                        pos0 as i32,
                                        b as i32,
                                    );
                                });
                            }
                        }
                        k!(tr, "07e_qsa_oproj", {
                            Self::run_proj(
                                r,
                                &attn.o_proj,
                                r.attn_core.ptr(),
                                r.own_out.ptr(),
                                b,
                                true,
                            );
                        });
                    }
                }
            }
            if is_full {
                qsa_idx += 1;
            } else {
                gdn_idx += 1;
            }
            k!(tr, "08_xchg_inject_attn", {
                self.exchange_residual(b);
            });
            if let Some(d) = dumps.as_deref_mut()
                && (l == 0 || is_full)
            {
                d.insert(
                    format!("layer_{l}_after_attn"),
                    Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim),
                );
            }

            for r in &self.ranks {
                hip::set_device(r.dev);
                let lw = &r.w.layers[l];
                k!(tr, "09_hc_mix_mlp", {
                    Self::run_residual_norm(r, &lw.mlp_res, b, &self.geom);
                });
                match &lw.ffn {
                    FfnWeights::Moe(moe) => {
                        let FfnKind::Moe {
                            n_experts, top_k, ..
                        } = self.geom.ffn
                        else {
                            unreachable!()
                        };
                        let n_pairs = (b * top_k) as i32;
                        let gu_rows = (2 * moe.inter_local) as i32;
                        let xs = r.xs;
                        unsafe {
                            k!(tr, "10_moe_router", {
                                hip::fk_bf16_gemm(
                                    r.s,
                                    moe.router.ptr(),
                                    r.mixed.ptr(),
                                    r.router_logits.ptr(),
                                    n_experts as i32,
                                    hidden as i32,
                                    b as i32,
                                    n_experts as i32,
                                );
                                hip::fk_moe_route(
                                    r.s,
                                    r.router_logits.ptr(),
                                    r.moe_tok_idx.ptr(),
                                    r.moe_exp_ids.ptr(),
                                    r.moe_weights.ptr(),
                                    b as i32,
                                    n_experts as i32,
                                    top_k as i32,
                                    moe.expert_offset as i32,
                                    (moe.expert_offset + moe.n_local_experts) as i32,
                                );
                            });
                            k!(tr, "11_moe_routed", {
                                hip::fk_had_quant(
                                    r.s,
                                    r.mixed.ptr(),
                                    moe.gu_sign_in.ptr(),
                                    hidden as i32,
                                    moe.gu_rot_in as i32,
                                    b as i32,
                                    r.xq.ptr(),
                                    r.xd.ptr(),
                                    r.xtot.ptr(),
                                    xs,
                                );
                                if b == 1 {
                                    hip::fk_moe_pairs(
                                        r.s,
                                        moe.gu_streams.ptr(),
                                        moe.gu_word_off.ptr(),
                                        moe.gu_is_t6.ptr(),
                                        moe.gu_srow.ptr(),
                                        moe.gu_units.ptr(),
                                        gu_rows,
                                        hidden as i32,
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
                                        moe.inter_local as i32,
                                        moe.down_rot_in as i32,
                                    );
                                    hip::fk_moe_pairs(
                                        r.s,
                                        moe.down_streams.ptr(),
                                        moe.down_word_off.ptr(),
                                        moe.down_is_t6.ptr(),
                                        moe.down_srow.ptr(),
                                        moe.down_units.ptr(),
                                        hidden as i32,
                                        moe.inter_local as i32,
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
                                    let max_g =
                                        n_pairs.min(moe.n_local_experts as i32 + (n_pairs / 16));
                                    hip::fk_moe_group(
                                        r.s,
                                        r.moe_tok_idx.ptr(),
                                        r.moe_exp_ids.ptr(),
                                        n_pairs,
                                        moe.n_local_experts as i32,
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
                                        gu_rows,
                                        hidden as i32,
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
                                        moe.inter_local as i32,
                                        moe.down_rot_in as i32,
                                    );
                                    hip::fk_moe_grouped(
                                        r.s,
                                        moe.down_streams.ptr(),
                                        moe.down_word_off.ptr(),
                                        moe.down_is_t6.ptr(),
                                        moe.down_srow.ptr(),
                                        moe.down_units.ptr(),
                                        hidden as i32,
                                        moe.inter_local as i32,
                                        max_g,
                                        r.moe_n_groups.ptr(),
                                        r.moe_grp_exp.ptr(),
                                        r.moe_grp_cnt.ptr(),
                                        r.moe_grp_pairs.ptr(),
                                        r.moe_grp_pairs.ptr(),
                                        r.xq.ptr(),
                                        r.xd.ptr(),
                                        r.xtot.ptr(),
                                        xs,
                                        r.moe_dn_y.ptr(),
                                    );
                                }
                                hip::fk_moe_down_unrot_reduce(
                                    r.s,
                                    r.moe_dn_y.ptr(),
                                    moe.down_out_signs.ptr(),
                                    r.moe_exp_ids.ptr(),
                                    r.moe_weights.ptr(),
                                    r.own_out.ptr(),
                                    hidden as i32,
                                    top_k as i32,
                                    b as i32,
                                );
                            });
                            k!(tr, "12_moe_shared", {
                                if let Some(sh) = &moe.shared {
                                    let sh_local = sh.inter_local as i32;
                                    hip::fk_shared_gate_up_swiglu(
                                        r.s,
                                        sh.gate.ptr(),
                                        sh.up.ptr(),
                                        sh.gate_proj.ptr(),
                                        r.mixed.ptr(),
                                        r.sh_act.ptr(),
                                        r.sh_gsc.ptr(),
                                        sh_local,
                                        hidden as i32,
                                        b as i32,
                                    );
                                    hip::fk_shared_down_add(
                                        r.s,
                                        sh.down.ptr(),
                                        r.sh_act.ptr(),
                                        r.sh_gsc.ptr(),
                                        r.own_out.ptr(),
                                        hidden as i32,
                                        sh_local,
                                        b as i32,
                                    );
                                }
                            });
                        }
                    }
                    FfnWeights::DenseSwiGlu(dense) => {
                        k!(tr, "11_dense_mlp", {
                            Self::run_paired_proj(
                                r,
                                &dense.gate_up,
                                r.mixed.ptr(),
                                r.dense_gu.ptr(),
                                dense.inter_local,
                                b,
                            );
                            // SAFETY: `dense_gu` ([MAX_BATCH, 2*inter_local]) and `dense_act` ([MAX_BATCH, inter_local]) are allocated on `r.dev`.
                            unsafe {
                                hip::fk_swiglu_split(
                                    r.s,
                                    r.dense_gu.ptr(),
                                    r.dense_act.ptr(),
                                    dense.inter_local as i32,
                                    b as i32,
                                );
                            }
                            Self::run_proj(
                                r,
                                &dense.down,
                                r.dense_act.ptr(),
                                r.own_out.ptr(),
                                b,
                                true,
                            );
                        });
                    }
                }
            }
            k!(tr, "13_xchg_inject_mlp", {
                self.exchange_residual(b);
            });
            if let Some(d) = dumps.as_deref_mut()
                && is_parity_layer(l, self.geom.n_layers)
            {
                d.insert(
                    format!("layer_{l}"),
                    Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim),
                );
            }
        }

        let (head_b, row_off, want_logits) = match head {
            HeadMode::None => (0, 0, false),
            HeadMode::LastRow => (1, (b - 1) * hc_dim, false),
            HeadMode::AllRows { want_logits } => (b, 0, want_logits),
        };

        if head_b > 0 {
            for r in &self.ranks {
                hip::set_device(r.dev);
                // SAFETY: `row_off + head_b * hc_dim == b * hc_dim <= MAX_BATCH * hc_dim`,
                // and `hc_dim` is a multiple of 128 floats (512-byte aligned).
                let h4_src = unsafe { r.h4.ptr().add(row_off) };
                match &r.w.final_norm {
                    FinalNormWeights::HyperConn(fhc) => unsafe {
                        hip::fk_hc_norm(
                            r.s,
                            h4_src,
                            fhc.hc_norm.ptr(),
                            r.hc_normed.ptr(),
                            r.hc_scaled.ptr(),
                            hidden as i32,
                            head_b as i32,
                            eps,
                        );
                        hip::fk_bf16_gemm(
                            r.s,
                            fhc.w_down.ptr(),
                            r.hc_scaled.ptr(),
                            r.hc_lora.ptr(),
                            hc_rank as i32,
                            hc_dim as i32,
                            head_b as i32,
                            hc_rank as i32,
                        );
                        hip::fk_silu_inplace(r.s, r.hc_lora.ptr(), (head_b * hc_rank) as i32);
                        hip::fk_bf16_gemm(
                            r.s,
                            fhc.w_up.ptr(),
                            r.hc_lora.ptr(),
                            r.hc_mix_w.ptr(),
                            hc_dim as i32,
                            hc_rank as i32,
                            head_b as i32,
                            hc_dim as i32,
                        );
                        hip::fk_hc_mix_combine(
                            r.s,
                            r.hc_mix_w.ptr(),
                            r.hc_normed.ptr(),
                            r.mixed.ptr(),
                            hidden as i32,
                            head_b as i32,
                        );
                    },
                    // SAFETY: `h4_src` covers `head_b * hidden` floats; `nw` and `r.mixed`
                    // are allocated on `r.dev` for `MAX_BATCH * hidden`.
                    FinalNormWeights::RmsNorm(nw) => unsafe {
                        hip::fk_rmsnorm(
                            r.s,
                            h4_src,
                            nw.ptr(),
                            r.mixed.ptr(),
                            hidden as i32,
                            head_b as i32,
                            eps,
                            1,
                        );
                    },
                }
                Self::run_proj(r, &r.w.lm_head, r.mixed.ptr(), r.logits.ptr(), head_b, true);
                // SAFETY: `r.logits` holds `head_b * vocab_n` floats and `r.best` holds `MAX_BATCH * 2` ints.
                unsafe {
                    hip::fk_argmax(
                        r.s,
                        r.logits.ptr(),
                        r.w.vocab_n as i64,
                        r.w.vocab_n as i64,
                        head_b as i32,
                        r.best.ptr(),
                    );
                }
            }
            if let Some(d) = dumps {
                d.insert(
                    "final_mix".into(),
                    Self::dump_buf(&self.ranks[0], &self.ranks[0].mixed, head_b * hidden),
                );
            }
        }

        let mut best_per_rank = Vec::with_capacity(self.ranks.len());
        let mut timed_out_dev = None;
        k!(tr, "14_final_hc_head", {
            for r in &self.ranks {
                hip::set_device(r.dev);
                let mut host = vec![0i32; head_b * 2];
                let mut err = [0i32; 1];
                // SAFETY: `host` and `err` remain live and unaccessed until `hip::sync(r.s)` below.
                // Synchronizing `r.s` here also completes async `tok_buf`/`ple_row_ids` uploads
                // before their host buffers drop at function return.
                unsafe {
                    if head_b > 0 {
                        r.best.download(&mut host, r.s);
                    }
                    r.err.download(&mut err, r.s);
                }
                hip::sync(r.s);
                if err[0] != 0 && timed_out_dev.is_none() {
                    timed_out_dev = Some(r.dev);
                }
                if head_b > 0 {
                    best_per_rank.push((r.w.vocab0, host));
                }
            }
        });
        if let Some(dev) = timed_out_dev {
            self.last_scored_rows = 0;
            self.reset_p2p_state();
            return Err(format!("BAR1 P2P allreduce timed out on GPU {dev}"));
        }

        self.last_scored_rows = head_b;
        if head_b == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut argmax = Vec::with_capacity(head_b);
        for t in 0..head_b {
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
            let mut full = vec![0.0f32; head_b * vocab];
            for r in &self.ranks {
                hip::set_device(r.dev);
                let mut part = vec![0.0f32; head_b * r.w.vocab_n];
                // SAFETY: `part` remains live until `hip::sync(r.s)` immediately below.
                unsafe { r.logits.download(&mut part, r.s) };
                hip::sync(r.s);
                for t in 0..head_b {
                    full[t * vocab + r.w.vocab0..t * vocab + r.w.vocab0 + r.w.vocab_n]
                        .copy_from_slice(&part[t * r.w.vocab_n..(t + 1) * r.w.vocab_n]);
                }
            }
            full
        } else {
            Vec::new()
        };

        Ok((argmax, logits_out))
    }
}

//! Qwen per-chunk forward pass: embedding, layers, final mixer and logits.

use std::collections::BTreeMap;

use crate::hip;
use crate::qwen::dflash::DF2_TAP_LAYERS;
use crate::qwen::geom::{AttnKind, FfnKind, GdnGateAct};
use crate::qwen::is_parity_layer;
use crate::qwen::weights::{AttnWeights, FfnWeights, FinalNormWeights};
use crate::sched::SampleTopK;

use super::engine::{
    MAX_BATCH, QwenEngine, RankTopK, SAMPLE_K_MAX, SAMPLE_ROWS_MAX, VERIFY_MAX_BATCH,
};

/// Controls which rows run through final norm, `lm_head`, and `fk_argmax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeadMode {
    /// Skip final norm, `lm_head`, and argmax (intermediate prefill chunks).
    None,
    /// Score only row `b - 1`, writing it into row 0 of `r.mixed`, `r.logits`, and `r.best`.
    LastRow { sample_k: SampleTopK },
    /// Score all `b` rows into rows `0..b` of `r.mixed`, `r.logits`, and `r.best`.
    AllRows {
        want_logits: bool,
        sample_k: SampleTopK,
    },
}

/// Fixed-shape key for per-rank captured HIP Graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GraphKey {
    b: usize,
    head_b: usize,
    row_off: usize,
    sample_k: SampleTopK,
    commit: bool,
    capture_taps: bool,
    qsa_sparse: bool,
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
        self.forward_chunk_with_head(
            tokens,
            HeadMode::AllRows {
                want_logits,
                sample_k: SampleTopK::None,
            },
            dumps,
        )
    }

    pub(super) fn forward_chunk_with_head(
        &mut self,
        tokens: &[u32],
        head: HeadMode,
        dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let window = self.tap_window(tokens.len());
        let capture_taps = self.drafter.is_some() && window.is_some();
        let res = self.forward_inner(tokens, head, true, capture_taps, dumps)?;
        if let (true, Some((row_off, rows))) = (capture_taps, window) {
            self.pending_taps = Some((row_off, rows, self.pos + row_off));
        }
        self.pos += tokens.len();
        Ok(res)
    }

    fn launch_rank_embed(&self, rank_idx: usize, b: usize) {
        let r = &self.ranks[rank_idx];
        let hidden = self.geom.hidden;
        let hc_streams = self.geom.hc_streams();
        hip::set_device(r.dev);
        // SAFETY: `tok_buf` holds `b` validated token IDs and `h4` holds `MAX_BATCH * hc_dim`.
        unsafe {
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

    fn launch_rank_ple_gather(&self, rank_idx: usize, l: usize, b: usize) -> bool {
        let ple_cfg = self.geom.ple.expect("PLE config at ple_layer");
        let r = &self.ranks[rank_idx];
        hip::set_device(r.dev);
        let ple = r.w.layers[l]
            .ple
            .as_ref()
            .expect("PLE weights at ple_layer");
        // SAFETY: `ple_row_ids` holds `b * ple_cfg.n_heads` row IDs uploaded on `r.s`.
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
        ple.needs_allreduce
    }

    fn launch_rank_ple_rest(&self, rank_idx: usize, l: usize, b: usize, commit: bool) {
        let r = &self.ranks[rank_idx];
        let hidden = self.geom.hidden;
        let hc_dim = self.geom.hc_dim();
        let eps = self.geom.rms_norm_eps;
        hip::set_device(r.dev);
        let ple = r.w.layers[l]
            .ple
            .as_ref()
            .expect("PLE weights at ple_layer");
        Self::run_plain8(r, &ple.key_proj, r.ple_emb.ptr(), r.ple_key.ptr(), b, true);
        Self::run_plain8(
            r,
            &ple.value_proj,
            r.ple_emb.ptr(),
            r.ple_val.ptr(),
            b,
            false,
        );
        // SAFETY: all PLE scratch buffers and `pos_buf` live on `r.dev` for `self`'s lifetime.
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
            let verify_ple = if commit {
                std::ptr::null_mut()
            } else {
                r.verify_ple_gvn.ptr()
            };
            hip::fk_ple_conv_add(
                r.s,
                r.ple_gv.ptr(),
                r.ple_gvn.ptr(),
                ple.conv1d.ptr(),
                r.ple_conv_state.ptr(),
                verify_ple,
                r.h4.ptr(),
                hc_dim as i32,
                b as i32,
                r.pos_buf.ptr(),
                i32::from(commit),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rank_attn_core(
        &self,
        rank_idx: usize,
        l: usize,
        gdn_idx: usize,
        qsa_idx: usize,
        b: usize,
        commit: bool,
        capture_taps: bool,
        qsa_sparse: bool,
        pending_p2p_bf16: bool,
        push_bf16: bool,
    ) {
        let r = &self.ranks[rank_idx];
        let hidden = self.geom.hidden;
        let eps = self.geom.rms_norm_eps;
        let gate_is_silu = i32::from(self.geom.gdn_gate_act == GdnGateAct::Silu);
        let gdn_d = self.geom.gdn_d;
        let head_dim = self.geom.head_dim;
        let tap_plane = if capture_taps {
            DF2_TAP_LAYERS.iter().position(|&tl| tl == l)
        } else {
            None
        };

        hip::set_device(r.dev);
        let lw = &r.w.layers[l];

        let p2p_recv = if pending_p2p_bf16 {
            Some((rank_idx, self.ranks.len()))
        } else {
            None
        };
        Self::run_residual_norm(r, &lw.attn_res, b, &self.geom, p2p_recv);
        if let Some(tp_slot) = tap_plane {
            // SAFETY: `tap_buf` holds `5 * MAX_BATCH * hidden` floats on every rank.
            unsafe {
                hip::copy_d2d(
                    r.tap_buf.ptr().add(tp_slot * MAX_BATCH * hidden),
                    r.mixed.ptr(),
                    b * hidden,
                    r.s,
                );
            }
        }

        match &lw.attn {
            AttnWeights::Gdn(gdn) => {
                let conv_dim = (2 * gdn.hk_local + gdn.hv_local) * gdn_d;
                let qkvz_stride = gdn.in_proj_qkvz.rows();
                let ab_stride = 2 * gdn.hv_local;

                Self::run_proj(r, &gdn.in_proj_qkvz, r.mixed.ptr(), r.qkv_in.ptr(), b, true);

                // SAFETY: all GDN weight, state, and scratch buffers live on `r.dev`.
                unsafe {
                    let gdn_conv_ring = self.geom.gdn_conv_k - 1;
                    let gdn_conv_state = r
                        .gdn_conv_states
                        .ptr()
                        .add(gdn_idx * gdn_conv_ring * conv_dim);
                    let gdn_state = r.gdn_states.ptr().add(gdn_idx * r.gdn_state_elems);
                    let verify_conv_dst = if commit {
                        std::ptr::null_mut()
                    } else {
                        r.verify_gdn_conv_in
                            .ptr()
                            .add(gdn_idx * VERIFY_MAX_BATCH * conv_dim)
                    };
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
                        gdn_conv_state,
                        verify_conv_dst,
                        r.qkv_out.ptr(),
                        conv_dim as i32,
                        qkvz_stride as i32,
                        b as i32,
                        r.pos_buf.ptr(),
                        i32::from(commit),
                    );
                    if b >= 64 && commit {
                        hip::fk_gdn_wy_prefill(
                            r.s,
                            gdn_state,
                            r.qkv_out.ptr(),
                            r.qkv_in.ptr().add(conv_dim),
                            r.ab_buf.ptr(),
                            r.ab_buf.ptr().add(gdn.hv_local),
                            gdn.a_log.ptr(),
                            gdn.dt_bias.ptr(),
                            gdn.norm_w.ptr(),
                            r.attn_core.ptr(),
                            r.gdn_wy_w.ptr(),
                            r.gdn_wy_u.ptr(),
                            r.gdn_wy_q.ptr(),
                            r.gdn_wy_k.ptr(),
                            r.gdn_wy_qk.ptr(),
                            r.gdn_wy_g_end.ptr(),
                            gdn.hk_local as i32,
                            gdn.hv_local as i32,
                            qkvz_stride as i32,
                            ab_stride as i32,
                            b as i32,
                            eps,
                            gate_is_silu,
                        );
                    } else {
                        let (vk_ptr, vv_ptr, vdb_ptr) = if commit {
                            (
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                            )
                        } else {
                            (
                                r.verify_gdn_k
                                    .ptr()
                                    .add(gdn_idx * VERIFY_MAX_BATCH * gdn.hk_local * gdn_d),
                                r.verify_gdn_v
                                    .ptr()
                                    .add(gdn_idx * VERIFY_MAX_BATCH * gdn.hv_local * gdn_d),
                                r.verify_gdn_db
                                    .ptr()
                                    .add(gdn_idx * VERIFY_MAX_BATCH * 2 * gdn.hv_local),
                            )
                        };
                        hip::fk_gdn_step(
                            r.s,
                            gdn_state,
                            vk_ptr,
                            vv_ptr,
                            vdb_ptr,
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
                }

                if let Some(out_signs) = Self::run_out_proj_maybe_defer_had(
                    r,
                    &gdn.out_proj,
                    r.attn_core.ptr(),
                    r.own_out.ptr(),
                    b,
                    push_bf16,
                ) {
                    self.push_residual_bf16_rank(rank_idx, b, out_signs, true);
                } else if push_bf16 {
                    self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
                }
            }
            AttnWeights::Full(attn) => {
                let kv_half = attn.hkv_local * head_dim;
                let kv_stride = 2 * kv_half;

                Self::run_proj(r, &attn.q_proj, r.mixed.ptr(), r.qkv_in.ptr(), b, true);
                Self::run_paired_proj(r, &attn.kv_proj, r.mixed.ptr(), r.kv_buf.ptr(), kv_half, b);

                // SAFETY: all KV cache, QSA indexer, and scratch buffers live on `r.dev`,
                // and `pos0 + b <= self.max_ctx` was validated at entry.
                unsafe {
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
                        r.pos_buf.ptr(),
                        self.geom.rotary_dim as i32,
                        self.geom.rope_theta,
                        b as i32,
                        eps,
                        1,
                    );

                    let mut ran_sparse = false;
                    if let (
                        Some(idx),
                        AttnKind::Qsa {
                            idx_hq, idx_dim, ..
                        },
                    ) = (&attn.indexer, self.geom.attn)
                    {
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
                            r.pos_buf.ptr(),
                            b as i32,
                        );
                        hip::fk_qsa_idx_finalize(
                            r.s,
                            r.idx_k_raw.ptr(),
                            idx.k_norm.ptr(),
                            r.idx_k_tail.ptr().add(qsa_idx * r.idx_tail_elems),
                            if commit {
                                std::ptr::null_mut()
                            } else {
                                r.verify_idx_tail_steps
                                    .ptr()
                                    .add(qsa_idx * VERIFY_MAX_BATCH * r.idx_tail_elems)
                            },
                            r.idx_kc[qsa_idx].ptr(),
                            r.pos_buf.ptr(),
                            b as i32,
                            i32::from(commit),
                        );

                        if qsa_sparse {
                            hip::fk_qsa_idx_score(
                                r.s,
                                r.idx_q.ptr(),
                                r.idx_kc[qsa_idx].ptr(),
                                r.idx_scores.ptr(),
                                r.pos_buf.ptr(),
                                b as i32,
                                r.idx_score_stride as i32,
                            );
                            hip::fk_qsa_idx_topk(
                                r.s,
                                r.idx_scores.ptr(),
                                r.idx_sel[qsa_idx].ptr(),
                                r.idx_sel_n[qsa_idx].ptr(),
                                r.pos_buf.ptr(),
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
                                attn.hq_local as i32,
                                attn.hkv_local as i32,
                                attn.q_head_start as i32,
                                attn.kv_head_start as i32,
                                attn.kv_group_size as i32,
                                r.pos_buf.ptr(),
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
                            ran_sparse = true;
                        }
                    }
                    if !ran_sparse {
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
                            r.pos_buf.ptr(),
                            b as i32,
                        );
                    }
                }

                if let Some(out_signs) = Self::run_out_proj_maybe_defer_had(
                    r,
                    &attn.o_proj,
                    r.attn_core.ptr(),
                    r.own_out.ptr(),
                    b,
                    push_bf16,
                ) {
                    self.push_residual_bf16_rank(rank_idx, b, out_signs, true);
                } else if push_bf16 {
                    self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
                }
            }
        }
    }

    fn launch_rank_mlp_core(
        &self,
        rank_idx: usize,
        l: usize,
        b: usize,
        pending_p2p_bf16: bool,
        push_bf16: bool,
    ) {
        let r = &self.ranks[rank_idx];
        let hidden = self.geom.hidden;
        hip::set_device(r.dev);
        let lw = &r.w.layers[l];

        let p2p_recv = if pending_p2p_bf16 {
            Some((rank_idx, self.ranks.len()))
        } else {
            None
        };
        Self::run_residual_norm(r, &lw.mlp_res, b, &self.geom, p2p_recv);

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
                let xs = i32::try_from((b * top_k).max(b)).expect("MoE xs overflow");
                let merged_route = n_experts == 256 && top_k <= 16 && b > 1;
                // SAFETY: all MoE weight, routing, and scratch buffers live on `r.dev`.
                unsafe {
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
                    if merged_route {
                        hip::fk_moe_route_group(
                            r.s,
                            r.router_logits.ptr(),
                            r.moe_tok_idx.ptr(),
                            r.moe_exp_ids.ptr(),
                            r.moe_weights.ptr(),
                            r.moe_n_groups.ptr(),
                            r.moe_grp_exp.ptr(),
                            r.moe_grp_cnt.ptr(),
                            r.moe_grp_pairs.ptr(),
                            r.moe_grp_toks.ptr(),
                            b as i32,
                            top_k as i32,
                            moe.expert_offset as i32,
                            (moe.expert_offset + moe.n_local_experts) as i32,
                            moe.n_local_experts as i32,
                        );
                    } else {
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
                    }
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
                    if let Some(sh) = &moe.shared {
                        hip::fk_shared_gate_up_swiglu_plain8(
                            r.s,
                            sh.gate_u8.ptr(),
                            sh.gate_srow.ptr(),
                            sh.up_u8.ptr(),
                            sh.up_srow.ptr(),
                            sh.gate_proj.ptr(),
                            r.mixed.ptr(),
                            r.xq.ptr(),
                            r.xd.ptr(),
                            xs,
                            r.sh_act.ptr(),
                            r.sh_gsc.ptr(),
                            sh.inter_local as i32,
                            hidden as i32,
                            b as i32,
                        );
                    }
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
                        let max_g = n_pairs.min(moe.n_local_experts as i32 + (n_pairs / 16));
                        if !merged_route {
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
                        }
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

                    if let Some(sh) = &moe.shared {
                        let sh_local = sh.inter_local as i32;
                        let push_tp = if push_bf16 {
                            self.ranks.len() as i32
                        } else {
                            1
                        };
                        hip::fk_shared_down_add_plain8(
                            r.s,
                            sh.down_u8.ptr(),
                            sh.down_srow.ptr(),
                            r.sh_act.ptr(),
                            r.sh_gsc.ptr(),
                            r.own_out.ptr(),
                            hidden as i32,
                            sh_local,
                            b as i32,
                            i32::from(sh.down_rot_in_128),
                            push_tp,
                            rank_idx as i32,
                            r.p2p.bf16_push_seq.ptr(),
                            r.p2p.bf16_arrival.ptr(),
                            r.p2p.bf16_row_hash.ptr(),
                            r.p2p.peer_bf16_scratch[0],
                            r.p2p.peer_bf16_flags[0],
                            r.p2p.peer_bf16_scratch[1],
                            r.p2p.peer_bf16_flags[1],
                        );
                    } else if push_bf16 {
                        self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
                    }
                }
            }
            FfnWeights::DenseSwiGlu(dense) => {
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
                if let Some(out_signs) = Self::run_out_proj_maybe_defer_had(
                    r,
                    &dense.down,
                    r.dense_act.ptr(),
                    r.own_out.ptr(),
                    b,
                    push_bf16,
                ) {
                    self.push_residual_bf16_rank(rank_idx, b, out_signs, true);
                } else if push_bf16 {
                    self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
                }
            }
        }
    }

    fn launch_rank_head(
        &self,
        rank_idx: usize,
        head_b: usize,
        row_off: usize,
        sample_k: SampleTopK,
    ) {
        let r = &self.ranks[rank_idx];
        let hidden = self.geom.hidden;
        let hc_dim = self.geom.hc_dim();
        let hc_rank = self.geom.hc_rank();
        let eps = self.geom.rms_norm_eps;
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
        // SAFETY: `r.logits` holds `head_b * vocab_n` floats, `r.sample_part_*` hold
        // `SAMPLE_ROWS_MAX * 64 * SAMPLE_K_MAX` entries, and `r.best` holds `MAX_BATCH * 2` ints.
        unsafe {
            hip::fk_argmax_fast(
                r.s,
                r.logits.ptr(),
                r.w.vocab_n as i64,
                r.w.vocab_n as i64,
                head_b as i32,
                r.sample_part_v.ptr(),
                r.sample_part_i.ptr(),
                r.best.ptr(),
            );
            let k_req = sample_k.k_req().min(SAMPLE_K_MAX);
            if k_req > 0 && head_b <= SAMPLE_ROWS_MAX {
                hip::fk_sample_topk_shard(
                    r.s,
                    r.logits.ptr(),
                    r.w.vocab_n as i32,
                    r.w.vocab0 as i32,
                    k_req.min(r.w.vocab_n) as i32,
                    r.sample_part_i.ptr(),
                    r.sample_part_v.ptr(),
                    r.sample_part_stats.ptr(),
                    r.sample_out_i.ptr(),
                    r.sample_out_v.ptr(),
                    r.sample_out_stats.ptr(),
                    head_b as i32,
                );
            }
        }
    }

    fn launch_rank_full(&self, rank_idx: usize, key: GraphKey) {
        self.launch_rank_embed(rank_idx, key.b);
        let use_bf16 = self.can_use_p2p_bf16(key.b);
        let fuse_hc = self.can_fuse_hc_recv(key.b);
        let ple_layer = self.geom.ple.map(|p| p.layer);
        let mut pending_p2p = false;
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        for l in 0..self.geom.n_layers {
            if let Some(ple_cfg) = self.geom.ple
                && ple_cfg.layer == l
            {
                if pending_p2p {
                    self.recv_residual_bf16_rank(rank_idx, key.b);
                    pending_p2p = false;
                }
                let needs_ar = self.launch_rank_ple_gather(rank_idx, l, key.b);
                if needs_ar {
                    self.allreduce_ple_inplace_rank(rank_idx, key.b);
                }
                self.launch_rank_ple_rest(rank_idx, l, key.b, key.commit);
            }
            let is_full = self.geom.is_full_attn(l);
            self.launch_rank_attn_core(
                rank_idx,
                l,
                gdn_idx,
                qsa_idx,
                key.b,
                key.commit,
                key.capture_taps,
                key.qsa_sparse,
                pending_p2p,
                use_bf16,
            );
            pending_p2p = false;
            if is_full {
                qsa_idx += 1;
            } else {
                gdn_idx += 1;
            }
            if use_bf16 {
                if fuse_hc {
                    pending_p2p = true;
                } else {
                    self.recv_residual_bf16_rank(rank_idx, key.b);
                }
            } else {
                self.exchange_residual_rank(rank_idx, key.b);
            }
            self.launch_rank_mlp_core(rank_idx, l, key.b, pending_p2p, use_bf16);
            pending_p2p = false;
            if use_bf16 {
                let next_has_ple = ple_layer == Some(l + 1);
                if fuse_hc && l + 1 < self.geom.n_layers && !next_has_ple {
                    pending_p2p = true;
                } else {
                    self.recv_residual_bf16_rank(rank_idx, key.b);
                }
            } else {
                self.exchange_residual_rank(rank_idx, key.b);
            }
        }
        if key.head_b > 0 {
            self.launch_rank_head(rank_idx, key.head_b, key.row_off, key.sample_k);
        }
    }

    /// Snapshot the bf16 P2P seq counters after a sync: one push value per rank plus the
    /// per-row recv values, so the timeout path and the `LEET_P2P_CHECK` invariant read the
    /// same state without duplicating the download loop.
    fn p2p_bf16_counters(&self) -> (Vec<u32>, Vec<Vec<u32>>) {
        let n = self.ranks.len();
        let mut pushes = vec![0u32; n];
        let mut recvs = vec![vec![0u32; VERIFY_MAX_BATCH]; n];
        for (ri, r) in self.ranks.iter().enumerate() {
            hip::set_device(r.dev);
            // SAFETY: `pushes`/`recvs` stay live and unaccessed until `hip::sync(r.s)` below;
            // the counter buffers outlive `self.ranks`.
            unsafe {
                r.p2p.bf16_push_seq.download(&mut pushes[ri..ri + 1], r.s);
                r.p2p.bf16_recv_seq.download(&mut recvs[ri], r.s);
            }
            hip::sync(r.s);
        }
        (pushes, recvs)
    }

    /// Run one chunk through every layer, plus optional final mixer and `lm_head` per `head`.
    pub(super) fn forward_inner(
        &mut self,
        tokens: &[u32],
        head: HeadMode,
        commit: bool,
        capture_taps: bool,
        mut dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        self.flush_pending_taps();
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
        let pos_i32 = [i32::try_from(pos0).expect("pos0 overflow")];
        let hidden = self.geom.hidden;
        let hc_dim = self.geom.hc_dim();
        let (head_b, row_off, want_logits, sample_k) = match head {
            HeadMode::None => (0, 0, false, SampleTopK::None),
            HeadMode::LastRow { sample_k } => (1, (b - 1) * hc_dim, false, sample_k),
            HeadMode::AllRows {
                want_logits,
                sample_k,
            } => (b, 0, want_logits, sample_k),
        };
        let qsa_sparse = match self.geom.attn {
            AttnKind::Qsa { budget, .. } => pos0 + b > budget,
            AttnKind::DenseGqa => false,
        };

        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let ple_ids = self
            .ple_hasher
            .as_mut()
            .map(|h| h.hash_tokens(tokens, commit));

        // The bf16 push counter is one per rank but the recv counter is per row: a forward
        // with fewer rows leaves the unused rows' recv counters stale, so a later wider
        // forward would wait forever on seq values the peer never writes. Rebase both
        // counters at the start of every bf16 forward so seq runs 1..N within it.
        if self.can_use_p2p_bf16(b) {
            for r in &self.ranks {
                hip::set_device(r.dev);
                r.p2p.bf16_push_seq.zero(r.s);
                r.p2p.bf16_recv_seq.zero(r.s);
            }
        }

        for r in &self.ranks {
            hip::set_device(r.dev);
            // SAFETY: `tok_i32`, `pos_i32`, and `ple_ids` remain live until `hip::sync(r.s)`
            // completes near the end of `forward_inner`.
            unsafe {
                r.tok_buf.upload(&tok_i32, r.s);
                r.pos_buf.upload(&pos_i32, r.s);
                if let Some(ids) = &ple_ids {
                    r.ple_row_ids.upload(ids, r.s);
                }
            }
        }

        let can_graph = dumps.is_none()
            && head_b > 0
            && ((!commit && b <= VERIFY_MAX_BATCH)
                || (commit && (b == 1 || (b <= 8 && head_b == b))));

        if can_graph {
            let key = GraphKey {
                b,
                head_b,
                row_off,
                sample_k,
                commit,
                capture_taps,
                qsa_sparse,
            };
            if !self.graphs.contains_key(&key) {
                self.sync_all();
                let mut per_rank = Vec::with_capacity(self.ranks.len());
                for ri in 0..self.ranks.len() {
                    let dev = self.ranks[ri].dev;
                    let s = self.ranks[ri].s;
                    hip::set_device(dev);
                    // SAFETY: `self.sync_all()` above drained `s`; all device buffers in
                    // `self.ranks` outlive `self.graphs` (cleared before `stream_destroy` in Drop).
                    let g = unsafe {
                        hip::CapturedGraph::capture(s, |_| {
                            self.launch_rank_full(ri, key);
                        })
                    };
                    per_rank.push(g);
                }
                self.graphs.insert(key, per_rank);
            }
            let per_rank = &self.graphs[&key];
            for (r, g) in self.ranks.iter().zip(per_rank.iter()) {
                hip::set_device(r.dev);
                // SAFETY: `tok_buf`/`pos_buf`/`ple_row_ids` uploads were queued earlier on `r.s`,
                // and all captured buffers remain live across the launch.
                unsafe { g.launch(r.s) };
            }
        } else {
            let n_ranks = self.ranks.len();
            for ri in 0..n_ranks {
                self.launch_rank_embed(ri, b);
            }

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
                    let mut needs_ar = false;
                    for ri in 0..n_ranks {
                        needs_ar = self.launch_rank_ple_gather(ri, l, b);
                    }
                    if needs_ar {
                        self.allreduce_ple_inplace(b);
                    }
                    for ri in 0..n_ranks {
                        self.launch_rank_ple_rest(ri, l, b, commit);
                    }
                    if let Some(d) = dumps.as_deref_mut() {
                        d.insert(
                            format!("layer_{l}_after_ple"),
                            Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim),
                        );
                    }
                }

                let is_full = self.geom.is_full_attn(l);
                let use_bf16 = self.can_use_p2p_bf16(b);
                for ri in 0..n_ranks {
                    self.launch_rank_attn_core(
                        ri,
                        l,
                        gdn_idx,
                        qsa_idx,
                        b,
                        commit,
                        capture_taps,
                        qsa_sparse,
                        false,
                        use_bf16,
                    );
                }
                if is_full {
                    qsa_idx += 1;
                } else {
                    gdn_idx += 1;
                }

                if use_bf16 {
                    for ri in 0..n_ranks {
                        self.recv_residual_bf16_rank(ri, b);
                    }
                } else {
                    self.exchange_residual(b);
                }

                if let Some(d) = dumps.as_deref_mut()
                    && (l == 0 || is_full)
                {
                    d.insert(
                        format!("layer_{l}_after_attn"),
                        Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim),
                    );
                }

                for ri in 0..n_ranks {
                    self.launch_rank_mlp_core(ri, l, b, false, use_bf16);
                }

                if use_bf16 {
                    for ri in 0..n_ranks {
                        self.recv_residual_bf16_rank(ri, b);
                    }
                } else {
                    self.exchange_residual(b);
                }

                if let Some(d) = dumps.as_deref_mut()
                    && is_parity_layer(l, self.geom.n_layers)
                {
                    d.insert(
                        format!("layer_{l}"),
                        Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim),
                    );
                }
            }

            if head_b > 0 {
                for ri in 0..n_ranks {
                    self.launch_rank_head(ri, head_b, row_off, sample_k);
                }
                if let Some(d) = dumps {
                    d.insert(
                        "final_mix".into(),
                        Self::dump_buf(&self.ranks[0], &self.ranks[0].mixed, head_b * hidden),
                    );
                }
            }
        }

        let mut best_per_rank = Vec::with_capacity(self.ranks.len());
        let mut sample_cache = Vec::with_capacity(self.ranks.len());
        let mut timed_out_dev = None;
        let k_req = sample_k.k_req().min(SAMPLE_K_MAX);
        let want_samples = k_req > 0 && head_b > 0 && head_b <= SAMPLE_ROWS_MAX;

        for r in &self.ranks {
            hip::set_device(r.dev);
            let mut host = vec![0i32; head_b * 2];
            let mut err = [0i32; 1];
            let k_shard = if want_samples {
                k_req.min(r.w.vocab_n)
            } else {
                0
            };
            let sample_rows = if want_samples { head_b } else { 0 };
            let mut ids = vec![0i32; sample_rows * k_shard];
            let mut vals = vec![0.0f32; sample_rows * k_shard];
            let mut stats = vec![0.0f32; sample_rows * 2];
            // SAFETY: `host`, `err`, `ids`, `vals`, and `stats` remain live and unaccessed
            // until `hip::sync(r.s)` below. Synchronizing `r.s` here also completes async
            // `tok_buf`/`pos_buf`/`ple_row_ids` uploads before their host buffers drop at
            // function return.
            unsafe {
                if head_b > 0 {
                    r.best.download(&mut host, r.s);
                }
                r.err.download(&mut err, r.s);
                if want_samples {
                    r.sample_out_i.download(&mut ids, r.s);
                    r.sample_out_v.download(&mut vals, r.s);
                    r.sample_out_stats.download(&mut stats, r.s);
                }
            }
            hip::sync(r.s);
            if err[0] != 0 && timed_out_dev.is_none() {
                timed_out_dev = Some(r.dev);
            }
            if head_b > 0 {
                best_per_rank.push((r.w.vocab0, host));
            }
            if want_samples {
                sample_cache.push(RankTopK {
                    ids,
                    vals,
                    stats,
                    k_shard,
                });
            }
        }

        if let Some(dev) = timed_out_dev {
            let (pushes, recvs) = self.p2p_bf16_counters();
            self.last_scored_rows = 0;
            self.reset_p2p_state();
            return Err(format!(
                "BAR1 P2P allreduce timed out on GPU {dev} (b={b} push={pushes:?} recv={recvs:?})"
            ));
        }

        if std::env::var_os("LEET_P2P_CHECK").is_some() && self.can_use_p2p_bf16(b) {
            let (pushes, recvs) = self.p2p_bf16_counters();
            for row in 0..b {
                for (ri, push) in pushes.iter().enumerate() {
                    if *push != pushes[0] || recvs[ri][row] != pushes[0] {
                        panic!(
                            "bf16 p2p counters desynced after b={b} forward: push={pushes:?} recv={recvs:?}"
                        );
                    }
                }
            }
        }

        self.sample_cache = sample_cache;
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

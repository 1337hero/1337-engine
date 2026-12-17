//! Speculative decoding: DFlash2 draft, verify block, commit and rollback.

use crate::hip;
use crate::qwen::dflash::{DF2_BLOCK, DF2_DRAFT_K};
use crate::qwen::geom::AttnKind;
use crate::qwen::weights::AttnWeights;
use crate::sched::SampleTopK;

use super::engine::{MAX_BATCH, QwenEngine, VERIFY_MAX_BATCH};
use super::forward::HeadMode;

impl QwenEngine {
    /// Does NOT advance `self.pos` or commit PLE/GDN states; call `commit_verify` afterwards.
    pub fn verify_block(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
        self.verify_block_with_sample(tokens, SampleTopK::None)
    }

    pub(super) fn verify_block_with_sample(
        &mut self,
        tokens: &[u32],
        sample_k: SampleTopK,
    ) -> Result<Vec<u32>, String> {
        if tokens.is_empty() || tokens.len() > VERIFY_MAX_BATCH {
            return Err(format!(
                "verify block len {} out of 1..={VERIFY_MAX_BATCH}",
                tokens.len()
            ));
        }
        let capture_taps = self.drafter.is_some();
        let (am, _) = self.forward_inner(
            tokens,
            HeadMode::AllRows {
                want_logits: false,
                sample_k,
            },
            false,
            capture_taps,
            None,
        )?;
        Ok(am)
    }

    /// Commit the first `n_accept` (`1..=tokens.len()`) tokens of the last `verify_block` call.
    pub fn commit_verify(&mut self, tokens: &[u32], n_accept: usize) {
        assert!((1..=tokens.len().min(VERIFY_MAX_BATCH)).contains(&n_accept));
        let pos0 = self.pos;
        if let Some(h) = &mut self.ple_hasher {
            let _ = h.hash_tokens(&tokens[..n_accept], true);
        }
        let hc_dim = self.geom.hc_dim();
        let gdn_d = self.geom.gdn_d;
        let conv_ring = (self.geom.gdn_conv_k - 1) as i32;
        let idx_tail_elems = match self.geom.attn {
            AttnKind::Qsa {
                idx_group, idx_dim, ..
            } => idx_group * idx_dim,
            AttnKind::DenseGqa => 0,
        };

        for r in &self.ranks {
            hip::set_device(r.dev);
            let gdn_dims: Vec<(usize, usize)> =
                r.w.layers
                    .iter()
                    .filter_map(|lw| match &lw.attn {
                        AttnWeights::Gdn(g) => Some((g.hk_local, g.hv_local)),
                        _ => None,
                    })
                    .collect();
            unsafe {
                if self.geom.ple.is_some() {
                    hip::fk_commit_conv_ring(
                        r.s,
                        r.ple_conv_state.ptr(),
                        r.verify_ple_gvn.ptr(),
                        hc_dim as i32,
                        hc_dim as i32,
                        9,
                        pos0 as i32,
                        n_accept as i32,
                    );
                }
                for (i, &(hk, hv)) in gdn_dims.iter().enumerate() {
                    let state_elems = hv * gdn_d * gdn_d;
                    let conv_dim = (2 * hk + hv) * gdn_d;
                    let src_stride = conv_dim + hv * gdn_d;
                    hip::fk_commit_conv_ring(
                        r.s,
                        r.gdn_conv_states[i].ptr(),
                        r.verify_gdn_qkv[i].ptr(),
                        conv_dim as i32,
                        src_stride as i32,
                        conv_ring,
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
                for i in 0..r.idx_k_tail.len() {
                    hip::copy_d2d(
                        r.idx_k_tail[i].ptr(),
                        r.verify_idx_tail_steps[i]
                            .ptr()
                            .add((n_accept - 1) * idx_tail_elems),
                        idx_tail_elems,
                        r.s,
                    );
                }
            }
        }
        if let Some(dr) = &mut self.drafter {
            dr.store_context(self.ranks[0].tap_buf.ptr(), MAX_BATCH, n_accept, pos0);
        }
        self.pos += n_accept;
    }

    pub fn draft_tokens(&mut self, anchor: u32, n: usize) -> Vec<u32> {
        if self.drafter.is_none() {
            return Vec::new();
        }
        self.flush_pending_taps();
        let n = n.min(DF2_DRAFT_K);
        if n == 0 {
            return Vec::new();
        }
        let pos0 = self.pos;
        let hidden = self.geom.hidden;
        let embed_u8 = self.ranks[0].w.embed_u8.ptr();
        let embed_scale = self.ranks[0].w.embed_scale.ptr();
        let dr = self.drafter.as_mut().expect("checked above");
        dr.draft_hidden(embed_u8, embed_scale, anchor, pos0);
        let h_draft_ptr0 = dr.h_draft.ptr();
        hip::set_device(self.ranks[0].dev);
        unsafe {
            for r in &self.ranks[1..] {
                hip::copy_peer(
                    r.mixed.ptr(),
                    r.dev,
                    h_draft_ptr0,
                    self.ranks[0].dev,
                    DF2_DRAFT_K * hidden,
                    self.ranks[0].s,
                );
            }
        }
        hip::sync(self.ranks[0].s);

        for (ri, r) in self.ranks.iter().enumerate() {
            hip::set_device(r.dev);
            let x_ptr = if ri == 0 { h_draft_ptr0 } else { r.mixed.ptr() };
            Self::run_proj(r, &r.w.lm_head, x_ptr, r.logits.ptr(), DF2_DRAFT_K, true);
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

        let mut per_rank = Vec::with_capacity(self.ranks.len());
        for r in &self.ranks {
            hip::set_device(r.dev);
            let mut c = vec![0i32; DF2_DRAFT_K * 16];
            let mut u = vec![0.0f32; DF2_DRAFT_K * 16];
            // SAFETY: c and u stay live until hip::sync(r.s) immediately below.
            unsafe {
                r.top16_cand.download(&mut c, r.s);
                r.top16_unary.download(&mut u, r.s);
            }
            hip::sync(r.s);
            per_rank.push((c, u));
        }

        let mut cand = vec![0i32; DF2_DRAFT_K * 16];
        let mut unary = vec![0.0f32; DF2_DRAFT_K * 16];
        let mut merged = Vec::with_capacity(16 * per_rank.len());
        for l in 0..DF2_DRAFT_K {
            merged.clear();
            for (c, u) in &per_rank {
                for j in 0..16 {
                    merged.push((u[l * 16 + j], c[l * 16 + j]));
                }
            }
            merged.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for j in 0..16 {
                unary[l * 16 + j] = merged[j].0;
                cand[l * 16 + j] = merged[j].1;
            }
        }

        dr.select_drafts(anchor, &cand, &unary)[..n].to_vec()
    }

    pub fn row_logits(&self, row: usize) -> Vec<f32> {
        assert!(
            row < self.last_scored_rows,
            "logit row {row} out of range (last step scored {} rows)",
            self.last_scored_rows
        );
        let mut full = vec![0.0f32; self.geom.vocab];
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
}

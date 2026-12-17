//! Speculative decoding: DFlash2 draft, verify block, commit and rollback.

use crate::hip;
use crate::qwen::dflash::{DF2_BLOCK, DF2_DRAFT_K};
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
        let has_ple = self.geom.ple.is_some();
        let hc_dim = if has_ple {
            self.geom.hc_dim() as i32
        } else {
            0
        };
        let conv_ring = (self.geom.gdn_conv_k - 1) as i32;
        let pos0_i32 = i32::try_from(pos0).expect("commit pos0 overflow");
        let n_acc_i32 = i32::try_from(n_accept).expect("commit n_accept overflow");

        if self.commit_graphs.is_empty() {
            self.sync_all();
            let mut graphs = Vec::with_capacity(self.ranks.len());
            for r in &self.ranks {
                hip::set_device(r.dev);
                let ple_ptr = if has_ple {
                    r.ple_conv_state.ptr()
                } else {
                    std::ptr::null_mut()
                };
                let verify_ple_ptr = if has_ple {
                    r.verify_ple_gvn.ptr()
                } else {
                    std::ptr::null()
                };
                let idx_ptr = if r.n_qsa_layers > 0 && r.idx_tail_elems > 0 {
                    r.idx_k_tail.ptr()
                } else {
                    std::ptr::null_mut()
                };
                let verify_idx_ptr = if r.n_qsa_layers > 0 && r.idx_tail_elems > 0 {
                    r.verify_idx_tail_steps.ptr()
                } else {
                    std::ptr::null()
                };
                // SAFETY: `self.sync_all()` above drained `r.s`; all flat rank state and verify
                // buffers outlive `self.commit_graphs` (cleared before `stream_destroy` in Drop).
                let g = unsafe {
                    hip::CapturedGraph::capture(r.s, |s| {
                        hip::fk_commit_verify(
                            s,
                            r.gdn_states.ptr(),
                            r.gdn_conv_states.ptr(),
                            r.verify_gdn_conv_in.ptr(),
                            r.verify_gdn_k.ptr(),
                            r.verify_gdn_v.ptr(),
                            r.verify_gdn_db.ptr(),
                            ple_ptr,
                            verify_ple_ptr,
                            idx_ptr,
                            verify_idx_ptr,
                            r.commit_meta_buf.ptr(),
                            r.n_gdn_layers as i32,
                            r.gdn_hk_local as i32,
                            r.gdn_hv_local as i32,
                            r.gdn_conv_dim as i32,
                            conv_ring,
                            hc_dim,
                            r.n_qsa_layers as i32,
                            r.idx_tail_elems as i32,
                            VERIFY_MAX_BATCH as i32,
                        );
                    })
                };
                graphs.push(g);
            }
            self.commit_graphs = graphs;
        }

        for (r, g) in self.ranks.iter_mut().zip(self.commit_graphs.iter()) {
            hip::set_device(r.dev);
            r.host_commit_meta[0] = pos0_i32;
            r.host_commit_meta[1] = n_acc_i32;
            // SAFETY: `r.host_commit_meta` is heap-pinned on `r`; the preceding `verify_block`
            // synchronized `r.s`, so no prior upload from `host_commit_meta` is in flight, and
            // `g` only references rank buffers that outlive `self.commit_graphs`.
            unsafe {
                r.commit_meta_buf.upload(r.host_commit_meta.as_slice(), r.s);
                g.launch(r.s);
            }
        }
        if let Some(dr) = &mut self.drafter {
            for (ri, r) in self.ranks.iter().enumerate() {
                dr.store_context_rank(ri, r.tap_buf.ptr(), MAX_BATCH, n_accept, pos0, false);
            }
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

        if self.draft_graphs.is_empty() {
            self.sync_all();
            let dr = self.drafter.as_ref().expect("checked above");
            let mut graphs = Vec::with_capacity(self.ranks.len());
            for (ri, r) in self.ranks.iter().enumerate() {
                hip::set_device(r.dev);
                // SAFETY: `self.sync_all()` above drained `r.s`; all target and drafter device
                // allocations outlive `self.draft_graphs` (cleared first in `QwenEngine::drop`).
                let g = unsafe {
                    hip::CapturedGraph::capture(r.s, |_| {
                        dr.launch_rank_hidden(
                            ri,
                            r.w.embed_u8.ptr(),
                            r.w.embed_scale.ptr(),
                            r.err.ptr(),
                        );
                        Self::run_proj(
                            r,
                            &r.w.lm_head,
                            dr.h_draft_ptr(ri),
                            r.logits.ptr(),
                            DF2_DRAFT_K,
                            true,
                        );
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
                        dr.launch_rank_top16_and_select(
                            ri,
                            r.top16_cand.ptr(),
                            r.top16_unary.ptr(),
                            r.err.ptr(),
                        );
                    })
                };
                graphs.push(g);
            }
            self.draft_graphs = graphs;
        }

        let dr = self.drafter.as_mut().expect("checked above");
        for (ri, (r, g)) in self.ranks.iter().zip(self.draft_graphs.iter()).enumerate() {
            dr.upload_draft_meta(ri, pos0, anchor);
            // SAFETY: `draft_meta_buf` upload was queued earlier on `r.s`, and all captured
            // target and drafter buffers remain live across the launch.
            unsafe { g.launch(r.s) };
        }

        let mut out_i32 = [0i32; DF2_DRAFT_K];
        hip::set_device(self.ranks[0].dev);
        // SAFETY: `out_i32` remains live and unaccessed until `hip::sync(self.ranks[0].s)` below.
        unsafe {
            dr.draft_ids_buf().download(&mut out_i32, self.ranks[0].s);
        }
        hip::sync(self.ranks[0].s);
        for r in &self.ranks[1..] {
            hip::set_device(r.dev);
            hip::sync(r.s);
        }
        out_i32[..n].iter().map(|&id| id as u32).collect()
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

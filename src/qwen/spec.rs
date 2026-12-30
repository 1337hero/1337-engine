//! Speculative decoding: DFlash2 draft, verify block, commit and rollback.

use crate::hip;
use crate::qwen::dflash::{DF2_BLOCK, DF2_DRAFT_K};
use crate::sched::SampleTopK;

use super::engine::{MAX_BATCH, MAX_VERIFY_ROWS, QwenEngine, Row, VERIFY_MAX_BATCH, VerifySlot};
use super::forward::HeadMode;

impl QwenEngine {
	/// Does NOT advance `self.pos` or commit PLE/GDN states; call `commit_verify` afterwards.
	pub fn verify_block(&mut self, tokens: &[u32]) -> Result<Vec<u32>, String> {
		self.verify_block_with_sample(tokens, SampleTopK::None)
	}

	pub(super) fn verify_block_with_sample(
		&mut self, tokens: &[u32], sample_k: SampleTopK,
	) -> Result<Vec<u32>, String> {
		if tokens.is_empty() || tokens.len() > VERIFY_MAX_BATCH {
			return Err(format!("verify block len {} out of 1..={VERIFY_MAX_BATCH}", tokens.len()));
		}
		self.run_verify(&[(0, tokens)], sample_k)
	}

	/// Run one verify forward over per-slot row runs. Each slot's rows must be its consecutive
	/// tokens; the returned argmax rows follow the concatenated group order. No position advances
	/// or state commits here: `accept_verify` / `commit_verify` does that per slot.
	pub(super) fn run_verify(
		&mut self, groups: &[(usize, &[u32])], sample_k: SampleTopK,
	) -> Result<Vec<u32>, String> {
		let mut rows: Vec<Row> = Vec::new();
		let mut metas: Vec<VerifySlot> = Vec::with_capacity(groups.len());
		for &(slot, tokens) in groups {
			if slot >= self.n_slots {
				return Err(format!("verify slot {slot} out of range ({} slots)", self.n_slots));
			}
			if tokens.is_empty() || tokens.len() > VERIFY_MAX_BATCH {
				return Err(format!("verify block len {} out of 1..={VERIFY_MAX_BATCH}", tokens.len()));
			}
			if metas.iter().any(|m| m.slot == slot) {
				return Err(format!("verify groups repeat slot {slot}"));
			}
			let pos0 = self.slot_pos[slot];
			metas.push(VerifySlot { slot, pos0, row_base: rows.len(), tokens: tokens.to_vec() });
			rows.extend(tokens.iter().enumerate().map(|(i, &token)| Row { token, slot, pos: pos0 + i }));
		}
		if rows.len() > MAX_VERIFY_ROWS {
			return Err(format!("verify forward rows {} exceed {MAX_VERIFY_ROWS}", rows.len()));
		}
		self.last_verify = metas;
		let capture_taps = self.drafter.is_some();
		let (am, _) = self.forward_rows(
			&rows,
			HeadMode::AllRows { want_logits: false, sample_k },
			false,
			capture_taps,
			None,
		)?;
		Ok(am)
	}

	/// Commit the first `n_accept` tokens of `slot`'s rows from the last verify forward.
	pub(super) fn accept_verify(&mut self, slot: usize, n_accept: usize) {
		let meta = self
			.last_verify
			.iter()
			.find(|m| m.slot == slot)
			.unwrap_or_else(|| panic!("no verify rows for slot {slot}"));
		let (pos0, row_base, tokens) = (meta.pos0, meta.row_base, meta.tokens.clone());
		self.commit_slot(slot, n_accept, &tokens, pos0, row_base);
	}

	/// Commit the first `n_accept` (`1..=tokens.len()`) tokens of the last `verify_block` call.
	pub fn commit_verify(&mut self, tokens: &[u32], n_accept: usize) {
		assert!((1..=tokens.len().min(VERIFY_MAX_BATCH)).contains(&n_accept));
		let meta = self.last_verify.iter().find(|m| m.slot == 0 && m.tokens.len() >= n_accept);
		let pos0 = meta.map_or(self.slot_pos[0], |m| m.pos0);
		let row_base = meta.map_or(0, |m| m.row_base);
		self.commit_slot(0, n_accept, tokens, pos0, row_base);
	}

	fn commit_slot(
		&mut self, slot: usize, n_accept: usize, tokens: &[u32], pos0: usize, row_base: usize,
	) {
		assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
		assert!((1..=tokens.len()).contains(&n_accept));
		if let Some(hashers) = &mut self.ple_hasher {
			let _ = hashers[slot].hash_tokens(&tokens[..n_accept], true);
		}
		let has_ple = self.geom.ple.is_some();
		let hc_dim = if has_ple { self.geom.hc_dim() as i32 } else { 0 };
		let conv_ring = (self.geom.gdn_conv_k - 1) as i32;
		let pos0_i32 = i32::try_from(pos0).expect("commit pos0 overflow");
		let n_acc_i32 = i32::try_from(n_accept).expect("commit n_accept overflow");
		let row_base_i32 = i32::try_from(row_base).expect("commit row_base overflow");
		let slot_i32 = i32::try_from(slot).expect("commit slot overflow");

		if self.commit_graphs.is_empty() {
			self.commit_graphs = (0..self.n_slots).map(|_| Vec::new()).collect();
		}
		if self.commit_graphs[slot].is_empty() {
			self.sync_all();
			let mut graphs = Vec::with_capacity(self.ranks.len());
			for r in &self.ranks {
				hip::set_device(r.dev);
				let ple_ptr = if has_ple { r.ple_conv_state.ptr() } else { std::ptr::null_mut() };
				let verify_ple_ptr = if has_ple { r.verify_ple_gvn.ptr() } else { std::ptr::null() };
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
				// SAFETY: `commit_meta_buf` holds `4 * n_slots` ints and `slot < n_slots`.
				let meta_ptr = unsafe { r.commit_meta_buf.ptr().add(slot * 4) };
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
							meta_ptr,
							r.n_gdn_layers as i32,
							r.gdn_hk_local as i32,
							r.gdn_hv_local as i32,
							r.gdn_conv_dim as i32,
							conv_ring,
							hc_dim,
							r.n_qsa_layers as i32,
							r.idx_tail_elems as i32,
							MAX_VERIFY_ROWS as i32,
							self.n_slots as i32,
						);
					})
				};
				graphs.push(g);
			}
			self.commit_graphs[slot] = graphs;
		}

		for (ri, r) in self.ranks.iter_mut().enumerate() {
			hip::set_device(r.dev);
			let base = slot * 4;
			r.host_commit_meta[base] = pos0_i32;
			r.host_commit_meta[base + 1] = n_acc_i32;
			r.host_commit_meta[base + 2] = row_base_i32;
			r.host_commit_meta[base + 3] = slot_i32;
			// SAFETY: each slot owns its own 4-int host and device meta region, so back-to-back
			// accepts for different slots never overwrite an in-flight copy; the same slot's next
			// upload happens after the next forward synchronizes `r.s`.
			unsafe {
				r.commit_meta_buf.upload_at(base, &r.host_commit_meta[base..base + 4], r.s);
				self.commit_graphs[slot][ri].launch(r.s);
			}
		}
		if let Some(dr) = &mut self.drafter {
			let hidden = self.geom.hidden;
			for (ri, r) in self.ranks.iter().enumerate() {
				// The slot's accepted rows start at `row_base` in the verify tap planes; the tap
				// stride stays MAX_BATCH, so offsetting the base by row_base selects those rows.
				// SAFETY: row_base + n_accept <= MAX_VERIFY_ROWS <= MAX_BATCH.
				let taps = unsafe { r.tap_buf.ptr().add(row_base * hidden) };
				dr.store_context_rank(ri, taps, MAX_BATCH, n_accept, pos0, slot, false);
			}
		}
		self.slot_pos[slot] += n_accept;
	}

	pub fn draft_tokens(&mut self, anchor: u32, n: usize) -> Vec<u32> {
		self.draft_tokens_slots(&[(0, anchor)], n).into_iter().next().unwrap_or_default()
	}

	/// Draft `n` tokens for each `(slot, anchor)` entry, aligned with the input order. One
	/// captured graph pass covers every slot (`n_slots` draft blocks in one launch per rank),
	/// with the target's sharded `lm_head`, top-16 seam and selector on the engine's buffers.
	pub fn draft_tokens_slots(&mut self, pos: &[(usize, u32)], n: usize) -> Vec<Vec<u32>> {
		if self.drafter.is_none() {
			return vec![Vec::new(); pos.len()];
		}
		self.flush_pending_taps();
		let n = n.min(DF2_DRAFT_K);
		if n == 0 {
			return vec![Vec::new(); pos.len()];
		}
		let n_slots = self.n_slots;
		let n_drafts = n_slots * DF2_DRAFT_K;
		let pos_rows: Vec<(usize, (usize, u32))> =
			pos.iter().map(|&(s, a)| (s, (self.slot_pos[s], a))).collect();
		{
			let dr = self.drafter.as_mut().expect("checked above");
			dr.upload_draft_inputs(&pos_rows);
		}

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
						dr.launch_rank_hidden(ri, r.w.embed_u8.ptr(), r.w.embed_scale.ptr(), r.err.ptr(), n_slots);
						if let Some((hot_head, hot_ids, hot_n)) = dr.hot_head(ri) {
							debug_assert!(hot_n <= r.w.vocab_n);
							QwenEngine::run_proj(r, hot_head, dr.h_draft_ptr(ri), r.logits.ptr(), n_drafts, true);
							hip::fk_df2_top16_indexed(
								r.s,
								r.logits.ptr(),
								n_drafts as i32,
								hot_n as i32,
								hot_ids,
								r.top16_part_i.ptr(),
								r.top16_part_v.ptr(),
								r.top16_cand.ptr(),
								r.top16_unary.ptr(),
							);
						} else {
							QwenEngine::run_proj(r, &r.w.lm_head, dr.h_draft_ptr(ri), r.logits.ptr(), n_drafts, true);
							hip::fk_df2_top16(
								r.s,
								r.logits.ptr(),
								n_drafts as i32,
								r.w.vocab_n as i32,
								r.w.vocab0 as i32,
								r.top16_part_i.ptr(),
								r.top16_part_v.ptr(),
								r.top16_cand.ptr(),
								r.top16_unary.ptr(),
							);
						}
						dr.launch_rank_top16_and_select(
							ri,
							r.top16_cand.ptr(),
							r.top16_unary.ptr(),
							r.err.ptr(),
							n_slots,
						);
					})
				};
				graphs.push(g);
			}
			self.draft_graphs = graphs;
		}
		for (r, g) in self.ranks.iter().zip(self.draft_graphs.iter()) {
			hip::set_device(r.dev);
			// SAFETY: the draft meta/pos uploads were queued earlier on `r.s`, and all captured
			// buffers remain live across the launch.
			unsafe { g.launch(r.s) };
		}

		let n_slots_out = self.drafter.as_ref().expect("checked above").n_slots;
		let mut out_i32 = vec![0i32; n_slots_out * DF2_DRAFT_K];
		hip::set_device(self.ranks[0].dev);
		// SAFETY: `out_i32` stays live until `hip::sync(self.ranks[0].s)` below.
		unsafe {
			self
				.drafter
				.as_ref()
				.expect("checked above")
				.draft_ids_buf()
				.download(&mut out_i32, self.ranks[0].s);
		}
		hip::sync(self.ranks[0].s);
		for r in &self.ranks[1..] {
			hip::set_device(r.dev);
			hip::sync(r.s);
		}
		pos
			.iter()
			.map(|&(slot, _)| {
				let base = slot * DF2_DRAFT_K;
				out_i32[base..base + n].iter().map(|&id| id as u32).collect()
			})
			.collect()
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

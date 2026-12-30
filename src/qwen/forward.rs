//! Qwen per-chunk forward pass: embedding, layers, final mixer and logits.

use std::collections::BTreeMap;

use crate::hip;
use crate::qwen::dflash::DF2_TAP_LAYERS;
use crate::qwen::geom::{AttnKind, FfnKind, GdnGateAct};
use crate::qwen::is_parity_layer;
use crate::qwen::weights::{
	AttnWeights, FfnWeights, FinalNormWeights, PleTableKind, ResidualWeights,
};
use crate::sched::SampleTopK;

use super::engine::{
	MAX_BATCH, MAX_SLOTS, MAX_VERIFY_ROWS, QwenEngine, RankTopK, Row, SAMPLE_K_MAX, SAMPLE_ROWS_MAX,
};

/// Controls which rows run through final norm, `lm_head`, and `fk_argmax`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HeadMode {
	/// Skip final norm, `lm_head`, and argmax (intermediate prefill chunks).
	None,
	/// Score only row `b - 1`, writing it into row 0 of `r.mixed`, `r.logits`, and `r.best`.
	LastRow { sample_k: SampleTopK },
	/// Score all `b` rows into rows `0..b` of `r.mixed`, `r.logits`, and `r.best`.
	AllRows { want_logits: bool, sample_k: SampleTopK },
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
	/// Rows are consecutive tokens of one slot (taps chain through the batch) rather than
	/// independent slots.
	contiguous: bool,
}

impl QwenEngine {
	/// Run one chunk (`1 <= tokens.len() <= MAX_BATCH`) through all layers + final mixer +
	/// lm_head. Returns full `[B, VOCAB]` logits when `want_logits` is true.
	pub fn forward_chunk(
		&mut self, tokens: &[u32], want_logits: bool, dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
	) -> Result<(Vec<u32>, Vec<f32>), String> {
		self.forward_chunk_with_head(
			tokens,
			HeadMode::AllRows { want_logits, sample_k: SampleTopK::None },
			dumps,
		)
	}

	pub(super) fn forward_chunk_with_head(
		&mut self, tokens: &[u32], head: HeadMode, dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
	) -> Result<(Vec<u32>, Vec<f32>), String> {
		self.forward_chunk_slot(0, tokens, head, dumps)
	}

	/// Run one contiguous chunk of `tokens` for `slot`, committing its state, and advance the
	/// slot's position.
	pub(super) fn forward_chunk_slot(
		&mut self, slot: usize, tokens: &[u32], head: HeadMode,
		dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
	) -> Result<(Vec<u32>, Vec<f32>), String> {
		assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
		let window = if self.drafter.is_some() { self.tap_window(slot, tokens.len()) } else { None };
		let capture_taps = window.is_some();
		let pos0 = self.slot_pos[slot];
		let rows: Vec<Row> =
			tokens.iter().enumerate().map(|(i, &token)| Row { token, slot, pos: pos0 + i }).collect();
		let res = self.forward_rows(&rows, head, true, capture_taps, dumps)?;
		if let (true, Some((row_off, rows))) = (capture_taps, window) {
			self.pending_taps = Some((slot, row_off, rows, pos0 + row_off));
		}
		self.slot_pos[slot] += tokens.len();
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
		let ple = r.w.layers[l].ple.as_ref().expect("PLE weights at ple_layer");
		// SAFETY: `ple_row_ids` holds `b * ple_cfg.n_heads` row IDs uploaded on `r.s`; the shard
		// pointer tables hold the same storage the matching gather kernel reads.
		unsafe {
			let rows = ple.shard_rows_ptrs.ptr();
			let scales = ple.shard_scales_ptrs.ptr() as *const *const u16;
			match ple.kind {
				PleTableKind::PackedT4 => hip::fk_ple_gather_t4(
					r.s,
					rows as *const *const u32,
					scales,
					r.ple_row_ids.ptr(),
					r.ple_emb.ptr(),
					ple.shard_base as i32,
					ple.n_local_shards as i32,
					ple_cfg.shard_rows as i32,
					ple_cfg.n_heads as i32,
					ple.unit,
					b as i32,
				),
				PleTableKind::Int8Row => hip::fk_ple_gather_int8row(
					r.s,
					rows as *const *const u8,
					scales,
					r.ple_row_ids.ptr(),
					r.ple_emb.ptr(),
					ple.shard_base as i32,
					ple.n_local_shards as i32,
					ple_cfg.shard_rows as i32,
					ple_cfg.n_heads as i32,
					b as i32,
				),
			}
		}
		ple.needs_allreduce
	}

	fn launch_rank_ple_rest(&self, rank_idx: usize, l: usize, b: usize, commit: bool) {
		let r = &self.ranks[rank_idx];
		let hidden = self.geom.hidden;
		let hc_dim = self.geom.hc_dim();
		let eps = self.geom.rms_norm_eps;
		hip::set_device(r.dev);
		let ple = r.w.layers[l].ple.as_ref().expect("PLE weights at ple_layer");
		Self::run_plain8(r, &ple.key_proj, r.ple_emb.ptr(), r.ple_key.ptr(), b, true);
		Self::run_plain8(r, &ple.value_proj, r.ple_emb.ptr(), r.ple_val.ptr(), b, false);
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
			let verify_ple = if commit { std::ptr::null_mut() } else { r.verify_ple_gvn.ptr() };
			let ple_ring = 9 * hc_dim;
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
				r.slot_buf.ptr(),
				i32::try_from(ple_ring).expect("PLE conv state stride overflow"),
				i32::from(commit),
			);
		}
	}

	#[allow(clippy::too_many_arguments)]
	fn launch_rank_attn_core(
		&self, rank_idx: usize, l: usize, gdn_idx: usize, qsa_idx: usize, b: usize, commit: bool,
		capture_taps: bool, qsa_sparse: bool, pending_p2p_bf16: bool, push_bf16: bool, defer_push: bool,
		contiguous: bool, first_slot: usize,
	) -> Option<super::engine::PushSide> {
		let r = &self.ranks[rank_idx];
		let hidden = self.geom.hidden;
		let eps = self.geom.rms_norm_eps;
		let gate_is_silu = i32::from(self.geom.gdn_gate_act == GdnGateAct::Silu);
		let gdn_d = self.geom.gdn_d;
		let head_dim = self.geom.head_dim;
		let tap_plane = if capture_taps { DF2_TAP_LAYERS.iter().position(|&tl| tl == l) } else { None };

		hip::set_device(r.dev);
		let lw = &r.w.layers[l];

		let p2p_recv = if pending_p2p_bf16 { Some((rank_idx, self.ranks.len())) } else { None };
		let q_next = match &lw.attn {
			AttnWeights::Gdn(gdn) => Self::next_quant_for(&gdn.in_proj_qkvz, b),
			AttnWeights::Full(attn) => Self::next_quant_for(&attn.q_proj, b),
		};
		let q_done = Self::run_residual_norm(r, &lw.attn_res, b, &self.geom, p2p_recv, q_next, None);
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

		let mut out_quant_done = false;
		match &lw.attn {
			AttnWeights::Gdn(gdn) => {
				let conv_dim = (2 * gdn.hk_local + gdn.hv_local) * gdn_d;
				let qkvz_stride = gdn.in_proj_qkvz.rows();
				let ab_stride = 2 * gdn.hv_local;

				Self::run_proj(r, &gdn.in_proj_qkvz, r.mixed.ptr(), r.qkv_in.ptr(), b, !q_done);

				// SAFETY: all GDN weight, state, and scratch buffers live on `r.dev`.
				unsafe {
					let gdn_conv_ring = self.geom.gdn_conv_k - 1;
					let gdn_conv_slot = gdn_conv_ring * conv_dim;
					let gdn_conv_state = r.gdn_conv_states.ptr().add(gdn_idx * self.n_slots * gdn_conv_slot);
					let gdn_state = r.gdn_states.ptr().add(gdn_idx * self.n_slots * r.gdn_state_elems);
					let verify_conv_dst = if commit {
						std::ptr::null_mut()
					} else {
						r.verify_gdn_conv_in.ptr().add(gdn_idx * MAX_VERIFY_ROWS * conv_dim)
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
						r.slot_buf.ptr(),
						i32::try_from(gdn_conv_slot).expect("conv state stride overflow"),
						i32::from(commit),
					);
					if b >= 64 && commit {
						assert!(contiguous, "prefill chunks run one slot");
						hip::fk_gdn_wy_prefill(
							r.s,
							gdn_state.add(first_slot * r.gdn_state_elems),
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
							(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
						} else {
							(
								r.verify_gdn_k.ptr().add(gdn_idx * MAX_VERIFY_ROWS * gdn.hk_local * gdn_d),
								r.verify_gdn_v.ptr().add(gdn_idx * MAX_VERIFY_ROWS * gdn.hv_local * gdn_d),
								r.verify_gdn_db.ptr().add(gdn_idx * MAX_VERIFY_ROWS * 2 * gdn.hv_local),
							)
						};
						let qx = Self::next_quant_for(&gdn.out_proj, b);
						let (q_sign, q_xq, q_xd, q_xs) = match &qx {
							Some(nq) => (nq.sign_in, r.xq.ptr(), r.xd.ptr(), nq.xs),
							None => (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), 0),
						};
						out_quant_done = hip::fk_gdn_step(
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
							q_sign,
							q_xq,
							q_xd,
							std::ptr::null_mut(),
							q_xs,
							r.quant_done.ptr(),
							hip::P2P_DEFAULT_SPIN,
							r.err.ptr(),
							r.slot_buf.ptr(),
							i32::try_from(r.gdn_state_elems).expect("gdn state stride overflow"),
						) != 0;
					}
				}

				if let Some(out_signs) = Self::run_out_proj_maybe_defer_had(
					r,
					&gdn.out_proj,
					r.attn_core.ptr(),
					r.own_out.ptr(),
					b,
					push_bf16,
					!out_quant_done,
				) {
					if defer_push {
						return Some(super::engine::PushSide { out_signs, do_had_out128: true });
					}
					self.push_residual_bf16_rank(rank_idx, b, out_signs, true);
				} else if push_bf16 {
					if defer_push {
						return Some(super::engine::PushSide { out_signs: std::ptr::null(), do_had_out128: false });
					}
					self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
				}
				None
			}
			AttnWeights::Full(attn) => {
				let kv_half = attn.hkv_local * head_dim;
				let kv_stride = 2 * kv_half;

				Self::run_proj(r, &attn.q_proj, r.mixed.ptr(), r.qkv_in.ptr(), b, !q_done);
				Self::run_paired_proj(r, &attn.kv_proj, r.mixed.ptr(), r.kv_buf.ptr(), kv_half, b);

				let pages_per_slot =
					i32::try_from(self.kv.pages_per_slot).expect("KV page table stride overflow");

				// SAFETY: all KV cache, QSA indexer, and scratch buffers live on `r.dev`,
				// and every row's position was validated against `self.max_ctx` at entry.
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
						r.slot_buf.ptr(),
						r.kv_page_table.ptr(),
						pages_per_slot,
						self.geom.rotary_dim as i32,
						self.geom.rope_theta,
						b as i32,
						eps,
						1,
					);

					let mut ran_sparse = false;
					if let (Some(idx), AttnKind::Qsa { .. }) = (&attn.indexer, self.geom.attn) {
						Self::run_proj(r, &idx.qk_proj, r.mixed.ptr(), r.idx_qk.ptr(), b, true);
						hip::fk_qsa_idx_qk(
							r.s,
							r.idx_qk.ptr(),
							idx.q_norm.ptr(),
							r.idx_q.ptr(),
							r.idx_k_raw.ptr(),
							r.pos_buf.ptr(),
							b as i32,
						);
						let idx_groups = i32::try_from(r.idx_groups).expect("indexer group count overflow");
						let idx_tail_stride = i32::try_from(r.idx_tail_elems).expect("indexer tail stride overflow");
						hip::fk_qsa_idx_finalize(
							r.s,
							r.idx_k_raw.ptr(),
							idx.k_norm.ptr(),
							r.idx_k_tail.ptr().add(qsa_idx * self.n_slots * r.idx_tail_elems),
							if commit {
								std::ptr::null_mut()
							} else {
								r.verify_idx_tail_steps.ptr().add(qsa_idx * MAX_VERIFY_ROWS * r.idx_tail_elems)
							},
							r.idx_kc[qsa_idx].ptr(),
							r.pos_buf.ptr(),
							r.slot_buf.ptr(),
							idx_groups,
							idx_tail_stride,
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
								r.slot_buf.ptr(),
								idx_groups,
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
								r.slot_buf.ptr(),
								r.kv_page_table.ptr(),
								pages_per_slot,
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
						// Below 64 rows is the decode path: four warps a kernel split the KV loop.
						// `fk_qsa_attn` keeps the serial kernel and flips to flash at 64 and up, which
						// covers one contiguous slot's rows only.
						let launch = if b < 64 || !contiguous { hip::fk_qsa_attn_split4 } else { hip::fk_qsa_attn };
						launch(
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
							r.slot_buf.ptr(),
							r.kv_page_table.ptr(),
							pages_per_slot,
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
					true,
				) {
					if defer_push {
						return Some(super::engine::PushSide { out_signs, do_had_out128: true });
					}
					self.push_residual_bf16_rank(rank_idx, b, out_signs, true);
				} else if push_bf16 {
					if defer_push {
						return Some(super::engine::PushSide { out_signs: std::ptr::null(), do_had_out128: false });
					}
					self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
				}
				None
			}
		}
	}

	fn launch_rank_moe_v2(&self, rank_idx: usize, l: usize, b: usize, push_bf16: bool) {
		let r = &self.ranks[rank_idx];
		let hidden = self.geom.hidden;
		let FfnKind::Moe { n_experts, top_k, .. } = self.geom.ffn else { unreachable!() };
		let FfnWeights::Moe(moe) = &r.w.layers[l].ffn else { unreachable!() };
		let v2 = moe.v2.as_ref().expect("v2 MoE weights missing");
		let n_pairs = (b * top_k) as i32;
		let gu_rows = (2 * moe.inter_local) as i32;
		let xs = i32::try_from((b * top_k).max(b)).expect("MoE xs overflow");
		let shared_v2 = moe.shared.as_ref().and_then(|sh| sh.v2.as_ref().map(|packed| (sh, packed)));
		hip::set_device(r.dev);
		// SAFETY: all weight, routing, and scratch buffers are device allocations on `r.dev`.
		unsafe {
			if let Some((shared, packed)) = shared_v2 {
				Self::run_paired_proj(
					r,
					&packed.gate_up,
					r.mixed.ptr(),
					r.moe_gu_y.ptr(),
					shared.inter_local,
					b,
				);
				hip::fk_swiglu_split(
					r.s,
					r.moe_gu_y.ptr(),
					r.sh_act.ptr(),
					shared.inter_local as i32,
					b as i32,
				);
				hip::fk_shared_gsc_vec(
					r.s,
					shared.gate_proj.ptr(),
					r.mixed.ptr(),
					r.sh_gsc.ptr(),
					hidden as i32,
					b as i32,
				);
			}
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
			hip::fk_moe_pairs_v2(
				r.s,
				moe.gu_streams.ptr(),
				moe.gu_word_off.ptr(),
				v2.gu_fq_id.ptr(),
				v2.gu_srow.ptr(),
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
			hip::fk_moe_swiglu_had_quant_v2(
				r.s,
				r.moe_gu_y.ptr(),
				moe.gu_out_signs.ptr(),
				moe.down_in_signs.ptr(),
				r.moe_exp_ids.ptr(),
				r.moe_sw_xq.ptr(),
				r.moe_sw_xd.ptr(),
				r.moe_sw_xtot.ptr(),
				xs,
				n_pairs,
				moe.inter_local as i32,
				moe.down_rot_in as i32,
				v2.gu_rot_out as i32,
			);
			hip::fk_moe_pairs_v2(
				r.s,
				moe.down_streams.ptr(),
				moe.down_word_off.ptr(),
				v2.down_fq_id.ptr(),
				v2.down_srow.ptr(),
				moe.down_units.ptr(),
				hidden as i32,
				moe.inter_local as i32,
				n_pairs,
				r.moe_pair_idx.ptr(),
				r.moe_exp_ids.ptr(),
				r.moe_sw_xq.ptr(),
				r.moe_sw_xd.ptr(),
				r.moe_sw_xtot.ptr(),
				xs,
				r.moe_dn_y.ptr(),
			);
			hip::fk_moe_down_unrot_reduce_v2(
				r.s,
				r.moe_dn_y.ptr(),
				moe.down_out_signs.ptr(),
				r.moe_exp_ids.ptr(),
				r.moe_weights.ptr(),
				r.own_out.ptr(),
				hidden as i32,
				top_k as i32,
				b as i32,
				v2.down_rot_out as i32,
			);
			if let Some((_, packed)) = shared_v2 {
				Self::run_proj(r, &packed.down, r.sh_act.ptr(), r.moe_dn_y.ptr(), b, true);
				hip::fk_shared_gate_add_gated(
					r.s,
					r.own_out.ptr(),
					r.moe_dn_y.ptr(),
					r.sh_gsc.ptr(),
					hidden as i32,
					b as i32,
				);
			}
		}
		if push_bf16 {
			self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
		}
	}

	fn launch_rank_mlp_core(
		&self, rank_idx: usize, l: usize, b: usize, pending_p2p_bf16: bool, push_bf16: bool,
		deferred_push: Option<super::engine::PushSide>,
	) {
		let r = &self.ranks[rank_idx];
		let hidden = self.geom.hidden;
		hip::set_device(r.dev);
		let lw = &r.w.layers[l];

		let p2p_recv = if pending_p2p_bf16 { Some((rank_idx, self.ranks.len())) } else { None };
		let q_next = if let FfnWeights::Moe(moe) = &lw.ffn
			&& moe.v2.is_none()
			&& moe.gu_rot_in == 2048
			&& let FfnKind::Moe { top_k, .. } = self.geom.ffn
		{
			i32::try_from((b * top_k).max(b)).ok().map(|xs| super::engine::NextQuant {
				sign_in: moe.gu_sign_in.ptr(),
				with_xtot: true,
				xs,
			})
		} else {
			None
		};
		let q_done =
			Self::run_residual_norm(r, &lw.mlp_res, b, &self.geom, p2p_recv, q_next, deferred_push);

		if matches!(&lw.ffn, FfnWeights::Moe(moe) if moe.v2.is_some()) {
			self.launch_rank_moe_v2(rank_idx, l, b, push_bf16);
			return;
		}

		match &lw.ffn {
			FfnWeights::Moe(moe) => {
				let FfnKind::Moe { n_experts, top_k, .. } = self.geom.ffn else { unreachable!() };
				let n_pairs = (b * top_k) as i32;
				let gu_rows = (2 * moe.inter_local) as i32;
				let xs = i32::try_from((b * top_k).max(b)).expect("MoE xs overflow");
				let merged_route =
					n_experts == 256 && top_k <= 16 && b > 1 && n_pairs as usize <= r.moe_pair_grp.len();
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
							r.moe_pair_grp.ptr(),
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
					if !q_done {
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
					}
					if b == 1 {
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
								r.moe_pair_grp.ptr(),
							);
						}
						hip::fk_moe_back_half(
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
							moe.gu_out_signs.ptr(),
							moe.down_in_signs.ptr(),
							r.moe_exp_ids.ptr(),
							n_pairs,
							r.moe_sw_xq.ptr(),
							r.moe_sw_xd.ptr(),
							r.moe_sw_xtot.ptr(),
							moe.inter_local as i32,
							moe.down_rot_in as i32,
							moe.down_streams.ptr(),
							moe.down_word_off.ptr(),
							moe.down_is_t6.ptr(),
							moe.down_srow.ptr(),
							moe.down_units.ptr(),
							r.moe_dn_y.ptr(),
							moe.down_out_signs.ptr(),
							r.moe_weights.ptr(),
							r.own_out.ptr(),
							hidden as i32,
							b as i32,
							top_k as i32,
							r.moe_pair_gu_done.ptr(),
							r.moe_pair_grp.ptr(),
							r.moe_grp_sw_done.ptr(),
							r.moe_grp_sw_ack.ptr(),
							r.moe_pair_dn_done.ptr(),
							r.moe_tok_dn_ack.ptr(),
							moe.shared.as_ref().map_or(std::ptr::null(), |sh| sh.gate_u8.ptr() as *const u8),
							moe.shared.as_ref().map_or(std::ptr::null(), |sh| sh.gate_srow.ptr() as *const u16),
							moe.shared.as_ref().map_or(std::ptr::null(), |sh| sh.up_u8.ptr() as *const u8),
							moe.shared.as_ref().map_or(std::ptr::null(), |sh| sh.up_srow.ptr() as *const u16),
							moe.shared.as_ref().map_or(std::ptr::null(), |sh| sh.gate_proj.ptr() as *const u16),
							r.mixed.ptr(),
							r.sh_act.ptr(),
							r.sh_gsc.ptr(),
							moe.shared.as_ref().map_or(0, |sh| sh.inter_local as i32),
							hip::P2P_DEFAULT_SPIN,
							r.err.ptr(),
						);
					}

					if let Some(sh) = &moe.shared {
						let sh_local = sh.inter_local as i32;
						let push_tp = if push_bf16 { self.ranks.len() as i32 } else { 1 };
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
				Self::run_paired_proj(r, &dense.gate_up, r.mixed.ptr(), r.dense_gu.ptr(), dense.inter_local, b);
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
					true,
				) {
					self.push_residual_bf16_rank(rank_idx, b, out_signs, true);
				} else if push_bf16 {
					self.push_residual_bf16_rank(rank_idx, b, std::ptr::null(), false);
				}
			}
		}
	}

	fn launch_rank_head(&self, rank_idx: usize, head_b: usize, row_off: usize, sample_k: SampleTopK) {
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
				hip::fk_rmsnorm(r.s, h4_src, nw.ptr(), r.mixed.ptr(), hidden as i32, head_b as i32, eps, 1);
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

	fn launch_rank_full(&self, rank_idx: usize, key: GraphKey, first_slot: usize) {
		self.launch_rank_embed(rank_idx, key.b);
		let use_bf16 = self.can_use_p2p_bf16(key.b, key.commit);
		let fuse_hc = self.can_fuse_hc_recv(key.b, key.commit);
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
			let defer_push = use_bf16
				&& fuse_hc
				&& key.b < 64
				&& matches!(&self.ranks[rank_idx].w.layers[l].mlp_res,
					ResidualWeights::HyperConn(hc) if hc.w_down.rot_in == 8192);
			let deferred_push = self.launch_rank_attn_core(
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
				defer_push,
				key.contiguous,
				first_slot,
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
			self.launch_rank_mlp_core(rank_idx, l, key.b, pending_p2p, use_bf16, deferred_push);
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
		let mut recvs = vec![vec![0u32; MAX_VERIFY_ROWS]; n];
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

	/// Run one batch of rows through every layer, plus optional final mixer and `lm_head` per
	/// `head`. Rows carry their own slot and position; consecutive rows of one slot chain their
	/// taps and share the page table walk, independent rows of a batched decode do not.
	pub(super) fn forward_rows(
		&mut self, rows: &[Row], head: HeadMode, commit: bool, capture_taps: bool,
		mut dumps: Option<&mut BTreeMap<String, Vec<f32>>>,
	) -> Result<(Vec<u32>, Vec<f32>), String> {
		self.flush_pending_taps();
		let b = rows.len();
		if b == 0 || b > MAX_BATCH {
			return Err(format!("chunk size {b} out of range 1..={MAX_BATCH}"));
		}
		let vocab = self.geom.vocab;
		if let Some(row) = rows.iter().find(|r| r.token as usize >= vocab) {
			return Err(format!("token id {} out of range (vocab size {vocab})", row.token));
		}
		if let Some(row) = rows.iter().find(|r| r.slot >= self.n_slots) {
			return Err(format!("slot {} out of range ({} slots)", row.slot, self.n_slots));
		}
		if let Some(row) = rows.iter().find(|r| r.pos >= self.max_ctx) {
			return Err(format!("position {} exceeds max_ctx {}", row.pos, self.max_ctx));
		}
		let contiguous =
			rows.iter().enumerate().all(|(i, r)| r.pos == rows[0].pos + i && r.slot == rows[0].slot);
		if !commit {
			// A verify forward may carry runs of several slots, but each slot's rows must be its
			// consecutive tokens, a slot may appear once, and snapshots hold MAX_VERIFY_ROWS.
			if b > MAX_VERIFY_ROWS {
				return Err(format!("verify forward rows {b} exceed {MAX_VERIFY_ROWS}"));
			}
			let mut seen = 0u32;
			let mut i = 0usize;
			while i < b {
				let slot = rows[i].slot;
				let start_pos = rows[i].pos;
				if seen & (1 << slot) != 0 {
					return Err(format!("verify rows repeat slot {slot}"));
				}
				seen |= 1 << slot;
				let mut j = i + 1;
				while j < b && rows[j].slot == slot {
					if rows[j].pos != start_pos + (j - i) {
						return Err(format!(
							"verify rows of slot {slot} are not consecutive positions ({} after {})",
							rows[j].pos,
							rows[j - 1].pos
						));
					}
					j += 1;
				}
				i = j;
			}
		}

		let hidden = self.geom.hidden;
		let hc_dim = self.geom.hc_dim();
		let (head_b, row_off, want_logits, sample_k) = match head {
			HeadMode::None => (0, 0, false, SampleTopK::None),
			HeadMode::LastRow { sample_k } => (1, (b - 1) * hc_dim, false, sample_k),
			HeadMode::AllRows { want_logits, sample_k } => (b, 0, want_logits, sample_k),
		};
		// Any row past the QSA budget switches the whole batch to the sparse path: below-budget
		// rows select all their groups, which is exactly the dense attention result.
		let qsa_sparse = match self.geom.attn {
			AttnKind::Qsa { budget, .. } => rows.iter().any(|r| r.pos + 1 > budget),
			AttnKind::DenseGqa => false,
		};

		let tok_i32: Vec<i32> = rows.iter().map(|r| r.token as i32).collect();
		let pos_i32: Vec<i32> =
			rows.iter().map(|r| i32::try_from(r.pos).expect("pos overflow")).collect();
		let slot_i32: Vec<i32> =
			rows.iter().map(|r| i32::try_from(r.slot).expect("slot overflow")).collect();
		// Hash each row through its own slot's n-gram state; contiguous rows of one slot are one
		// run, so they hash in order exactly as a single-sequence chunk does.
		let ple_ids = self.ple_hasher.as_mut().map(|hashers| {
			let mut ids: Vec<i64> = Vec::with_capacity(b * crate::qwen::PLE_HEADS);
			let mut i = 0;
			while i < b {
				let slot = rows[i].slot;
				let start = i;
				while i < b && rows[i].slot == slot && rows[i].pos == rows[start].pos + (i - start) {
					i += 1;
				}
				let run: Vec<u32> = rows[start..i].iter().map(|r| r.token).collect();
				hashers[slot].hash_tokens_into(&run, commit, &mut ids);
			}
			ids
		});

		// Allocate KV pages for every written row position before the kernels read the tables.
		let mut max_end = [0usize; MAX_SLOTS];
		for r in rows {
			let end = &mut max_end[r.slot];
			*end = (*end).max(r.pos + 1);
		}
		let mut page_uploads: Vec<(usize, usize, usize)> = Vec::new();
		for (slot, &end) in max_end.iter().enumerate().take(self.n_slots) {
			if end == 0 {
				continue;
			}
			if let Some((old, new)) = self.kv.prepare(slot, end)? {
				page_uploads.push((slot, old, new));
			}
		}

		// The bf16 push counter is one per rank but the recv counter is per row: a forward
		// with fewer rows leaves the unused rows' recv counters stale, so a later wider
		// forward would wait forever on seq values the peer never writes. Rebase both
		// counters at the start of every bf16 forward so seq runs 1..N within it.
		if self.can_use_p2p_bf16(b, commit) {
			for r in &self.ranks {
				hip::set_device(r.dev);
				r.p2p.bf16_push_seq.zero(r.s);
				r.p2p.bf16_recv_seq.zero(r.s);
			}
		}

		for r in &self.ranks {
			hip::set_device(r.dev);
			// SAFETY: `tok_i32`, `pos_i32`, `slot_i32`, `ple_ids`, and the page table slices in
			// `self.kv` remain live and unmodified until `hip::sync(r.s)` completes near the end
			// of this function.
			unsafe {
				r.tok_buf.upload(&tok_i32, r.s);
				r.pos_buf.upload(&pos_i32, r.s);
				r.slot_buf.upload(&slot_i32, r.s);
				for &(slot, old, new) in &page_uploads {
					r.kv_page_table.upload_at(
						slot * self.kv.pages_per_slot + old,
						&self.kv.slot_pages[slot][old..new],
						r.s,
					);
				}
				if let Some(ids) = &ple_ids {
					r.ple_row_ids.upload(ids, r.s);
				}
			}
		}

		let can_graph = dumps.is_none()
			&& head_b > 0
			&& ((!commit && b <= MAX_VERIFY_ROWS) || (commit && (b == 1 || (b <= 8 && head_b == b))));

		if can_graph {
			let key =
				GraphKey { b, head_b, row_off, sample_k, commit, capture_taps, qsa_sparse, contiguous };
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
							self.launch_rank_full(ri, key, rows[0].slot);
						})
					};
					per_rank.push(g);
				}
				self.graphs.insert(key, per_rank);
			}
			let per_rank = &self.graphs[&key];
			for (r, g) in self.ranks.iter().zip(per_rank.iter()) {
				hip::set_device(r.dev);
				// SAFETY: `tok_buf`/`pos_buf`/`slot_buf`/`ple_row_ids`/page table uploads were queued
				// earlier on `r.s`, and all captured buffers remain live across the launch.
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
				let use_bf16 = self.can_use_p2p_bf16(b, commit);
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
						false,
						contiguous,
						rows[0].slot,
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
					self.launch_rank_mlp_core(ri, l, b, false, use_bf16, None);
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
					d.insert(format!("layer_{l}"), Self::dump_buf(&self.ranks[0], &self.ranks[0].h4, b * hc_dim));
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
			let k_shard = if want_samples { k_req.min(r.w.vocab_n) } else { 0 };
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
				sample_cache.push(RankTopK { ids, vals, stats, k_shard });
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

		if std::env::var_os("LEET_P2P_CHECK").is_some() && self.can_use_p2p_bf16(b, commit) {
			let (pushes, recvs) = self.p2p_bf16_counters();
			for row in 0..b {
				for (ri, push) in pushes.iter().enumerate() {
					if *push != pushes[0] || recvs[ri][row] != pushes[0] {
						panic!("bf16 p2p counters desynced after b={b} forward: push={pushes:?} recv={recvs:?}");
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

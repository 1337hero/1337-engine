//! C ABI of `kernels/fitq.cpp`.

use super::Stream;

unsafe extern "C" {
	pub fn fk_had_quant(
		s: Stream, x: *const f32, sign_bits: *const u32, k: i32, rot_in: i32, b: i32, xq: *mut i8,
		xd: *mut f32, xtot: *mut f32, xs: i32,
	);
	pub fn fk_had_out128(
		s: Stream, y: *mut f32, out_signs: *const u32, rows: i32, b: i32, y_stride: i32,
	);
	#[allow(dead_code)]
	pub fn fk_plain8(
		s: Stream, u8_w: *const u8, s_row: *const u16, xq: *const i8, xd: *const f32, xs: i32,
		b_off: i32, y: *mut f32, rows: i64, cols: i32, n: i32, y_stride: i32,
	);
	pub fn fk_plain8_tiled(
		s: Stream, u8_tiled: *const u8, s_row: *const u16, xq: *const i8, xd: *const f32, xs: i32,
		b_off: i32, y: *mut f32, rows: i64, cols: i32, n: i32, y_stride: i32,
	);
	pub fn fk_plain8_tiled_f32(
		s: Stream, u8_tiled: *const u8, s_row: *const f32, xq: *const i8, xd: *const f32, xs: i32,
		b_off: i32, y: *mut f32, rows: i64, cols: i32, n: i32, y_stride: i32,
	);
	pub fn fk_plain8_tiled_had128(
		s: Stream, u8_tiled: *const u8, s_row: *const u16, x: *const f32, sign_bits: *const u32,
		y: *mut f32, rows: i64, cols: i32, n: i32, y_stride: i32,
	);
	pub fn fk_plain8_tiled_had128_f32(
		s: Stream, u8_tiled: *const u8, s_row: *const f32, x: *const f32, sign_bits: *const u32,
		y: *mut f32, rows: i64, cols: i32, n: i32, y_stride: i32,
	);
	pub fn fk_plain8_tiled_m64(
		s: Stream, u8_tiled: *const u8, s_row: *const u16, xq: *const i8, xd: *const f32, xs: i32,
		b_off: i32, y: *mut f32, rows: i64, cols: i32, n: i32, y_stride: i32,
	);
	pub fn fk_plain8_tiled_m64_f32(
		s: Stream, u8_tiled: *const u8, s_row: *const f32, xq: *const i8, xd: *const f32, xs: i32,
		b_off: i32, y: *mut f32, rows: i64, cols: i32, n: i32, y_stride: i32,
	);
	pub fn fk_plain8_sdot4(
		s: Stream, u8_w: *const u8, s_row: *const u16, xq: *const i8, xd: *const f32, xs: i32,
		y: *mut f32, m: i32, k: i32, b: i32, y_stride: i32,
	);
	pub fn fk_plain8_sdot4_f32(
		s: Stream, u8_w: *const u8, s_row: *const f32, xq: *const i8, xd: *const f32, xs: i32,
		y: *mut f32, m: i32, k: i32, b: i32, y_stride: i32,
	);
	pub fn fk_packed(
		s: Stream, is_t6: i32, streams: *const u32, s_row: *const u16, unit: f32, xq: *const i8,
		xd: *const f32, xtot: *const f32, xs: i32, b_off: i32, y: *mut f32, rows: i64, cols: i32, n: i32,
		y_stride: i32,
	);
	#[allow(dead_code)]
	pub fn fk_debug_tile(s: Stream, tw: *const u32, code: i32, out: *mut u8);
	#[allow(dead_code)]
	pub fn fk_packed_code(
		s: Stream, code: i32, streams: *const u32, s_row: *const f32, unit: f32, xq: *const i8,
		xd: *const f32, xtot: *const f32, xs: i32, b_off: i32, y: *mut f32, rows: i64, cols: i32, n: i32,
		y_stride: i32,
	);
	pub fn fk_moe_pairs(
		s: Stream, all_streams: *const u32, exp_word_off: *const i64, exp_is_t6: *const u8,
		all_srow: *const u16, exp_units: *const f32, rows: i32, cols: i32, n_pairs: i32,
		tok_idx: *const i32, exp_ids: *const i32, xq: *const i8, xd: *const f32, xtot: *const f32,
		xs: i32, y: *mut f32,
	);
	pub fn fk_moe_pairs_v2(
		s: Stream, all_streams: *const u32, exp_word_off: *const i64, exp_fq_id: *const i32,
		all_srow: *const f32, exp_units: *const f32, rows: i32, cols: i32, n_pairs: i32,
		tok_idx: *const i32, exp_ids: *const i32, xq: *const i8, xd: *const f32, xtot: *const f32,
		xs: i32, y: *mut f32,
	);
	pub fn fk_moe_group(
		s: Stream, tok_idx: *const i32, exp_ids: *const i32, n_pairs: i32, n_local_experts: i32,
		n_groups: *mut i32, grp_exp: *mut i32, grp_cnt: *mut i32, grp_pairs: *mut i32,
		grp_toks: *mut i32, pair_grp: *mut i32,
	);
	pub fn fk_moe_grouped(
		s: Stream, all_streams: *const u32, exp_word_off: *const i64, exp_is_t6: *const u8,
		all_srow: *const u16, exp_units: *const f32, rows: i32, cols: i32, max_groups: i32,
		n_groups: *const i32, grp_exp: *const i32, grp_cnt: *const i32, grp_pairs: *const i32,
		grp_toks: *const i32, xq: *const i8, xd: *const f32, xtot: *const f32, xs: i32, y: *mut f32,
	);
	/// The whole routed MoE back half -- gate_up, swiglu, down and the top-8 reduce -- as one
	/// launch when the batch fits the fused window and the persistent grid fits resident, otherwise
	/// the same sequence of separate launches.
	#[allow(clippy::too_many_arguments)]
	pub fn fk_moe_back_half(
		s: Stream, gu_streams: *const u32, gu_word_off: *const i64, gu_is_t6: *const u8,
		gu_srow: *const u16, gu_units: *const f32, rows: i32, cols: i32, max_groups: i32,
		n_groups: *const i32, grp_exp: *const i32, grp_cnt: *const i32, grp_pairs: *const i32,
		grp_toks: *const i32, xq_in: *const i8, xd_in: *const f32, xtot_in: *const f32, xs: i32,
		gu_y: *mut f32, gu_out_signs: *const u32, down_in_signs: *const u32, exp_ids: *const i32,
		n_pairs: i32, xq_act: *mut i8, xd_act: *mut f32, xtot_act: *mut f32, inter_local: i32,
		down_rot_in: i32, dn_streams: *const u32, dn_word_off: *const i64, dn_is_t6: *const u8,
		dn_srow: *const u16, dn_units: *const f32, dn_y: *mut f32, down_out_signs: *const u32,
		exp_weights: *const f32, mlp_out: *mut f32, hidden: i32, b: i32, top_k: i32,
		pair_gu_done: *mut u32, pair_grp: *const i32, grp_sw_done: *mut u32, grp_sw_ack: *mut u32,
		pair_dn_done: *mut u32, tok_dn_ack: *mut u32, sh_gate_u8: *const u8, sh_gate_srow: *const u16,
		sh_up_u8: *const u8, sh_up_srow: *const u16, sh_w_gsc: *const u16, x_raw: *const f32,
		sh_act: *mut f32, sh_gsc: *mut f32, sh_local: i32, spin_limit: i32, err: *mut i32,
	);
	/// Batch ceiling of the fused routed-MoE kernels. Must equal `engine::MOE_FUSE_MAX_BATCH`,
	/// which sizes the release counters those kernels index.
	#[allow(dead_code)]
	pub fn fk_moe_fuse_max_batch() -> i32;
	pub fn fk_embed_int8row(
		s: Stream, u8_w: *const u8, scale: *const u16, tokens: *const i32, out: *mut f32, d: i32, b: i32,
		n_streams: i32,
	);
	pub fn fk_bf16_gemm(
		s: Stream, w: *const u16, x: *const f32, y: *mut f32, m: i32, k: i32, b: i32, y_stride: i32,
	);
	pub fn fk_hc_norm(
		s: Stream, x: *const f32, w: *const u16, normed: *mut f32, scaled: *mut f32, h: i32, b: i32,
		eps: f32,
	);
	pub fn fk_rmsnorm(
		s: Stream, x: *const f32, w: *const u16, out: *mut f32, h: i32, b: i32, eps: f32,
		zero_centered: i32,
	);
	pub fn fk_swiglu_split(s: Stream, gu: *const f32, out: *mut f32, inter: i32, b: i32);
	pub fn fk_silu_inplace(s: Stream, x: *mut f32, n: i32);
	pub fn fk_hc_mix_combine(
		s: Stream, mix_logits: *const f32, normed: *const f32, mixed: *mut f32, h: i32, b: i32,
	);
	pub fn fk_hc_norm_quant_inject(
		s: Stream, x: *const f32, hc_norm_w: *const u16, w_inject: *const u16, sign_in: *const u32,
		normed: *mut f32, inj_out: *mut f32, xq: *mut i8, xd: *mut f32, xtot: *mut f32, xs: i32, h: i32,
		rot_in: i32, b: i32, eps: f32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_hc_norm_quant_inject_p2p_bf16(
		s: Stream, x: *mut f32, hc_norm_w: *const u16, w_inject: *const u16, sign_in: *const u32,
		normed: *mut f32, inj_out: *mut f32, xq: *mut i8, xd: *mut f32, xtot: *mut f32, xs: i32,
		own_out: *const f32, my_scratch: *const u64, my_flags: *const u64, recv_seq: *mut u32,
		my_rank: i32, tp: i32, b: i32, spin_limit: i32, err: *mut i32,
	);
	/// A whole HC side in one launch when the grid fits resident: the norm/quant/inject producer
	/// per token, the `w_down` GEMV, the lora act+quant, the `w_up` GEMV with the 4-stream combine,
	/// and the next projection's rotated quant when the shape allows it. Returns 1 when that quant
	/// ran here, 0 when it launched without one, and -1 when the caller must keep the separate
	/// launches.
	#[allow(clippy::too_many_arguments)]
	pub fn fk_hc_du_combine(
		s: Stream, x: *mut f32, hc_norm_w: *const u16, w_inject: *const u16, sign_in: *const u32,
		normed: *mut f32, inj_out: *mut f32, xq: *mut i8, xd: *mut f32, xs: i32, own_out: *const f32,
		my_scratch: *const u64, my_flags: *const u64, recv_seq: *mut u32, my_rank: i32, tp: i32, b: i32,
		spin_limit: i32, err: *mut i32, w_dn_u8: *const u8, w_dn_srow: *const u16, hc_lora: *mut f32,
		hc_rank: i32, k: i32, ready: *mut u32, produced: *mut u32, consumed: *mut u32,
		lora_done: *mut u32, lora_ack: *mut u32, w_up_u8: *const u8, w_up_srow: *const u16,
		up_sout: *const u32, down_sout: *const u32, up_sin: *const u32, push_signs: *const u32,
		do_had_out128: i32, push_own: *mut f32, push_seq: *mut u32, arrival_cnt: *mut u32,
		local_row_hash: *mut u32, peer0_scratch: *mut u64, peer0_flags: *mut u64,
		peer1_scratch: *mut u64, peer1_flags: *mut u64, do_push: i32, mixed: *mut f32, h: i32,
		q_sign: *const u32, q_xq: *mut i8, q_xd: *mut f32, q_xtot: *mut f32, q_xs: i32, q_done: *mut u32,
	) -> i32;
	#[allow(clippy::too_many_arguments)]
	pub fn fk_hc_du_combine_f32(
		s: Stream, x: *mut f32, hc_norm_w: *const u16, w_inject: *const u16, sign_in: *const u32,
		normed: *mut f32, inj_out: *mut f32, xq: *mut i8, xd: *mut f32, xs: i32, own_out: *const f32,
		my_scratch: *const u64, my_flags: *const u64, recv_seq: *mut u32, my_rank: i32, tp: i32, b: i32,
		spin_limit: i32, err: *mut i32, w_dn_u8: *const u8, w_dn_srow: *const f32, hc_lora: *mut f32,
		hc_rank: i32, k: i32, ready: *mut u32, produced: *mut u32, consumed: *mut u32,
		lora_done: *mut u32, lora_ack: *mut u32, w_up_u8: *const u8, w_up_srow: *const f32,
		up_sout: *const u32, down_sout: *const u32, up_sin: *const u32, push_signs: *const u32,
		do_had_out128: i32, push_own: *mut f32, push_seq: *mut u32, arrival_cnt: *mut u32,
		local_row_hash: *mut u32, peer0_scratch: *mut u64, peer0_flags: *mut u64,
		peer1_scratch: *mut u64, peer1_flags: *mut u64, do_push: i32, mixed: *mut f32, h: i32,
		q_sign: *const u32, q_xq: *mut i8, q_xd: *mut f32, q_xtot: *mut f32, q_xs: i32, q_done: *mut u32,
	) -> i32;
	#[allow(clippy::too_many_arguments)]
	pub fn fk_p2p_push_bf16(
		s: Stream, own_inout: *mut f32, out_signs: *const u32, do_had_out128: i32, push_seq: *mut u32,
		arrival_cnt: *mut u32, local_row_hash: *mut u32, peer0_scratch: *mut u64, peer0_flags: *mut u64,
		peer1_scratch: *mut u64, peer1_flags: *mut u64, h: i32, b: i32, my_rank: i32, tp: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_p2p_recv_bf16(
		s: Stream, own_in: *const f32, hidden: *mut f32, inj_logits: *const f32, my_scratch: *const u64,
		my_flags: *const u64, recv_seq: *mut u32, h: i32, b: i32, my_rank: i32, tp: i32, hc_inject: i32,
		spin_limit: i32, err: *mut i32,
	);
	pub fn fk_hc_lora_act_quant(
		s: Stream, lora_in: *const f32, down_out_signs: *const u32, up_in_signs: *const u32, xq: *mut i8,
		xd: *mut f32, xtot: *mut f32, xs: i32, hc_rank: i32, down_rot_out: i32, up_rot_in: i32, b: i32,
	);
	pub fn fk_hc_up_combine(
		s: Stream, u8_w: *const u8, s_row: *const u16, out_signs: *const u32, xq: *const i8,
		xd: *const f32, xs: i32, normed: *const f32, mixed: *mut f32, h: i32, hc_rank: i32, b: i32,
	);
	pub fn fk_hc_up_combine_f32(
		s: Stream, u8_w: *const u8, s_row: *const f32, out_signs: *const u32, xq: *const i8,
		xd: *const f32, xs: i32, normed: *const f32, mixed: *mut f32, h: i32, hc_rank: i32, b: i32,
	);
	#[allow(clippy::too_many_arguments)]
	/// Runs the HC mix's up projection, and when the whole grid fits resident also the next
	/// projection's rotated quant as an epilogue. Returns 1 when that quant ran here, 0 when the
	/// caller still has to launch it.
	pub fn fk_hc_lora_up_combine(
		s: Stream, u8_w: *const u8, s_row: *const u16, out_signs: *const u32, lora_in: *const f32,
		down_out_signs: *const u32, up_in_signs: *const u32, normed: *const f32, mixed: *mut f32, h: i32,
		hc_rank: i32, b: i32, q_sign: *const u32, q_xq: *mut i8, q_xd: *mut f32, q_xtot: *mut f32,
		xs: i32, q_done: *mut u32, spin_limit: i32, err: *mut i32,
	) -> i32;
	#[allow(clippy::too_many_arguments)]
	pub fn fk_hc_lora_up_combine_f32(
		s: Stream, u8_w: *const u8, s_row: *const f32, out_signs: *const u32, lora_in: *const f32,
		down_out_signs: *const u32, up_in_signs: *const u32, normed: *const f32, mixed: *mut f32, h: i32,
		hc_rank: i32, b: i32, q_sign: *const u32, q_xq: *mut i8, q_xd: *mut f32, q_xtot: *mut f32,
		xs: i32, q_done: *mut u32, spin_limit: i32, err: *mut i32,
	) -> i32;
	pub fn fk_p2p_allreduce(
		s: Stream, own_in: *const f32, residual_in: *const f32, out: *mut f32, my_scratch: *mut f32,
		my_flags: *mut u64, seq_ctrs: *mut u32, peer0_scratch: *mut f32, peer0_flags: *mut u64,
		peer1_scratch: *mut f32, peer1_flags: *mut u64, n_elems: i32, my_rank: i32, tp: i32,
		spin_limit: i32, err: *mut i32,
	);
	pub fn fk_p2p_allreduce_hc_inject(
		s: Stream, own_in: *const f32, hidden: *mut f32, inj_logits: *const f32, my_scratch: *mut f32,
		my_flags: *mut u64, seq_ctrs: *mut u32, peer0_scratch: *mut f32, peer0_flags: *mut u64,
		peer1_scratch: *mut f32, peer1_flags: *mut u64, b: i32, hidden_dim: i32, my_rank: i32, tp: i32,
		spin_limit: i32, err: *mut i32,
	);
	pub fn fk_argmax_fast(
		s: Stream, logits: *const f32, n: i64, stride: i64, b: i32, part_v: *mut f32, part_i: *mut i32,
		out: *mut i32,
	);
	pub fn fk_ple_gather_t4(
		s: Stream, shard_streams: *const *const u32, shard_scales: *const *const u16,
		row_ids: *const i64, out: *mut f32, shard_base: i32, n_local_shards: i32, shard_rows: i32,
		ple_heads: i32, unit: f32, b: i32,
	);
	pub fn fk_ple_gather_int8row(
		s: Stream, shard_rows: *const *const u8, shard_scales: *const *const u16, row_ids: *const i64,
		out: *mut f32, shard_base: i32, n_local_shards: i32, shard_rows: i32, ple_heads: i32, b: i32,
	);
	pub fn fk_ple_gate(
		s: Stream, key_raw: *const f32, val: *const f32, hidden: *const f32, n_key: *const u16,
		n_qry: *const u16, n_conv: *const u16, gated_val: *mut f32, gv_norm: *mut f32, h: i32, b: i32,
		eps: f32,
	);
	pub fn fk_ple_conv_add(
		s: Stream, gated_val: *const f32, gv_norm: *const f32, conv_w: *const u16, conv_state: *mut f32,
		verify_dst: *mut f32, hidden: *mut f32, hc_dim: i32, b: i32, pos_ptr: *const i32,
		slot_ptr: *const i32, slot_stride: i32, commit: i32,
	);
	pub fn fk_gdn_conv(
		s: Stream, qkv_in: *const f32, conv_w: *const u16, conv_state: *mut f32, verify_dst: *mut f32,
		qkv_out: *mut f32, conv_dim: i32, in_stride: i32, b: i32, pos_ptr: *const i32,
		slot_ptr: *const i32, slot_stride: i32, commit: i32,
	);
	pub fn fk_gdn_wy_prefill(
		s: Stream, state: *mut u16, qkv: *const f32, z: *const f32, a_in: *const f32, b_in: *const f32,
		a_log: *const u16, dt_bias: *const u16, norm_w: *const u16, out: *mut f32, wy_w: *mut u16,
		wy_u: *mut f32, wy_q: *mut u16, wy_k: *mut u16, wy_qk: *mut u16, wy_g_end: *mut f32, hk: i32,
		hv: i32, z_stride: i32, ab_stride: i32, b: i32, eps: f32, gate_is_silu: i32,
	);
	/// Returns 1 when the out_proj's rotated quant rode the norm/gate launch, 0 otherwise.
	#[allow(clippy::too_many_arguments)]
	pub fn fk_gdn_step(
		s: Stream, state: *mut u16, verify_k: *mut f32, verify_v: *mut f32, verify_db: *mut f32,
		qkv: *const f32, z: *const f32, a_in: *const f32, b_in: *const f32, a_log: *const u16,
		dt_bias: *const u16, norm_w: *const u16, out: *mut f32, hk: i32, hv: i32, z_stride: i32,
		ab_stride: i32, b: i32, eps: f32, commit: i32, gate_is_silu: i32, q_sign: *const u32,
		q_xq: *mut i8, q_xd: *mut f32, q_xtot: *mut f32, q_xs: i32, q_done: *mut u32, spin_limit: i32,
		err: *mut i32, slot_ptr: *const i32, slot_stride: i32,
	) -> i32;
	#[allow(clippy::too_many_arguments)]
	pub fn fk_commit_verify(
		s: Stream, gdn_states: *mut u16, gdn_conv_states: *mut f32, verify_gdn_conv_in: *const f32,
		verify_gdn_k: *const f32, verify_gdn_v: *const f32, verify_gdn_db: *const f32,
		ple_conv_state: *mut f32, verify_ple_gvn: *const f32, idx_k_tail: *mut f32,
		verify_idx_tail_steps: *const f32, commit_meta: *const i32, n_gdn_layers: i32, hk: i32, hv: i32,
		conv_dim: i32, conv_ring: i32, hc_dim: i32, n_qsa_layers: i32, idx_tail_elems: i32,
		verify_max_b: i32, n_slots: i32,
	);
	#[allow(dead_code)]
	pub fn fk_commit_conv_ring(
		s: Stream, ring: *mut f32, src: *const f32, dim: i32, src_stride: i32, ring_len: i32, pos0: i32,
		n_accept: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_qsa_prep(
		s: Stream, qg_in: *const f32, k_in: *const f32, v_in: *const f32, q_nw: *const u16,
		k_nw: *const u16, q_out: *mut f32, kc: *mut u16, vc: *mut u16, hq: i32, hkv: i32, kv_stride: i32,
		pos_ptr: *const i32, slot_ptr: *const i32, page_table: *const i32, pages_per_slot: i32,
		rotary_dim: i32, rope_theta: f32, b: i32, eps: f32, commit: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_qsa_attn(
		s: Stream, q_in: *const f32, qg_in: *const f32, kc: *const u16, vc: *const u16, out: *mut f32,
		hq: i32, hkv: i32, q_head_start: i32, kv_head_start: i32, kv_group_size: i32,
		pos_ptr: *const i32, slot_ptr: *const i32, page_table: *const i32, pages_per_slot: i32, b: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_qsa_attn_split4(
		s: Stream, q_in: *const f32, qg_in: *const f32, kc: *const u16, vc: *const u16, out: *mut f32,
		hq: i32, hkv: i32, q_head_start: i32, kv_head_start: i32, kv_group_size: i32,
		pos_ptr: *const i32, slot_ptr: *const i32, page_table: *const i32, pages_per_slot: i32, b: i32,
	);
	pub fn fk_qsa_idx_qk(
		s: Stream, qk_in: *const f32, q_nw: *const u16, q_out: *mut f32, k_out: *mut f32,
		pos0_ptr: *const i32, b: i32,
	);
	pub fn fk_qsa_idx_finalize(
		s: Stream, k_raw: *const f32, k_nw: *const u16, tail: *mut f32, tail_steps: *mut f32,
		kc_out: *mut u16, pos_ptr: *const i32, slot_ptr: *const i32, groups_per_slot: i32,
		tail_stride: i32, b: i32, commit: i32,
	);
	pub fn fk_qsa_idx_score(
		s: Stream, idx_q: *const f32, kc: *const u16, scores: *mut f32, pos_ptr: *const i32,
		slot_ptr: *const i32, groups_per_slot: i32, b: i32, stride: i32,
	);
	pub fn fk_qsa_idx_topk(
		s: Stream, scores: *const f32, sel: *mut i32, sel_n: *mut i32, pos0_ptr: *const i32, b: i32,
		stride: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_qsa_attn_sparse(
		s: Stream, q_in: *const f32, sel: *const i32, sel_n: *const i32, kc: *const u16, vc: *const u16,
		pm: *mut f32, pl: *mut f32, pacc: *mut f32, hq: i32, hkv: i32, q_head_start: i32,
		kv_head_start: i32, kv_group_size: i32, pos_ptr: *const i32, slot_ptr: *const i32,
		page_table: *const i32, pages_per_slot: i32, b: i32,
	);
	pub fn fk_qsa_attn_merge(
		s: Stream, pm: *const f32, pl: *const f32, pacc: *const f32, qg_in: *const f32, out: *mut f32,
		hq: i32, b: i32,
	);
	pub fn fk_moe_route(
		s: Stream, logits: *const f32, tok_idx: *mut i32, exp_ids: *mut i32, exp_weights: *mut f32,
		b: i32, n_experts: i32, top_k: i32, expert_start: i32, expert_end: i32,
	);
	pub fn fk_moe_route_group(
		s: Stream, logits: *const f32, tok_idx: *mut i32, exp_ids: *mut i32, exp_weights: *mut f32,
		n_groups: *mut i32, grp_exp: *mut i32, grp_cnt: *mut i32, grp_pairs: *mut i32,
		grp_toks: *mut i32, pair_grp: *mut i32, b: i32, top_k: i32, expert_start: i32, expert_end: i32,
		n_local_experts: i32,
	);
	pub fn fk_moe_swiglu_had_quant(
		s: Stream, gu_y: *const f32, gu_out_signs: *const u32, down_in_signs: *const u32,
		exp_ids: *const i32, xq: *mut i8, xd: *mut f32, xtot: *mut f32, xs: i32, n_pairs: i32,
		inter_local: i32, down_rot_in: i32,
	);
	pub fn fk_moe_down_unrot_reduce(
		s: Stream, down_y: *const f32, down_out_signs: *const u32, exp_ids: *const i32,
		exp_weights: *const f32, mlp_out: *mut f32, hidden: i32, top_k: i32, b: i32,
	);
	pub fn fk_moe_swiglu_had_quant_v2(
		s: Stream, gu_y: *const f32, gu_out_signs: *const u32, down_in_signs: *const u32,
		exp_ids: *const i32, xq: *mut i8, xd: *mut f32, xtot: *mut f32, xs: i32, n_pairs: i32,
		inter_local: i32, down_rot_in: i32, gu_rot_out: i32,
	);
	pub fn fk_moe_down_unrot_reduce_v2(
		s: Stream, down_y: *const f32, down_out_signs: *const u32, exp_ids: *const i32,
		exp_weights: *const f32, mlp_out: *mut f32, hidden: i32, top_k: i32, b: i32, down_rot_out: i32,
	);
	#[allow(dead_code)]
	pub fn fk_shared_swiglu(s: Stream, gate: *const f32, up: *const f32, act: *mut f32, n: i32);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_shared_gate_up_swiglu_plain8(
		s: Stream, gate_u8: *const u8, gate_srow: *const u16, up_u8: *const u8, up_srow: *const u16,
		w_gsc: *const u16, x_raw: *const f32, xq: *const i8, xd: *const f32, xs: i32, act: *mut f32,
		gsc_out: *mut f32, sh_local: i32, k: i32, b: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_shared_down_add_plain8(
		s: Stream, down_u8: *const u8, down_srow: *const u16, act: *const f32, gsc: *const f32,
		own_out: *mut f32, m: i32, sh_local: i32, b: i32, rot_in_128: i32, push_tp: i32, my_rank: i32,
		push_seq: *mut u32, arrival_cnt: *mut u32, local_row_hash: *mut u32, peer0_scratch: *mut u64,
		peer0_flags: *mut u64, peer1_scratch: *mut u64, peer1_flags: *mut u64,
	);
	pub fn fk_shared_gsc_vec(
		s: Stream, w_gsc: *const u16, x: *const f32, gsc_out: *mut f32, k: i32, b: i32,
	);
	pub fn fk_shared_gate_add_gated(
		s: Stream, mlp_out: *mut f32, shared_out: *const f32, gate_scalar: *const f32, d: i32, b: i32,
	);
	pub fn fk_shared_gate_up_swiglu(
		s: Stream, w_gate: *const u16, w_up: *const u16, w_gsc: *const u16, x: *const f32, act: *mut f32,
		gsc_out: *mut f32, sh_local: i32, k: i32, b: i32,
	);
	pub fn fk_shared_down_add(
		s: Stream, w: *const u16, act: *const f32, gsc: *const f32, own_out: *mut f32, m: i32, k: i32,
		b: i32,
	);
	pub fn fk_df2_cat5(s: Stream, taps: *const f32, tap_stride_rows: i32, out: *mut f32, m: i32);
	pub fn fk_df2_rms(
		s: Stream, x: *const f32, gain: *const u16, out: *mut f32, d: i32, rows: i32, eps: f32,
	);
	pub fn fk_df2_hnr(
		s: Stream, x: *mut f32, ld: i32, gain: *const u16, rows: i32, heads: i32, pos0_ptr: *const i32,
		eps: f32,
	);
	#[allow(dead_code)]
	pub fn fk_df2_qk_hnr(
		s: Stream, q: *mut f32, k: *mut f32, q_gain: *const u16, k_gain: *const u16, rows: i32, hq: i32,
		hkv: i32, pos0_ptr: *const i32, eps: f32,
	);
	pub fn fk_df2_ring_write(
		s: Stream, src: *const f32, ring: *mut u16, rows: i32, kv_dim: i32, pos0_ptr: *const i32,
	);
	#[allow(dead_code)]
	pub fn fk_df2_embed_block(
		s: Stream, u8_w: *const u8, scale: *const u16, anchor_id_ptr: *const i32, mask_id: i32,
		out: *mut f32,
	);
	#[allow(dead_code)]
	pub fn fk_df2_conv(
		s: Stream, x: *const f32, cf: *const f32, base: *const u16, side: i32, out: *mut f32, acc: i32,
	);
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub fn fk_df2_conv_quant_3(
		s: Stream, x: *const f32, cf: *const f32, base_w: *const u16, s0: *const u32, xq0: *mut i8,
		xd0: *mut f32, xtot0: *mut f32, s1: *const u32, xq1: *mut i8, xd1: *mut f32, xtot1: *mut f32,
		s2: *const u32, xq2: *mut i8, xd2: *mut f32, xtot2: *mut f32, xs: i32,
	);
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub fn fk_df2_conv_quant_2(
		s: Stream, x: *const f32, cf: *const f32, base_w: *const u16, s0: *const u32, xq0: *mut i8,
		xd0: *mut f32, xtot0: *mut f32, s1: *const u32, xq1: *mut i8, xd1: *mut f32, xtot1: *mut f32,
		xs: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_qkv_packed(
		s: Stream, q_st: *const u32, q_sr: *const u16, q_unit: f32, q_xq: *const i8, q_xd: *const f32,
		q_xtot: *const f32, q_out: *mut f32, q_rows: i32, k_st: *const u32, k_sr: *const u16,
		k_unit: f32, k_xq: *const i8, k_xd: *const f32, k_xtot: *const f32, k_out: *mut f32,
		kv_rows: i32, v_st: *const u32, v_sr: *const u16, v_unit: f32, v_xq: *const i8, v_xd: *const f32,
		v_xtot: *const f32, v_out: *mut f32, xs: i32, row_base: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_qkv_packed_v2(
		s: Stream, q_st: *const u32, q_sr: *const f32, q_unit: f32, q_code: i32, q_xq: *const i8,
		q_xd: *const f32, q_xtot: *const f32, q_out: *mut f32, q_rows: i32, k_st: *const u32,
		k_sr: *const f32, k_unit: f32, k_code: i32, k_xq: *const i8, k_xd: *const f32,
		k_xtot: *const f32, k_out: *mut f32, kv_rows: i32, v_st: *const u32, v_sr: *const f32,
		v_unit: f32, v_code: i32, v_xq: *const i8, v_xd: *const f32, v_xtot: *const f32, v_out: *mut f32,
		xs: i32, row_base: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_gu_packed_v2(
		s: Stream, g_st: *const u32, g_sr: *const f32, g_unit: f32, g_code: i32, g_xq: *const i8,
		g_xd: *const f32, g_xtot: *const f32, g_out: *mut f32, u_st: *const u32, u_sr: *const f32,
		u_unit: f32, u_code: i32, u_xq: *const i8, u_xd: *const f32, u_xtot: *const f32, u_out: *mut f32,
		ff_local: i32, xs: i32, row_base: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_gu_packed(
		s: Stream, g_st: *const u32, g_sr: *const u16, g_unit: f32, g_xq: *const i8, g_xd: *const f32,
		g_xtot: *const f32, g_out: *mut f32, u_st: *const u32, u_sr: *const u16, u_unit: f32,
		u_xq: *const i8, u_xd: *const f32, u_xtot: *const f32, u_out: *mut f32, ff_local: i32, xs: i32,
		row_base: i32,
	);
	#[allow(dead_code)]
	pub fn fk_df2_swiglu_quant(
		s: Stream, mg: *const f32, mu: *const f32, down_sign_in: *const u32, xq: *mut i8, xd: *mut f32,
		xtot: *mut f32, ff_local: i32, xs: i32,
	);
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub fn fk_df2_attn_quant(
		s: Stream, q: *const f32, kr: *const u16, vr: *const u16, bk: *const f32, bv: *const f32,
		o_sign_in: *const u32, xq: *mut i8, xd: *mut f32, xtot: *mut f32, hq_local: i32, hkv_local: i32,
		xs: i32, pos0_ptr: *const i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_p2p_allreduce_conv_add(
		s: Stream, own_in: *const f32, cf: *const f32, base_w: *const u16, h_inout: *mut f32,
		my_scratch: *mut u64, my_flags: *mut u64, seq_ctrs: *mut u32, peer_scratch: *mut u64,
		peer_flags: *mut u64, spin_limit: i32, err: *mut i32,
	);
	#[allow(dead_code)]
	pub fn fk_df2_top16_p2p_send(
		s: Stream, cand: *const i32, unary: *const f32, peer_buf: *mut u64, peer_flags: *mut u64,
		seq_ctr: *mut u32,
	);
	#[allow(clippy::too_many_arguments)]
	#[allow(dead_code)]
	pub fn fk_df2_top16_p2p_merge(
		s: Stream, own_cand: *const i32, own_unary: *const f32, my_buf: *const u64, my_flags: *const u64,
		seq_ctr: *mut u32, out_cand: *mut i32, out_unary: *mut f32, spin_limit: i32, err: *mut i32,
	);
	pub fn fk_df2_top16(
		s: Stream, logits: *const f32, rows: i32, n: i32, vocab0: i32, part_i: *mut i32,
		part_v: *mut f32, cand_out: *mut i32, unary_out: *mut f32,
	);
	pub fn fk_df2_top16_indexed(
		s: Stream, logits: *const f32, rows: i32, n: i32, vocab_ids: *const i32, part_i: *mut i32,
		part_v: *mut f32, cand_out: *mut i32, unary_out: *mut f32,
	);
	#[allow(dead_code)]
	pub fn fk_df2_selector_score(
		s: Stream, pred_cb: *const u16, succ_cb: *const u16, cand: *const i32, unary: *const f32,
		hidden: *const f32, anchor_id_ptr: *const i32, scores: *mut f32,
	);
	#[allow(dead_code)]
	pub fn fk_df2_walk(s: Stream, scores: *const f32, cand: *const i32, draft_ids: *mut i32);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_embed_block_rows(
		s: Stream, u8_w: *const u8, scale: *const u16, meta: *const i32, mask_id: i32, out: *mut f32,
		rows: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_conv_quant_3_rows(
		s: Stream, x: *const f32, cf: *const f32, base_w: *const u16, s0: *const u32, xq0: *mut i8,
		xd0: *mut f32, xtot0: *mut f32, s1: *const u32, xq1: *mut i8, xd1: *mut f32, xtot1: *mut f32,
		s2: *const u32, xq2: *mut i8, xd2: *mut f32, xtot2: *mut f32, rows: i32, xs: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_conv_quant_2_rows(
		s: Stream, x: *const f32, cf: *const f32, base_w: *const u16, s0: *const u32, xq0: *mut i8,
		xd0: *mut f32, xtot0: *mut f32, s1: *const u32, xq1: *mut i8, xd1: *mut f32, xtot1: *mut f32,
		s2: *const u32, xq2: *mut i8, xd2: *mut f32, xtot2: *mut f32, rows: i32, xs: i32,
	);
	pub fn fk_df2_conv_quant_1_unrot_rows(
		s: Stream, x: *const f32, cf: *const f32, base_w: *const u16, xq: *mut i8, xd: *mut f32,
		rows: i32, xs: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_conv_rows(
		s: Stream, x: *const f32, cf: *const f32, base: *const u16, side: i32, rows: i32, out: *mut f32,
		acc: i32,
	);
	pub fn fk_df2_qk_hnr_rows(
		s: Stream, q: *mut f32, k: *mut f32, q_gain: *const u16, k_gain: *const u16, hq: i32, hkv: i32,
		rows: i32, pos0_ptr: *const i32, eps: f32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_attn_quant_rows(
		s: Stream, q: *const f32, kr: *const u16, vr: *const u16, bk: *const f32, bv: *const f32,
		o_sign_in: *const u32, xq: *mut i8, xd: *mut f32, xtot: *mut f32, hq_local: i32, hkv_local: i32,
		rows: i32, xs: i32, pos0_ptr: *const i32, slot_stride: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_attn_quant_unrot_rows(
		s: Stream, q: *const f32, kr: *const u16, vr: *const u16, bk: *const f32, bv: *const f32,
		xq: *mut i8, xd: *mut f32, hq_local: i32, hkv_local: i32, rows: i32, xs: i32,
		pos0_ptr: *const i32, slot_stride: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_swiglu_quant_rows(
		s: Stream, mg: *const f32, mu: *const f32, down_sign_in: *const u32, xq: *mut i8, xd: *mut f32,
		xtot: *mut f32, ff_local: i32, rows: i32, xs: i32,
	);
	pub fn fk_df2_swiglu_quant_unrot_rows(
		s: Stream, mg: *const f32, mu: *const f32, xq: *mut i8, xd: *mut f32, ff_local: i32, rows: i32,
		xs: i32,
	);
	pub fn fk_df2_rms_rows_gather(
		s: Stream, x: *const f32, gain: *const u16, out: *mut f32, d: i32, rows: i32, block_rows: i32,
		eps: f32,
	);
	pub fn fk_df2_selector_score_rows(
		s: Stream, pred_cb: *const u16, succ_cb: *const u16, cand: *const i32, unary: *const f32,
		hidden: *const f32, meta: *const i32, scores: *mut f32, n_slots: i32,
	);
	pub fn fk_df2_walk_rows(
		s: Stream, scores: *const f32, cand: *const i32, draft_ids: *mut i32, n_slots: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_top16_p2p_send_rows(
		s: Stream, cand: *const i32, unary: *const f32, peer_buf: *mut u64, peer_flags: *mut u64,
		seq_ctr: *mut u32, n_buf: i32,
	);
	#[allow(clippy::too_many_arguments)]
	pub fn fk_df2_top16_p2p_merge_rows(
		s: Stream, own_cand: *const i32, own_unary: *const f32, my_buf: *const u64, my_flags: *const u64,
		seq_ctr: *mut u32, out_cand: *mut i32, out_unary: *mut f32, spin_limit: i32, err: *mut i32,
		n_buf: i32,
	);
	pub fn fk_f32_to_f16_clamp(s: Stream, src: *const f32, dst: *mut u16, n_elems: i32);
	pub fn fk_sdma_reduce_hc_inject_f16(
		s: Stream, own_in: *const f32, peer0_in: *const u16, peer1_in: *const u16, hidden: *mut f32,
		inj_logits: *const f32, b: i32, hidden_dim: i32, tp: i32,
	);
	pub fn fk_sdma_reduce_add_f16(
		s: Stream, own_in: *const f32, peer0_in: *const u16, peer1_in: *const u16,
		residual_in: *const f32, out: *mut f32, n_elems: i32, tp: i32,
	);
	pub fn fk_sample_topk_shard(
		s: Stream, logits: *const f32, n: i32, vocab0: i32, k_req: i32, part_i: *mut i32,
		part_v: *mut f32, part_stats: *mut f32, out_i: *mut i32, out_v: *mut f32, out_stats: *mut f32,
		rows: i32,
	);
}

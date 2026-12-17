//! Host-only shard checker: reassemble the per-rank views of TP=1/2/3 back into the
//! whole tensors and prove every shard cut is an exact partition. Ported from the
//! saber-engine pattern (`tools/pack/check_tp1_vs_tp2.py`), adapted to a single FITQ
//! container plus `ShardPlan`s: instead of comparing pack files, this walks every
//! record each rank consumes and checks the byte intervals of the whole-tensor
//! record they slice out of — per rank, per part — cover the record exactly once
//! (sharded) or once per rank (replicated). No GPU, no payload reads: header spans
//! and the plan ranges are the entire input.
//!
//! The interval arithmetic mirrors the slicing in `weights/plain8.rs` and
//! `weights/moe.rs` (row spans `r0*cols`, 16-row packed stream tiles, 32-row
//! out_signs groups, `/32` sign_in column groups, per-row-tile stream column
//! chunks). The GPU oracle stays the authority that those slices compute correctly;
//! this test's job is the partition arithmetic the oracle cannot see through: the
//! 128-aligned vocab/inter cuts, the uneven (6,5,5) GDN k-head split, the
//! (171,171,170) expert split, replicated-vs-partitioned KV heads, and PLE shards.

use super::geom::{
	FfnKind, MoeShardMode, PlePlacement, QwenGeom, ShardPlan, block_range, group_range,
};
use crate::fitq::{Fitq, RecordKind};
use serde_json::Value;
use std::collections::BTreeMap;

fn cfg_qwen4() -> Value {
	serde_json::json!({
		"model_type": "qwen4_moe",
		"text_config": {
			"model_type": "qwen4_moe_text",
			"hidden_size": 2048, "num_hidden_layers": 40, "vocab_size": 248320,
			"hc_lowrank": 256,
			"linear_num_key_heads": 16, "linear_num_value_heads": 32,
			"linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
			"output_gate_type": "sigmoid",
			"num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
			"indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048,
			"indexer_compress_ratio": 4,
			"num_experts": 256, "num_experts_per_tok": 8,
			"moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
			"ple_layer_ids": [2], "ple_embed_dim": 2048, "heads_per_ngram": 8,
			"ngram_size": 3, "split_ngram_parts": 128,
			"full_attention_interval": 4, "partial_rotary_factor": 0.25,
			"rope_parameters": {"rope_theta": 10000000.0}
		}
	})
}

fn cfg_qwen35() -> Value {
	serde_json::json!({
		"model_type": "qwen3_5",
		"text_config": {
			"model_type": "qwen3_5_text",
			"hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 248320,
			"linear_num_key_heads": 16, "linear_num_value_heads": 48,
			"linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
			"num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
			"intermediate_size": 17408,
			"full_attention_interval": 4,
			"rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
		}
	})
}

/// Qwen3.8-Flash-Next: MoE-512 with a 16-head GDN and PLE, no checkpoint on disk yet.
/// Keep in sync with `geom_tests::flash_cfg`.
fn cfg_flash_next() -> Value {
	serde_json::json!({
		"text_config": {
			"model_type": "qwen4_exp_text",
			"hidden_size": 2560, "num_hidden_layers": 48, "vocab_size": 262144,
			"hc_lowrank": 320,
			"linear_num_key_heads": 16, "linear_num_value_heads": 48,
			"linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
			"output_gate_type": "sigmoid",
			"num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
			"indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048,
			"indexer_compress_ratio": 4,
			"num_experts": 512, "num_experts_per_tok": 10,
			"moe_intermediate_size": 640, "shared_expert_intermediate_size": 640,
			"full_attention_interval": 4, "partial_rotary_factor": 0.25,
			"rope_parameters": {"rope_theta": 10000000.0}
		}
	})
}

fn plans(geom: &QwenGeom, tp: usize) -> Option<Vec<ShardPlan>> {
	ShardPlan::new(geom, tp, 0).ok()?;
	Some((0..tp).map(|r| ShardPlan::new(geom, tp, r).unwrap()).collect())
}

/// Assert `ranges` (one per rank, in rank order) exactly tile `[0, total)` in order.
fn assert_tiles(what: &str, total: usize, ranges: &[(usize, usize)]) {
	let mut cursor = 0usize;
	for (r, &(s, e)) in ranges.iter().enumerate() {
		assert_eq!(s, cursor, "{what}: rank {r} starts at {s}, expected {cursor} (gap or reorder)");
		assert!(e >= s && e <= total, "{what}: rank {r} range [{s},{e}] invalid for {total}");
		cursor = e;
	}
	assert_eq!(cursor, total, "{what}: ranks cover {cursor}, expected {total} (tail lost)");
}

#[test]
fn tp_plans_reassemble_every_sharded_axis() {
	for (family, cfg) in
		[("qwen4", cfg_qwen4()), ("qwen35", cfg_qwen35()), ("flash-next", cfg_flash_next())]
	{
		for placement in [PlePlacement::Vram, PlePlacement::HostMapped] {
			let geom = QwenGeom::from_config(&cfg, placement).unwrap();
			for tp in 1..=3 {
				let Some(plans) = plans(&geom, tp) else { continue };
				let tag = format!("{family} tp={tp}");

				assert_tiles(
					&format!("{tag} vocab"),
					geom.vocab,
					&plans.iter().map(|p| (p.vocab_start, p.vocab_end)).collect::<Vec<_>>(),
				);
				for (r, p) in plans.iter().enumerate() {
					let interior = r > 0;
					if interior {
						assert_eq!(p.vocab_start % 128, 0, "{tag} vocab cut rank {r} off the 128 grid");
					}
					assert_ne!(p.vocab_end, p.vocab_start, "{tag} rank {r} has empty vocab");
				}

				assert_tiles(
					&format!("{tag} q-heads"),
					geom.hq,
					&plans.iter().map(|p| (p.hq_start, p.hq_start + p.hq_local)).collect::<Vec<_>>(),
				);
				let kv: Vec<_> = plans.iter().map(|p| (p.hkv_start, p.hkv_start + p.hkv_local)).collect();
				if geom.hkv.is_multiple_of(tp) {
					assert_tiles(&format!("{tag} kv-heads"), geom.hkv, &kv);
					for p in &plans {
						assert_eq!(
							p.hkv_start,
							p.hq_start / p.kv_group_size,
							"{tag}: rank's kv block does not match its q-head group"
						);
					}
				} else {
					assert!(
						kv.iter().all(|&r| r == (0, geom.hkv)),
						"{tag} kv-heads not divisible by tp and not fully replicated: {kv:?}"
					);
				}

				assert_tiles(
					&format!("{tag} gdn k-heads"),
					geom.gdn_hk,
					&plans.iter().map(|p| (p.gdn_hk_start, p.gdn_hk_start + p.gdn_hk_local)).collect::<Vec<_>>(),
				);
				assert_tiles(
					&format!("{tag} gdn v-heads"),
					geom.gdn_hv,
					&plans.iter().map(|p| (p.gdn_hv_start, p.gdn_hv_start + p.gdn_hv_local)).collect::<Vec<_>>(),
				);
				for p in &plans {
					assert_eq!(
						p.gdn_hv_start,
						p.gdn_hk_start * geom.gdn_v_per_k(),
						"{tag}: v-head range does not follow its k-head block"
					);
				}
				assert_eq!(
					plans.iter().map(|p| p.gdn_conv_dim(&geom)).sum::<usize>(),
					(2 * geom.gdn_hk + geom.gdn_hv) * geom.gdn_d,
					"{tag}: conv widths do not sum to the whole conv"
				);

				match geom.ffn {
					FfnKind::Moe { n_experts, moe_inter, .. } => {
						let owned = plans[0].moe_mode == MoeShardMode::OwnedExperts;
						assert!(plans.iter().all(|p| p.moe_mode == plans[0].moe_mode));
						let ex: Vec<_> = plans.iter().map(|p| (p.expert_start, p.expert_end)).collect();
						if owned {
							assert_tiles(&format!("{tag} experts"), n_experts, &ex);
							let lens: Vec<_> = ex.iter().map(|&(s, e)| e - s).collect();
							assert!(
								lens.iter().all(|&l| (l as isize - lens[0] as isize).abs() <= 1),
								"{tag}: expert counts {lens:?} uneven beyond ±1"
							);
						} else {
							assert!(
								ex.iter().all(|&r| r == (0, n_experts)),
								"{tag}: intra-expert mode must replicate the expert set: {ex:?}"
							);
							assert_eq!(moe_inter % tp, 0, "{tag}: moe_inter {moe_inter} % {tp} truncates");
							assert_tiles(
								&format!("{tag} expert inter"),
								moe_inter,
								&(0..tp)
									.map(|r| {
										let il = moe_inter / tp;
										(r * il, (r + 1) * il)
									})
									.collect::<Vec<_>>(),
							);
						}
					}
					FfnKind::DenseSwiGlu { inter } => {
						assert_eq!(plans[0].expert_end, 0);
						assert_tiles(
							&format!("{tag} dense inter"),
							inter,
							&plans.iter().map(|p| (p.dense_inter_start, p.dense_inter_end)).collect::<Vec<_>>(),
						);
						for (r, p) in plans.iter().enumerate() {
							if r > 0 {
								assert_eq!(p.dense_inter_start % 128, 0, "{tag} dense inter cut rank {r} off the 128 grid");
							}
						}
					}
				}

				if let Some(ple) = geom.ple {
					let sh: Vec<_> = plans.iter().map(|p| (p.ple_shard_start, p.ple_shard_end)).collect();
					match ple.placement {
						PlePlacement::Vram => assert_tiles(&format!("{tag} ple shards"), ple.n_shards, &sh),
						PlePlacement::HostMapped => assert!(
							sh.iter().all(|&r| r == (0, ple.n_shards)),
							"{tag}: host-mapped PLE must stay whole: {sh:?}"
						),
					}
				}
			}
		}
	}
}

#[test]
fn block_and_group_range_agree_with_their_reference_laws() {
	for total in [128usize, 512, 1000, 248_320, 262_144] {
		for tp in 1..=3 {
			let blocks = total.div_ceil(128);
			let mut expect = 0usize;
			for r in 0..tp {
				let (s, e) = block_range(total, 128, tp, r);
				assert_eq!(s, expect);
				let want_len =
					if r + 1 == tp { total - s } else { (blocks / tp + usize::from(r < blocks % tp)) * 128 };
				assert_eq!(e - s, want_len, "block count");
				expect = e.min(total);
			}
			assert_eq!(expect, total);

			let mut expect = 0usize;
			for r in 0..tp {
				let (s, e) = group_range(total, tp, r);
				assert_eq!((s, e), (expect, expect + total / tp + usize::from(r < total % tp)));
				expect = e;
			}
			assert_eq!(expect, total);
		}
	}
}

/// Byte-interval ledger over whole-record spans: each add() records the source
/// interval a rank uses out of one record part; verify() proves every byte of the
/// part is used exactly `want` times across all ranks.
#[derive(Default)]
struct Cover {
	parts: BTreeMap<String, Part>,
}

struct Part {
	len: u64,
	want: usize,
	events: Vec<(i64, i64)>,
	bad: Option<String>,
}

impl Cover {
	fn add(&mut self, key: String, len: usize, want: usize, start: usize, end: usize) {
		let part = self.parts.entry(key.clone()).or_insert(Part {
			len: len as u64,
			want,
			events: Vec::new(),
			bad: None,
		});
		if part.want != want {
			part.bad =
				Some(format!("{key}: expected by want={} and want={want} in the same plan", part.want));
		}
		part.events.push((start as i64, 1));
		part.events.push((end as i64, -1));
	}

	fn verify(&mut self) -> Vec<String> {
		let mut bad = Vec::new();
		for (key, p) in self.parts.iter_mut() {
			if let Some(msg) = &p.bad {
				bad.push(msg.clone());
				continue;
			}
			p.events.sort();
			let mut depth = 0i64;
			let mut pos = 0i64;
			let mut i = 0usize;
			let mut fail: Option<String> = None;
			while i < p.events.len() {
				let at = p.events[i].0;
				if depth != p.want as i64 && at > pos {
					fail = Some(format!("{key}: depth {depth} over [{pos},{at}), expected {}", p.want));
					break;
				}
				while i < p.events.len() && p.events[i].0 == at {
					depth += p.events[i].1;
					i += 1;
				}
				pos = at;
			}
			if fail.is_none() && (depth != 0 || pos != p.len as i64) {
				fail = Some(format!("{key}: coverage ends at {pos} depth {depth}, want span {}", p.len));
			}
			if let Some(msg) = fail {
				bad.push(msg);
			}
		}
		bad
	}
}

fn shape2(rec: &crate::fitq::TensorRec) -> (usize, usize) {
	let (&rows, rest) = rec.shape.split_first().expect("empty shape");
	(rows, rest.iter().product::<usize>().max(1))
}

fn exact_bytes(dtype: &str) -> usize {
	match dtype {
		"BF16" | "F16" => 2,
		"F32" => 4,
		other => panic!("unsupported exact dtype {other} in shard ledger"),
	}
}

fn signs_bits_len(fq: &Fitq, name: &str) -> usize {
	let rec = fq.get(name).unwrap();
	let RecordKind::Signs { bits, .. } = rec.kind else {
		panic!("{name}: expected signs record");
	};
	bits.len
}

/// The rows `ranges` select out of every part of `name`, as intervals into the whole
/// record. Mirrors `load_plain8_rows` / `load_packed_rows` / exact row slicing.
fn add_rows(fq: &Fitq, cov: &mut Cover, name: &str, ranges: &[(usize, usize)], want: usize) {
	let rec = fq.get(name).unwrap_or_else(|e| panic!("{e}"));
	let (_rows, cols) = shape2(rec);
	match &rec.kind {
		RecordKind::Exact { dtype, data } => {
			let eb = exact_bytes(dtype);
			for &(r0, r1) in ranges {
				cov.add(format!("{name}#data"), data.len, want, r0 * cols * eb, r1 * cols * eb);
			}
		}
		RecordKind::Int8Row { scale, u8_part } => {
			for &(r0, r1) in ranges {
				cov.add(format!("{name}#u8"), u8_part.len, want, r0 * cols, r1 * cols);
				cov.add(format!("{name}#scale"), scale.len, want, r0 * 2, r1 * 2);
			}
		}
		RecordKind::Plain8 { s_row, u8_part, out_signs, .. } => {
			for &(r0, r1) in ranges {
				cov.add(format!("{name}#u8"), u8_part.len, want, r0 * cols, r1 * cols);
				cov.add(format!("{name}#s_row"), s_row.len, want, r0 * 2, r1 * 2);
				if let Some(os) = out_signs {
					cov.add(format!("{name}#out_signs"), os.len, want, r0 / 32 * 4, r1 / 32 * 4);
				}
			}
		}
		RecordKind::Packed { code, s_row, streams, out_signs, .. } => {
			let rw = cols / 16 * code.w * 4;
			for &(r0, r1) in ranges {
				cov.add(format!("{name}#streams"), streams.len, want, r0 / 16 * rw, r1 / 16 * rw);
				cov.add(format!("{name}#s_row"), s_row.len, want, r0 * 2, r1 * 2);
				if let Some(os) = out_signs {
					cov.add(format!("{name}#out_signs"), os.len, want, r0 / 32 * 4, r1 / 32 * 4);
				}
			}
		}
		other => panic!("{name}: unexpected kind {other:?} in row-sharded position"),
	}
}

/// Columns `[c0,c1)` out of every row of `name`, plus the per-row parts the loader
/// re-reads whole on the column path (`s_row`, `out_signs`, `scale`) at `full_want`,
/// plus the sign_in columns this rank now owns.
fn add_cols(
	fq: &Fitq, cov: &mut Cover, name: &str, c0: usize, c1: usize, want: usize, full_want: usize,
) {
	let rec = fq.get(name).unwrap_or_else(|e| panic!("{e}"));
	let (rows, cols) = shape2(rec);
	let sub = c1 - c0;
	match &rec.kind {
		RecordKind::Exact { dtype, data } => {
			let eb = exact_bytes(dtype);
			for r in 0..rows {
				let base = (r * cols + c0) * eb;
				cov.add(format!("{name}#data"), data.len, want, base, base + sub * eb);
			}
		}
		RecordKind::Int8Row { scale, u8_part } => {
			for r in 0..rows {
				let base = r * cols + c0;
				cov.add(format!("{name}#u8"), u8_part.len, want, base, base + sub);
			}
			cov.add(format!("{name}#scale"), scale.len, full_want, 0, scale.len);
		}
		RecordKind::Plain8 { s_row, u8_part, out_signs, sign_in, .. } => {
			for r in 0..rows {
				let base = r * cols + c0;
				cov.add(format!("{name}#u8"), u8_part.len, want, base, base + sub);
			}
			cov.add(format!("{name}#s_row"), s_row.len, full_want, 0, s_row.len);
			if let Some(os) = out_signs {
				cov.add(format!("{name}#out_signs"), os.len, full_want, 0, os.len);
			}
			if let Some(si) = sign_in {
				let bits = signs_bits_len(fq, si);
				cov.add(format!("{si}#bits"), bits, want, c0 / 32 * 4, c1 / 32 * 4);
			}
		}
		RecordKind::Packed { code, s_row, streams, out_signs, sign_in, .. } => {
			let ntc = cols / 16;
			for tr in 0..rows / 16 {
				let base = (tr * ntc + c0 / 16) * code.w * 4;
				cov.add(format!("{name}#streams"), streams.len, want, base, base + sub / 16 * code.w * 4);
			}
			cov.add(format!("{name}#s_row"), s_row.len, full_want, 0, s_row.len);
			if let Some(os) = out_signs {
				cov.add(format!("{name}#out_signs"), os.len, full_want, 0, os.len);
			}
			if let Some(si) = sign_in {
				let bits = signs_bits_len(fq, si);
				cov.add(format!("{si}#bits"), bits, want, c0 / 32 * 4, c1 / 32 * 4);
			}
		}
		other => panic!("{name}: unexpected kind {other:?} in column-sharded position"),
	}
}

/// Every part of `name` used whole by `want` rank(s) (replicated or gathered records).
fn add_whole(fq: &Fitq, cov: &mut Cover, name: &str, want: usize) {
	let rec = fq.get(name).unwrap_or_else(|e| panic!("{e}"));
	match &rec.kind {
		RecordKind::Exact { data, .. } => cov.add(format!("{name}#data"), data.len, want, 0, data.len),
		RecordKind::Int8Row { scale, u8_part } => {
			cov.add(format!("{name}#u8"), u8_part.len, want, 0, u8_part.len);
			cov.add(format!("{name}#scale"), scale.len, want, 0, scale.len);
		}
		RecordKind::Plain8 { s_row, u8_part, out_signs, .. } => {
			cov.add(format!("{name}#u8"), u8_part.len, want, 0, u8_part.len);
			cov.add(format!("{name}#s_row"), s_row.len, want, 0, s_row.len);
			if let Some(os) = out_signs {
				cov.add(format!("{name}#out_signs"), os.len, want, 0, os.len);
			}
		}
		RecordKind::Packed { s_row, streams, out_signs, .. } => {
			cov.add(format!("{name}#streams"), streams.len, want, 0, streams.len);
			cov.add(format!("{name}#s_row"), s_row.len, want, 0, s_row.len);
			if let Some(os) = out_signs {
				cov.add(format!("{name}#out_signs"), os.len, want, 0, os.len);
			}
		}
		RecordKind::PackedRow { scale, streams, .. } => {
			cov.add(format!("{name}#streams"), streams.len, want, 0, streams.len);
			cov.add(format!("{name}#scale"), scale.len, want, 0, scale.len);
		}
		other => panic!("{name}: unexpected kind {other:?} in whole-read position"),
	}
}

/// One TP configuration's worth of per-rank reads: every sliced record must cover its
/// span once across the ranks; whole-read records must match their replication degree.
fn ledger_one_tp(geom: &QwenGeom, fq: &Fitq, tp: usize) -> Vec<String> {
	let plans = match plans(geom, tp) {
		Some(p) => p,
		None => return Vec::new(),
	};
	geom.validate_tp(fq, tp, &plans).unwrap_or_else(|e| panic!("{} tp={tp}: {e}", geom.model_type));
	let p = &geom.tensor_prefix;
	let kv_mult = if plans[0].hkv_local == geom.hkv { tp } else { 1 };
	let d = geom.head_dim;
	let owned = plans[0].moe_mode == MoeShardMode::OwnedExperts;
	let mut cov = Cover::default();
	for plan in &plans {
		add_whole(fq, &mut cov, &format!("{p}embed_tokens.weight"), tp);
		add_rows(fq, &mut cov, "lm_head.weight", &[(plan.vocab_start, plan.vocab_end)], 1);

		for l in 0..geom.n_layers {
			let lp = format!("{p}layers.{l}.");
			if geom.is_full_attn(l) {
				let qg = plan.hq_start * 2 * d;
				add_rows(
					fq,
					&mut cov,
					&format!("{lp}self_attn.q_proj.weight"),
					&[(qg, qg + plan.hq_local * 2 * d)],
					1,
				);
				let kv = (plan.hkv_start * d, (plan.hkv_start + plan.hkv_local) * d);
				add_rows(fq, &mut cov, &format!("{lp}self_attn.k_proj.weight"), &[kv], kv_mult);
				add_rows(fq, &mut cov, &format!("{lp}self_attn.v_proj.weight"), &[kv], kv_mult);
				let o = (plan.hq_start * d, (plan.hq_start + plan.hq_local) * d);
				add_cols(fq, &mut cov, &format!("{lp}self_attn.o_proj.weight"), o.0, o.1, 1, tp);
			} else {
				let hd = geom.gdn_d;
				let hk = geom.gdn_hk;
				let k = (plan.gdn_hk_start * hd, (plan.gdn_hk_start + plan.gdn_hk_local) * hd);
				let v = (plan.gdn_hv_start * hd, (plan.gdn_hv_start + plan.gdn_hv_local) * hd);
				let qkv = [k, (hk * hd + k.0, hk * hd + k.1), (2 * hk * hd + v.0, 2 * hk * hd + v.1)];
				add_rows(fq, &mut cov, &format!("{lp}linear_attn.in_proj_qkv.weight"), &qkv, 1);
				add_rows(fq, &mut cov, &format!("{lp}linear_attn.conv1d.weight"), &qkv, 1);
				add_rows(fq, &mut cov, &format!("{lp}linear_attn.in_proj_z.weight"), &[v], 1);
				let vh = (plan.gdn_hv_start, plan.gdn_hv_start + plan.gdn_hv_local);
				for name in ["in_proj_a.weight", "in_proj_b.weight", "A_log", "dt_bias"] {
					add_rows(fq, &mut cov, &format!("{lp}linear_attn.{name}"), &[vh], 1);
				}
				add_cols(fq, &mut cov, &format!("{lp}linear_attn.out_proj.weight"), v.0, v.1, 1, tp);
			}

			match geom.ffn {
				FfnKind::DenseSwiGlu { .. } => {
					let i = (plan.dense_inter_start, plan.dense_inter_end);
					add_rows(fq, &mut cov, &format!("{lp}mlp.gate_proj.weight"), &[i], 1);
					add_rows(fq, &mut cov, &format!("{lp}mlp.up_proj.weight"), &[i], 1);
					add_cols(fq, &mut cov, &format!("{lp}mlp.down_proj.weight"), i.0, i.1, 1, tp);
				}
				FfnKind::Moe { moe_inter, shared_inter, .. } => {
					let (i0, i1) = if owned {
						(0, moe_inter)
					} else {
						let il = moe_inter / tp;
						(plan.rank * il, (plan.rank + 1) * il)
					};
					let full_want = if owned { 1 } else { tp };
					for e in plan.expert_start..plan.expert_end {
						add_rows(
							fq,
							&mut cov,
							&format!("{lp}mlp.experts.{e}.gate_up"),
							&[(i0, i1), (moe_inter + i0, moe_inter + i1)],
							1,
						);
						add_cols(fq, &mut cov, &format!("{lp}mlp.experts.{e}.down"), i0, i1, 1, full_want);
					}
					let (s0, s1) = if owned {
						(0, shared_inter)
					} else {
						let sl = shared_inter / tp;
						(plan.rank * sl, (plan.rank + 1) * sl)
					};
					if owned && plan.rank != 0 {
						// shared expert lives only on rank 0
					} else {
						// The shared expert is read whole per loading rank and sliced in
						// RAM before quantization, so its replication degree is the
						// number of loading ranks.
						let want = if owned { 1 } else { tp };
						for name in ["gate_proj.weight", "up_proj.weight", "down_proj.weight"] {
							add_whole(fq, &mut cov, &format!("{lp}mlp.shared_expert.{name}"), want);
						}
						let _ = (s0, s1);
					}
				}
			}

			if let Some(ple) = geom.ple
				&& l == ple.layer
				&& ple.placement == PlePlacement::Vram
			{
				for sh in plan.ple_shard_start..plan.ple_shard_end {
					add_whole(
						fq,
						&mut cov,
						&format!("{lp}ple.ple_embedding.ngram_embedding.shard_{sh}.weight"),
						1,
					);
				}
			}
		}
	}
	cov.verify()
}

fn checkpoints() -> Vec<(&'static str, std::path::PathBuf)> {
	[
		("Qwen4-35B-A3B", "/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ"),
		("Qwen3.8-27B", "/home/mikekey/models/fitq-qwen38/Qwen3.8-27B-FITQ"),
	]
	.into_iter()
	.map(|(n, d)| (n, std::path::PathBuf::from(d)))
	.filter(|(_, d)| d.join("model.fitq").exists())
	.collect()
}

#[test]
fn checkpoints_shard_bytes_reassemble_into_whole_tensors() {
	let found = checkpoints();
	if found.is_empty() {
		eprintln!("no FITQ checkpoints present; skipping host shard ledger");
		return;
	}
	for (name, dir) in &found {
		for placement in [PlePlacement::Vram, PlePlacement::HostMapped] {
			let fq = Fitq::open(dir.join("model.fitq")).unwrap();
			let geom =
				QwenGeom::from_config_and_fitq(dir, &fq, placement).unwrap_or_else(|e| panic!("{name}: {e}"));
			for tp in 1..=3 {
				let bad = ledger_one_tp(&geom, &fq, tp);
				assert!(
					bad.is_empty(),
					"{name} {placement:?} tp={tp}: {} reassembly faults:\n  {}",
					bad.len(),
					bad.join("\n  ")
				);
			}
		}
	}
}

#[test]
fn checkpoints_expert_record_sets_partition_across_ranks() {
	for (name, dir) in checkpoints() {
		let fq = Fitq::open(dir.join("model.fitq")).unwrap();
		let geom = QwenGeom::from_config_and_fitq(&dir, &fq, PlePlacement::Vram)
			.unwrap_or_else(|e| panic!("{name}: {e}"));
		let FfnKind::Moe { n_experts, .. } = geom.ffn else { continue };
		let p = &geom.tensor_prefix;
		for &l in &[0, geom.n_layers - 1] {
			for tp in 1..=3 {
				let Some(ps) = plans(&geom, tp) else { continue };
				let mut seen = vec![0u32; n_experts];
				for plan in &ps {
					for e in plan.expert_start..plan.expert_end {
						let rec = format!("{p}layers.{l}.mlp.experts.{e}.gate_up");
						fq.get(&rec).unwrap_or_else(|err| panic!("{name} tp={tp}: {err}"));
						fq
							.get(&format!("{p}layers.{l}.mlp.experts.{e}.down"))
							.unwrap_or_else(|err| panic!("{name} tp={tp}: {err}"));
					}
					seen[plan.expert_start..plan.expert_end].iter_mut().for_each(|c| *c += 1);
				}
				let owned = ps[0].moe_mode == MoeShardMode::OwnedExperts;
				let want = if owned { 1 } else { tp as u32 };
				assert!(
					seen.iter().all(|&c| c == want),
					"{name} layer {l} tp={tp}: expert ownership {} (want {want}/rank-set)",
					if owned { "must cover every expert exactly once" } else { "must replicate every expert" }
				);
			}
		}
	}
}

#[test]
fn flash_next_tp3_plan_is_valid_without_a_checkpoint() {
	let geom = QwenGeom::from_config(&cfg_flash_next(), PlePlacement::Vram).unwrap();
	let ps = plans(&geom, 3).unwrap();
	let FfnKind::Moe { n_experts, .. } = geom.ffn else { panic!("flash must be MoE") };
	assert_eq!(
		ps.iter().map(|p| p.expert_end - p.expert_start).collect::<Vec<_>>(),
		vec![n_experts / 3 + 1, n_experts / 3 + 1, n_experts / 3],
		"(171,171,170)"
	);
	assert_eq!(ps.iter().map(|p| p.gdn_hk_local).collect::<Vec<_>>(), vec![6, 5, 5]);
	assert_eq!(ps.iter().map(|p| p.gdn_hv_local).collect::<Vec<_>>(), vec![18, 15, 15]);
	let vocab_blocks: Vec<_> = ps.iter().map(|p| (p.vocab_len() / 128, p.vocab_len() % 128)).collect();
	assert!(
		vocab_blocks.iter().all(|&(_, rem)| rem == 0),
		"vocab stays on the 128 grid: {vocab_blocks:?}"
	);
	let tail: Vec<_> = ps.iter().map(|p| p.vocab_end).collect();
	assert_eq!(tail.last(), Some(&geom.vocab));
}

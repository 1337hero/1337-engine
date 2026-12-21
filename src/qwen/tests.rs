use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::chat::ChatTemplate;
use crate::qwen::engine::*;
use crate::qwen::geom::{MoeShardMode, PlePlacement};
use crate::qwen::{
	HC_DIM, IDX_BUDGET, IDX_DIM, IDX_GROUP, N_LAYERS, VOCAB, is_parity_layer, is_qsa_layer,
};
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

	let mut eng = QwenEngine::load(dir, 512, 2, PlePlacement::Vram).unwrap();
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
		let mx = slice.iter().zip(v_step.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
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

	assert_eq!(step_am, *am_all.last().unwrap(), "top-1 mismatch between prefill and decode");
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
	let msgs =
		serde_json::json!([{"role": "user", "content": "Write a 3-line Python factorial function."}]);
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let ids = tmpl.encode(&tok, &msgs, None, &kw).unwrap();

	let mut eng = QwenEngine::load(dir, 512, 2, PlePlacement::Vram).unwrap();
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
	assert_eq!(spec, base, "DFlash2 speculative output must match B=1 greedy token-for-token");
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

/// Indexes a checkpoint map with a message naming the keys that did exist, so a
/// drift between the engine and oracle dump guards is readable.
fn dump<'a>(dumps: &'a BTreeMap<String, Vec<f32>>, key: &str) -> &'a [f32] {
	dumps.get(key).unwrap_or_else(|| {
		panic!("missing checkpoint {key:?}; emitted {:?}", dumps.keys().collect::<Vec<_>>())
	})
}

fn read_f32_le(path: &str) -> Vec<f32> {
	let b = std::fs::read(path).unwrap_or_else(|e| {
		panic!("read {path}: {e} — run `1337-engine qsa-oracle <model-dir> full 6000` first")
	});
	b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn read_i32_le(path: &str) -> Vec<i32> {
	let b = std::fs::read(path).unwrap_or_else(|e| {
		panic!("read {path}: {e} — run `1337-engine qsa-oracle <model-dir> full 6000` first")
	});
	b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect()
}

fn read_u16_le(path: &str) -> Vec<u16> {
	let b = std::fs::read(path).unwrap_or_else(|e| {
		panic!("read {path}: {e} — run `1337-engine qsa-oracle <model-dir> full 6000` first")
	});
	b.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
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
	(0..n).map(|i| ((i as u64) * 2654435761 + 12345) % 200000 + 100).map(|v| v as u32).collect()
}

#[test]
#[ignore = "requires 2x ROCm GPUs, Qwen4-35B-A3B-FITQ checkpoint, and /tmp/qsa_oracle dumps from `1337-engine qsa-oracle <model-dir> full 6000`"]
fn qwen4_qsa_indexer_oracle_match() {
	let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
	let meta: serde_json::Value =
		serde_json::from_str(&std::fs::read_to_string("/tmp/qsa_oracle/meta.json").unwrap()).unwrap();
	let ids: Vec<u32> =
		meta["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
	let n = ids.len();
	assert!(n > IDX_BUDGET, "oracle prompt must cross the indexer budget");

	let mut eng = QwenEngine::load(dir, n + 8, 2, PlePlacement::Vram).unwrap();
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
		let order_mm =
			sel[..nsel as usize].iter().zip(&orow[..nsel as usize]).filter(|(a, b)| a != b).count();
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
			.fold((0usize, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
			.0
	};
	let eng_top1 = argmax(eng_last);
	let oracle_top1 = argmax(&oracle_logits);
	eprintln!("qsa oracle: top1 eng={eng_top1} oracle={oracle_top1} final-logits cos={logits_cos:.7}");

	eprintln!("qsa oracle: selection mismatch layers={sel_mismatch_layers:?}");
	assert!(layer3.0, "selected group set differs from the oracle at QSA layer 3");
	assert!(layer3.2 > 0.999, "layer-3 idx_kc cosine vs oracle too low: {}", layer3.2);
	assert!(layer3.1 > 0.999, "layer-3 post-attn hidden cosine vs oracle too low: {}", layer3.1);
	assert!(min_kc_cos > 0.9, "idx_kc cosine vs oracle too low: {min_kc_cos}");
	assert!(min_hidden_cos > 0.85, "post-attn hidden cosine vs oracle too low: {min_hidden_cos}");
	assert_eq!(eng_top1, oracle_top1, "final argmax token differs from the oracle");
}

#[test]
#[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
fn qwen4_qsa_budget_boundary_parity() {
	let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
	let split = IDX_BUDGET - 6; // non-multiple of 4, starts before budget
	let step_n = 20usize; // crosses IDX_BUDGET mid-streaming
	let total = split + step_n;
	let ids = synthetic_ids(total);

	let mut eng = QwenEngine::load(dir, total + 16, 2, PlePlacement::Vram).unwrap();

	// Arm A: chunked prefill up to split, then one chunk covering the 20 tokens across budget.
	eng.prefill(&ids[..split]).unwrap();
	let mut dumps_a = BTreeMap::new();
	let (_, lg_a) = eng.forward_chunk(&ids[split..total], true, Some(&mut dumps_a)).unwrap();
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
	assert_eq!(sel_sorted, want, "arm A row 0 must select every complete group (nsel={nsel_a})");
	let kc_b = eng.qsa_idx_kc_debug(3, total / IDX_GROUP);

	let kc_a_f: Vec<f32> = kc_a.iter().map(|&h| half_to_f32(h)).collect();
	let kc_b_f: Vec<f32> = kc_b.iter().map(|&h| half_to_f32(h)).collect();
	let kc_cos = cos_sim(&kc_a_f, &kc_b_f);
	eprintln!("qsa boundary parity idx_kc cos={kc_cos:.7}");
	assert!(kc_cos > 0.99999, "boundary parity idx_kc cosine too low: {kc_cos}");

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
		let mx = va.iter().zip(vb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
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
		let c = cos_sim(&lg_a[r * VOCAB..(r + 1) * VOCAB], &lg_b[r * VOCAB..(r + 1) * VOCAB]);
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

	let mut eng = QwenEngine::load(dir, 5120, 2, PlePlacement::Vram).unwrap();

	// Part 1: verify_block + partial commit_verify(3) across a 4-token group boundary.
	eng.prefill(&ids[..cut]).unwrap();
	let (_, lg_a) = eng.forward_chunk(&ids[cut..cut + 8], true, None).unwrap();
	let kc_a = eng.qsa_idx_kc_debug(3, (cut + 8) / IDX_GROUP);

	eng.reset();
	eng.prefill(&ids[..cut]).unwrap();
	eng.verify_block(&ids[cut..cut + 8]).unwrap();
	eng.commit_verify(&ids[cut..cut + 8], 3);
	let (_, lg_b) = eng.forward_chunk(&ids[cut + 3..cut + 8], true, None).unwrap();
	let kc_b = eng.qsa_idx_kc_debug(3, (cut + 8) / IDX_GROUP);

	let g = cut / IDX_GROUP;
	let kc_a_g: Vec<f32> =
		kc_a[g * IDX_DIM..(g + 1) * IDX_DIM].iter().map(|&h| half_to_f32(h)).collect();
	let kc_b_g: Vec<f32> =
		kc_b[g * IDX_DIM..(g + 1) * IDX_DIM].iter().map(|&h| half_to_f32(h)).collect();
	let kc_cos = cos_sim(&kc_a_g, &kc_b_g);
	eprintln!("qsa verify-rollback group {g} idx_kc cos={kc_cos:.7}");
	assert!(kc_cos > 0.99999, "verify-rollback idx_kc group {g} corrupted: cos={kc_cos}");

	for r in 0..5 {
		let c = cos_sim(&lg_a[(r + 3) * VOCAB..(r + 4) * VOCAB], &lg_b[r * VOCAB..(r + 1) * VOCAB]);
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
	assert_eq!(spec, greedy, "DFlash2 spec_step diverged from greedy at pos=5000");
}

#[test]
#[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
fn qwen4_qsa_decode_latency_flat() {
	let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
	let max_ctx = 65536 + 512;
	let ids = synthetic_ids(max_ctx);
	let mut eng = QwenEngine::load(dir, max_ctx, 2, PlePlacement::Vram).unwrap();
	let mut tps_at = Vec::new();
	for &ctx in &[1024usize, 8192, 32768, 65536] {
		let have = eng.pos();
		if ctx > have {
			eng.prefill(&ids[have..ctx]).unwrap();
		}
		let t0 = Instant::now();
		let mut next = ids[ctx + 1];
		for _ in 0..32 {
			next = eng.forward_chunk(&[next], false, None).unwrap().0[0];
		}
		let tps = 32.0 / t0.elapsed().as_secs_f64();
		eprintln!("qsa latency ctx={ctx}: {tps:.1} tok/s");
		tps_at.push((ctx, tps));
	}
	let t8 = tps_at[1].1;
	let t64 = tps_at[3].1;
	assert!(
		t64 > t8 / 1.4,
		"decode throughput dropped too far past the budget: 8K={t8:.1} 64K={t64:.1} tok/s"
	);
}

#[test]
#[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
fn qwen4_owned_experts_matches_intra_expert_exact() {
	let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
	let tok = Tokenizer::from_qwen4_dir(dir).unwrap();
	let tmpl = ChatTemplate::qwen4();
	let msgs = serde_json::json!([{"role": "user", "content": "Explain why tensor parallelism requires an allreduce after row-parallel projections."}]);
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let ids = tmpl.encode(&tok, &msgs, None, &kw).unwrap();

	struct ModeOut {
		prefill: BTreeMap<String, Vec<f32>>,
		decode: BTreeMap<String, Vec<f32>>,
		logits: Vec<f32>,
	}
	let run_mode = |mode: MoeShardMode| -> ModeOut {
		let mut eng =
			QwenEngine::load_with_moe_override(dir, 512, 2, PlePlacement::HostMapped, Some(mode)).unwrap();
		let mut prefill = BTreeMap::new();
		let (_, logits) = eng.forward_chunk(&ids, true, Some(&mut prefill)).unwrap();
		eng.reset();
		let mut decode = BTreeMap::new();
		eng.forward_chunk(&ids[..1], false, Some(&mut decode)).unwrap();
		ModeOut { prefill, decode, logits }
	};

	let intra = run_mode(MoeShardMode::IntraExpert);
	let owned = run_mode(MoeShardMode::OwnedExperts);

	let max_diff = |a: &[f32], b: &[f32]| -> f32 {
		assert_eq!(a.len(), b.len(), "dump lengths differ");
		a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
	};

	let mut diffs: BTreeMap<(&str, String), f32> = BTreeMap::new();
	for (tag, a, b) in
		[("prefill", &intra.prefill, &owned.prefill), ("decode", &intra.decode, &owned.decode)]
	{
		assert_eq!(a.keys().collect::<Vec<_>>(), b.keys().collect::<Vec<_>>(), "{tag}: dump keys differ");
		let mut rows: Vec<(&String, f32)> =
			a.iter().map(|(key, va)| (key, max_diff(va, &b[key]))).collect();
		rows.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
		for (key, d) in rows {
			eprintln!("{tag} {key}: max_abs={d:.3e}");
			diffs.insert((tag, key.clone()), d);
		}
	}
	let diff = |tag: &str, key: &str| -> f32 {
		*diffs.get(&(tag, key.to_string())).unwrap_or_else(|| panic!("{tag} {key}: missing dump"))
	};

	// The two shard plans reduce the MoE in a different order, so their int8
	// quantizer inputs differ in the last bits. Up to the first rounding
	// boundary that is ~1e-7 (layer 0 agrees to 1.8e-7); once one element lands
	// a quantum apart, the residual stream amplifies it (~1.3x per layer, ~5.0
	// by layer 39) and the logits drift with it. The tight assertions therefore
	// sit on the states before the first flip, and the semantic one on the
	// greedy token.
	assert_eq!(diff("prefill", "embed"), 0.0, "embedding must be bit-identical");
	assert!(diff("prefill", "layer_0_after_attn") < 1e-6, "attention path must agree to FP precision");
	assert!(diff("prefill", "layer_0") < 1e-5, "routed + shared MoE must agree to FP precision");
	assert!(diff("decode", "layer_0") < 1e-5, "single-token MoE must agree to FP precision");

	let argmax = |v: &[f32]| -> usize {
		v.iter()
			.enumerate()
			.fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) })
			.0
	};
	let dot: f64 =
		intra.logits.iter().zip(&owned.logits).map(|(&x, &y)| (x as f64) * (y as f64)).sum();
	let na: f64 = intra.logits.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
	let nb: f64 = owned.logits.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
	let cos = dot / (na * nb);
	let li = argmax(&intra.logits);
	let lo = argmax(&owned.logits);
	eprintln!(
		"OwnedExperts vs IntraExpert: logits cos={cos:.6}, top1 {li} vs {lo}, max_abs={:.3e}",
		max_diff(&intra.logits, &owned.logits)
	);
	assert_eq!(li, lo, "greedy top-1 must not change with the MoE shard plan");
	assert!(cos > 0.99, "logits cosine too low: {cos}");
}

#[test]
#[ignore = "requires local Qwen3.8-27B-FITQ checkpoint on disk"]
fn qwen38_27b_validate_tp_plans() {
	use crate::{
		fitq::Fitq,
		qwen::geom::{PlePlacement, QwenGeom, ShardPlan},
	};

	let dir = Path::new("/home/mikekey/models/fitq-qwen38/Qwen3.8-27B-FITQ");
	let fq = Fitq::open(dir).expect("open Qwen3.8-27B-FITQ");
	let geom =
		QwenGeom::from_config_and_fitq(dir, &fq, PlePlacement::Vram).expect("parse Qwen3.8-27B geom");
	assert_eq!(geom.model_type, "qwen3_5_text");
	assert_eq!(geom.n_layers, 64);
	assert_eq!(geom.hidden, 5120);
	for tp in [1usize, 2, 3] {
		let plans: Vec<ShardPlan> = (0..tp)
			.map(|r| ShardPlan::new(&geom, tp, r))
			.collect::<Result<_, _>>()
			.unwrap_or_else(|e| panic!("Qwen3.8-27B ShardPlan(tp={tp}) failed: {e}"));
		geom
			.validate_tp(&fq, tp, &plans)
			.unwrap_or_else(|e| panic!("Qwen3.8-27B validate_tp(tp={tp}) failed: {e}"));
		assert_eq!(plans.len(), tp);
		eprintln!("Qwen3.8-27B validate_tp(tp={tp}): OK");
	}
}

#[test]
#[ignore = "requires ROCm GPUs and local Qwen3.8-27B-FITQ checkpoint on disk"]
fn qwen38_27b_gpu_vs_oracle_and_tp_parity() {
	use crate::{chat::ChatTemplate, hip, oracle, qwen::geom::PlePlacement, tokenizer::Tokenizer};

	let dir = Path::new("/home/mikekey/models/fitq-qwen38/Qwen3.8-27B-FITQ");
	let tok = Tokenizer::from_model_dir(dir).expect("load Qwen3.8 tokenizer");
	let tmpl = ChatTemplate::from_model_dir(dir).expect("load Qwen3.8 chat template");

	let raw_ids = tok.encode("The capital of France is", false);
	assert!(!raw_ids.is_empty());

	let oracle_out = oracle::forward_parity(dir, &raw_ids).expect("CPU oracle forward on Qwen3.8-27B");
	let oracle_dumps = oracle_out.checkpoints;
	let oracle_logits = oracle_out.logits;
	let oracle_best = oracle_out.top1;
	eprintln!(
		"Qwen3.8-27B CPU oracle: {} prompt tokens -> top1={oracle_best} {:?}",
		raw_ids.len(),
		tok.decode(&[oracle_best])
	);

	let cosine = |a: &[f32], b: &[f32]| -> f64 {
		assert_eq!(a.len(), b.len());
		let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
		let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
		let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
		dot / (na * nb)
	};
	let max_abs = |a: &[f32], b: &[f32]| -> f32 {
		a.iter().zip(b).map(|(&x, &y)| (x - y).abs()).fold(0.0f32, f32::max)
	};

	let n_dev = hip::init().min(3);
	assert!(n_dev >= 1, "need at least 1 ROCm GPU");

	let msgs = serde_json::json!([
					{"role": "user", "content": "What is the capital of France? Reply with one word."}
	]);
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let chat_ids = tmpl.encode(&tok, &msgs, None, &kw).expect("encode Qwen3.8 chat prompt");

	let mut tp1_chat_gen: Option<Vec<u32>> = None;

	for tp in 1..=n_dev {
		let mut eng = QwenEngine::load(dir, 512, tp, PlePlacement::Vram).expect("load Qwen3.8-27B");
		let mut gpu_dumps: BTreeMap<String, Vec<f32>> = BTreeMap::new();
		let (ids_out, gpu_logits) =
			eng.forward_chunk(&raw_ids, true, Some(&mut gpu_dumps)).expect("GPU prefill");
		let gpu_best = *ids_out.last().unwrap();

		eprintln!("=== Qwen3.8-27B GPU TP={tp} vs CPU oracle ===");
		let n_layers = eng.geom().n_layers;
		let mut keys: Vec<String> = vec!["embed".into(), "layer_0_after_attn".into()];
		keys
			.extend((0..n_layers).filter(|&l| is_parity_layer(l, n_layers)).map(|l| format!("layer_{l}")));
		keys.push("final_mix".into());
		for key in &keys {
			if let (Some(o), Some(g)) = (oracle_dumps.get(key), gpu_dumps.get(key)) {
				eprintln!("  {key:20} cos={:.6} max_abs={:.3e}", cosine(o, g), max_abs(o, g));
			}
		}
		let vocab = eng.geom().vocab;
		let gpu_last_logits = &gpu_logits[(raw_ids.len() - 1) * vocab..];
		let logits_cos = cosine(&oracle_logits, gpu_last_logits);
		let logits_max = max_abs(&oracle_logits, gpu_last_logits);
		eprintln!(
			"  {:20} cos={logits_cos:.6} max_abs={logits_max:.3e} top1 gpu={gpu_best} ({:?}) oracle={oracle_best} ({:?})",
			"logits",
			tok.decode(&[gpu_best]),
			tok.decode(&[oracle_best])
		);

		assert!(
			max_abs(dump(&oracle_dumps, "embed"), dump(&gpu_dumps, "embed")) < 1e-5,
			"TP={tp} embed mismatch"
		);
		assert!(
			cosine(dump(&oracle_dumps, "layer_0"), dump(&gpu_dumps, "layer_0")) > 0.9999,
			"TP={tp} layer_0 cosine too low"
		);
		assert!(logits_cos > 0.99, "TP={tp} logits cosine vs CPU oracle too low: {logits_cos}");
		assert_eq!(gpu_best, oracle_best, "TP={tp} greedy top-1 differs from CPU oracle");

		// Multi-step greedy decode via ChatML to exercise prefill + recurrent GDN + KV decode.
		eng.reset();
		let mut generated = Vec::new();
		let (first_out, _) = eng.forward_chunk(&chat_ids, false, None).expect("chat prefill");
		let mut next = *first_out.last().unwrap();
		let eos = eng.geom().eos_token_id;
		for _ in 0..16 {
			generated.push(next);
			if next == eos {
				break;
			}
			let (step_out, _) = eng.forward_chunk(&[next], false, None).expect("chat decode step");
			next = step_out[0];
		}
		let decoded = tok.decode(&generated);
		eprintln!("Qwen3.8-27B TP={tp} chat gen ({} toks): {:?}", generated.len(), decoded);
		assert!(decoded.contains("Paris"), "TP={tp} greedy answer did not contain Paris: {decoded:?}");
		if let Some(ref ref_gen) = tp1_chat_gen {
			assert_eq!(
				&generated, ref_gen,
				"TP={tp} greedy decode diverged from TP=1: {generated:?} vs {ref_gen:?}"
			);
		} else {
			tp1_chat_gen = Some(generated);
		}
	}
}

#[test]
#[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
fn qwen4_prefill_selective_lm_head_parity() {
	let model_dir = std::env::var("QWEN4_MODEL_DIR")
		.unwrap_or_else(|_| "/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ".into());
	let mut eng = QwenEngine::load(Path::new(&model_dir), MAX_BATCH + 64, 2, PlePlacement::Vram)
		.expect("load QwenEngine");
	let prompt = synthetic_ids(MAX_BATCH + 6);
	assert!(prompt.len() > MAX_BATCH);

	// Multi-chunk prefill: chunk 0 skips lm_head (HeadMode::None), chunk 1 scores only row b-1
	// into row 0 (HeadMode::LastRow).
	let prefill_tok = eng.prefill(&prompt).expect("selective prefill");
	let prefill_logits = eng.row_logits(0);

	// Reference: score every row of every chunk with HeadMode::AllRows.
	eng.reset();
	let (am0, _) = eng.forward_chunk(&prompt[..MAX_BATCH], false, None).expect("ref chunk 0");
	assert_eq!(am0.len(), MAX_BATCH);
	let (am1, all_logits) = eng.forward_chunk(&prompt[MAX_BATCH..], true, None).expect("ref chunk 1");
	let tail = prompt.len() - MAX_BATCH;
	let vocab = eng.geom().vocab;
	let ref_tok = am1[tail - 1];
	let ref_logits = &all_logits[(tail - 1) * vocab..tail * vocab];

	assert_eq!(prefill_tok, ref_tok, "selective prefill argmax mismatch");
	let max_diff =
		prefill_logits.iter().zip(ref_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
	assert!(max_diff <= 1e-3, "selective prefill logits diverged from AllRows: max_diff={max_diff}");
}

#[test]
#[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
fn qwen4_verify_b16_graph_parity() {
	let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
	let tok = Tokenizer::from_qwen4_dir(dir).unwrap();
	let tmpl = ChatTemplate::qwen4();
	let msgs = serde_json::json!([{"role": "user", "content": "Write a concise lock-free SPSC ring buffer in Rust."}]);
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let ids = tmpl.encode(&tok, &msgs, None, &kw).unwrap();

	let mut eng = QwenEngine::load(dir, 512, 2, PlePlacement::Vram).unwrap();
	let first = eng.prefill(&ids).unwrap();
	let mut seq = Vec::with_capacity(32);
	let mut cur = first;
	for _ in 0..32 {
		seq.push(cur);
		cur = eng.forward_chunk(&[cur], false, None).unwrap().0[0];
	}

	// Re-run via two N=16 graphed verify_block + commit_verify steps (capture + replay).
	eng.reset();
	let first2 = eng.prefill(&ids).unwrap();
	assert_eq!(first2, first);

	let block0 = &seq[0..16];
	let am0 = eng.verify_block(block0).unwrap();
	assert_eq!(&am0[..15], &seq[1..16], "N=16 verify block 0 mismatch");
	eng.commit_verify(block0, 16);

	let block1 = &seq[16..32];
	let am1 = eng.verify_block(block1).unwrap();
	assert_eq!(&am1[..15], &seq[17..32], "N=16 verify block 1 mismatch");
	assert_eq!(am1[15], cur, "N=16 verify block 1 final token mismatch");
	eng.commit_verify(block1, 16);

	// Measure N=16 graphed verify step time.
	let t0 = Instant::now();
	for _ in 0..10 {
		let _ = eng.verify_block(block1).unwrap();
	}
	let ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
	eprintln!("qwen4 N=16 graphed verify: {ms:.2} ms/step");
}

#[test]
#[ignore = "requires 2x ROCm GPUs and Qwen4-35B-A3B-FITQ checkpoint on disk"]
fn qwen4_gpu_sampling_parity_and_speed() {
	use crate::sampler::{Rng, SampleParams, sample};

	let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
	let tok = Tokenizer::from_qwen4_dir(dir).unwrap();
	let tmpl = ChatTemplate::qwen4();
	let msgs = serde_json::json!([{"role": "user", "content": "Explain how a ring buffer works in systems programming."}]);
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let ids = tmpl.encode(&tok, &msgs, None, &kw).unwrap();

	let mut eng = QwenEngine::load(dir, 512, 2, PlePlacement::Vram).unwrap();
	let first = eng.prefill(&ids).unwrap();
	let block = vec![first; 8];
	let _ = eng.verify_block(&block).unwrap();

	for params in [
		SampleParams { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.01, seed: 0 },
		SampleParams { temperature: 0.8, top_p: 0.95, top_k: 0, min_p: 0.0, seed: 0 },
	] {
		for row in 0..8 {
			let logits = eng.row_logits(row);
			for seed in 1..=5u64 {
				let mut r_cpu = Rng::new(seed);
				let mut r_gpu = Rng::new(seed);
				let exp = sample(&logits, &params, &mut r_cpu);
				let got = eng
					.sample_row_gpu(row, &params, &mut r_gpu)
					.expect("live LLM logits should stay bounded inside GPU top-K");
				assert_eq!(got, exp, "row={row} seed={seed} params={params:?}");
			}
		}
	}

	let p = SampleParams { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.01, seed: 0 };
	let mut rng = Rng::new(42);
	let t_cpu = Instant::now();
	for _ in 0..5 {
		for row in 0..8 {
			let logits = eng.row_logits(row);
			let _ = sample(&logits, &p, &mut rng);
		}
	}
	let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0 / 5.0;

	let t_gpu = Instant::now();
	for _ in 0..5 {
		for row in 0..8 {
			let _ = eng.sample_row_gpu(row, &p, &mut rng).unwrap();
		}
	}
	let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1000.0 / 5.0;
	eprintln!(
		"qwen4 8-row sampled verify overhead (top_k=40, top_p=0.9): CPU 1MB DtoH+sort={cpu_ms:.2} ms -> GPU={gpu_ms:.2} ms ({:.1}x faster)",
		cpu_ms / gpu_ms
	);
}

#[test]
#[ignore = "requires 2x ROCm GPUs and the Qwen3.8-27B-FITQ checkpoint"]
fn qwen38_27b_batch_decode_parity() {
	use crate::sched::{SampleTopK, ServeBackend, StepMode};
	let dir = std::path::PathBuf::from(
		std::env::var("QWEN38_MODEL_DIR")
			.unwrap_or_else(|_| "/home/mikekey/models/fitq/qwen/Qwen3.8-27B-FITQ".into()),
	);
	let tok = Tokenizer::from_model_dir(&dir).expect("tokenizer");
	let tmpl = ChatTemplate::from_model_dir(&dir).expect("chat template");
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let prompt = |text: &str| {
		let msgs = serde_json::json!([{"role": "user", "content": text}]);
		tmpl.encode(&tok, &msgs, None, &kw).expect("encode")
	};
	let prompts = [
		prompt("What is the capital of France? Answer in one word."),
		prompt("Name three prime numbers under twenty, separated by commas."),
	];
	// 12 steps crosses the 16-token KV page boundary at position 32 for both slots.
	const STEPS: usize = 12;

	let mut reference: Vec<Vec<u32>> = Vec::new();
	{
		let mut eng = QwenEngine::load(&dir, 1024, 2, PlePlacement::Vram).expect("load reference");
		for p in &prompts {
			eng.reset();
			let mut seq = vec![eng.prefill(p).expect("reference prefill")];
			for _ in 0..STEPS {
				let next = *seq.last().unwrap();
				let (am, _) = eng.forward_chunk(&[next], false, None).expect("reference decode");
				seq.push(am[0]);
			}
			reference.push(seq);
		}
	}

	// One slot of a 2-slot engine decoded alone: exercises the non-identity page table and
	// per-slot state without batching rows.
	{
		let mut eng =
			QwenEngine::load_with_slots(&dir, 1024, 2, PlePlacement::Vram, 2).expect("load 2-slot");
		for (i, p) in prompts.iter().enumerate() {
			ServeBackend::reset(&mut eng, 1);
			let out =
				eng.step(&[(1, p.as_slice(), StepMode::PrefillLast(SampleTopK::None))]).expect("slot prefill");
			let mut seq = vec![out[0].token];
			for _ in 0..STEPS {
				let t = *seq.last().unwrap();
				let out = eng.step(&[(1, &[t], StepMode::DecodeOne(SampleTopK::None))]).expect("slot decode");
				seq.push(out[0].token);
			}
			assert_eq!(
				&seq, &reference[i],
				"prompt {i} alone on slot 1 of a 2-slot engine diverged from the reference"
			);
		}
	}

	let mut eng =
		QwenEngine::load_with_slots(&dir, 1024, 2, PlePlacement::Vram, 2).expect("load 2-slot");
	let mut seqs: Vec<Vec<u32>> = Vec::new();
	for (slot, p) in prompts.iter().enumerate() {
		let out = eng
			.step(&[(slot, p.as_slice(), StepMode::PrefillLast(SampleTopK::None))])
			.expect("batched prefill");
		assert_eq!(out.len(), 1, "PrefillLast scores one row for slot {slot}");
		seqs.push(vec![out[0].token]);
	}
	for step in 0..STEPS {
		let inputs: Vec<[u32; 1]> = seqs.iter().map(|s| [*s.last().unwrap()]).collect();
		let groups: Vec<(usize, &[u32], StepMode)> = inputs
			.iter()
			.enumerate()
			.map(|(slot, t)| (slot, t.as_slice(), StepMode::DecodeOne(SampleTopK::None)))
			.collect();
		let out = eng.step(&groups).expect("batched decode");
		assert_eq!(out.len(), 2, "batched decode scores one row per slot");
		for (slot, row) in out.iter().enumerate() {
			seqs[slot].push(row.token);
		}
		eprintln!("batched step {step}: [{}] / [{}]", seqs[0][step + 1], seqs[1][step + 1]);
	}
	for slot in 0..2 {
		assert_eq!(
			seqs[slot], reference[slot],
			"slot {slot} batched decode diverged from the single-slot run: {:?} vs {:?}",
			seqs[slot], reference[slot]
		);
		eprintln!("slot {slot} ({} prompt tokens): {:?}", prompts[slot].len(), tok.decode(&seqs[slot]));
	}
}

#[test]
#[ignore = "requires 2x ROCm GPUs and the Qwen3.8-27B-FITQ checkpoint"]
fn qwen38_27b_long_context_pool_parity() {
	use crate::sched::{SampleTopK, ServeBackend, StepMode};
	let dir = std::path::PathBuf::from(
		std::env::var("QWEN38_MODEL_DIR")
			.unwrap_or_else(|_| "/home/mikekey/models/fitq/qwen/Qwen3.8-27B-FITQ".into()),
	);
	let ctx = 65536usize;
	let tokens = 32700usize;
	let ids = synthetic_ids(tokens);
	let mut eng =
		QwenEngine::load_with_slots(&dir, ctx, 2, PlePlacement::Vram, 2).expect("load 2-slot 64k");
	let t0 = Instant::now();
	let out0 = eng
		.step(&[(0, ids.as_slice(), StepMode::PrefillLast(SampleTopK::None))])
		.expect("prefill slot 0");
	let t_slot0 = t0.elapsed().as_secs_f64();
	let t1 = Instant::now();
	let out1 = eng
		.step(&[(1, ids.as_slice(), StepMode::PrefillLast(SampleTopK::None))])
		.expect("prefill slot 1");
	let t_slot1 = t1.elapsed().as_secs_f64();
	eprintln!(
		"prefill {tokens} tokens: slot0 {t_slot0:.2}s ({:.0} tok/s), slot1 {t_slot1:.2}s ({:.0} tok/s)",
		tokens as f64 / t_slot0,
		tokens as f64 / t_slot1
	);
	let mut toks = [out0[0].token, out1[0].token];
	assert_eq!(toks[0], toks[1], "identical prompts on separate slots disagree");
	let mut steps = Vec::new();
	for step in 0..8 {
		let t = Instant::now();
		let out = eng
			.step(&[
				(0, &[toks[0]], StepMode::DecodeOne(SampleTopK::None)),
				(1, &[toks[1]], StepMode::DecodeOne(SampleTopK::None)),
			])
			.expect("batched decode at depth");
		let ms = t.elapsed().as_secs_f64() * 1e3;
		assert_eq!(out.len(), 2);
		assert_eq!(
			out[0].token, out[1].token,
			"slots diverged at depth step {step}: {} vs {}",
			out[0].token, out[1].token
		);
		toks = [out[0].token, out[1].token];
		steps.push(ms);
		eprintln!("depth decode step {step}: {ms:.1} ms token {}", toks[0]);
	}
	steps.sort_by(f64::total_cmp);
	eprintln!(
		"pool 2 x 32708 = 65416 of {ctx} tokens; decode median {:.1} ms/step",
		steps[steps.len() / 2]
	);
}

#[test]
#[ignore = "requires 2x ROCm GPUs and the Qwen4-35B-A3B-FITQ checkpoint"]
fn qwen4_35b_multi_slot_parity() {
	use crate::sched::{SampleTopK, ServeBackend, StepMode};
	let dir = std::path::PathBuf::from(
		std::env::var("QWEN4_MODEL_DIR")
			.unwrap_or_else(|_| "/home/mikekey/models/fitq/qwen/Qwen4-35B-A3B-FITQ".into()),
	);
	let tok = Tokenizer::from_model_dir(&dir).expect("tokenizer");
	let tmpl = ChatTemplate::from_model_dir(&dir).expect("chat template");
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let prompt = |text: &str| {
		let msgs = serde_json::json!([{"role": "user", "content": text}]);
		tmpl.encode(&tok, &msgs, None, &kw).expect("encode")
	};
	let short = [
		prompt("What is the capital of France? Answer in one word."),
		prompt("Name three prime numbers under twenty, separated by commas."),
	];
	// Above the 2048-token QSA budget, so prefill and decode both take the sparse indexer path.
	let long = synthetic_ids(2100);
	const STEPS: usize = 8;
	const CTX: usize = 8192;

	// One 35B engine per card fills ~half of each card, so the reference is dropped before the
	// two-slot engine loads.
	let (ref_short, ref_long) = {
		let mut ref_eng = QwenEngine::load(&dir, CTX, 2, PlePlacement::Vram).expect("load reference");
		let reference = |eng: &mut QwenEngine, p: &[u32]| -> Vec<u32> {
			eng.reset();
			let mut seq = vec![eng.prefill(p).expect("reference prefill")];
			for _ in 0..STEPS {
				let next = *seq.last().unwrap();
				let (am, _) = eng.forward_chunk(&[next], false, None).expect("reference decode");
				seq.push(am[0]);
			}
			seq
		};
		let r_short: Vec<Vec<u32>> = short.iter().map(|p| reference(&mut ref_eng, p)).collect();
		let r_long = reference(&mut ref_eng, &long);
		(r_short, r_long)
	};

	let mut eng =
		QwenEngine::load_with_slots(&dir, CTX, 2, PlePlacement::Vram, 2).expect("load 2-slot");
	let decode_batched = |eng: &mut QwenEngine, seeds: &[u32]| -> Vec<Vec<u32>> {
		let mut seqs: Vec<Vec<u32>> = seeds.iter().map(|&t| vec![t]).collect();
		for _ in 0..STEPS {
			let inputs: Vec<[u32; 1]> = seqs.iter().map(|s| [*s.last().unwrap()]).collect();
			let groups: Vec<(usize, &[u32], StepMode)> = inputs
				.iter()
				.enumerate()
				.map(|(slot, t)| (slot, t.as_slice(), StepMode::DecodeOne(SampleTopK::None)))
				.collect();
			let out = eng.step(&groups).expect("batched decode");
			assert_eq!(out.len(), 2);
			for (slot, row) in out.iter().enumerate() {
				seqs[slot].push(row.token);
			}
		}
		seqs
	};

	// Short chat prompts, one per slot, decoded together.
	for slot in 0..2 {
		ServeBackend::reset(&mut eng, slot);
	}
	let mut seeds = Vec::new();
	for (slot, p) in short.iter().enumerate() {
		let out = eng
			.step(&[(slot, p.as_slice(), StepMode::PrefillLast(SampleTopK::None))])
			.expect("short prefill");
		seeds.push(out[0].token);
	}
	let got = decode_batched(&mut eng, &seeds);
	for (slot, (got, want)) in got.iter().zip(&ref_short).enumerate() {
		assert_eq!(got, want, "slot {slot} short-prompt batched decode diverged: {got:?} vs {want:?}");
	}

	// Same 2100-token prompt on both slots: slot 0 keeps the identity page map, slot 1 a paged
	// one, and both carry their own PLE and QSA-indexer state.
	for slot in 0..2 {
		ServeBackend::reset(&mut eng, slot);
	}
	let mut seeds = Vec::new();
	for slot in 0..2 {
		let out = eng
			.step(&[(slot, long.as_slice(), StepMode::PrefillLast(SampleTopK::None))])
			.expect("long prefill");
		seeds.push(out[0].token);
	}
	let got = decode_batched(&mut eng, &seeds);
	for (slot, got) in got.iter().enumerate() {
		assert_eq!(
			got, &ref_long,
			"slot {slot} QSA-sparse decode diverged from the single-slot reference"
		);
	}
	eprintln!(
		"35B multi-slot parity ok: short chat prompts + {} token sparse-indexer prompt, {STEPS} batched steps",
		long.len()
	);
}

/// Greedy sequences and per-step logits from a single-slot engine: `seqs[slot]` holds the prefill
/// token plus `steps` decode tokens, `logits[slot][k]` is the distribution that predicts
/// `seqs[slot][k + 1]` (i.e. the logits after feeding `seqs[slot][k]`). Its own engine loads and
/// drops inside this call so two models never share a card.
fn greedy_reference(
	dir: &Path, prompts: &[Vec<u32>], steps: usize, ctx: usize,
) -> (Vec<Vec<u32>>, Vec<Vec<Vec<f32>>>) {
	let mut eng = QwenEngine::load(dir, ctx, 2, PlePlacement::Vram).expect("load reference");
	let vocab = eng.geom().vocab;
	let mut seqs = Vec::with_capacity(prompts.len());
	let mut logits = Vec::with_capacity(prompts.len());
	for p in prompts {
		eng.reset();
		let mut seq = vec![eng.prefill(p).expect("reference prefill")];
		let mut per_step = Vec::with_capacity(steps);
		for _ in 0..steps {
			let next = *seq.last().unwrap();
			let (am, lg) = eng.forward_chunk(&[next], true, None).expect("reference decode");
			assert!(lg.len() >= vocab);
			per_step.push(lg[..vocab].to_vec());
			seq.push(am[0]);
		}
		seqs.push(seq);
		logits.push(per_step);
	}
	(seqs, logits)
}

fn logit_agreement(a: &[f32], b: &[f32]) -> (f64, f32) {
	let mut dot = 0.0f64;
	let (mut na, mut nb) = (0.0f64, 0.0f64);
	let mut max_abs = 0.0f32;
	for (&x, &y) in a.iter().zip(b) {
		dot += x as f64 * y as f64;
		na += (x as f64) * (x as f64);
		nb += (y as f64) * (y as f64);
		let d = (x - y).abs();
		if d > max_abs {
			max_abs = d;
		}
	}
	(dot / (na.sqrt() * nb.sqrt() + 1e-12), max_abs)
}

/// Drive `n_slots` sequences through multi-slot verify forwards until each reaches
/// `1 + steps` tokens. With `oracle` drafts, every slot drafts the reference continuation
/// (all rows accepted); without, every slot drafts decoys (anchor-only acceptance). Both passes
/// keep all slots active at the same 64-row shape every round, so their committed sequences must
/// be bit-identical. Each verify round also checks its row-0 logits against the single-slot
/// reference at the same position.
fn multi_slot_verify_pass(
	eng: &mut QwenEngine, prompts: &[Vec<u32>], steps: usize,
	reference: &(Vec<Vec<u32>>, Vec<Vec<Vec<f32>>>), oracle: bool, check_sample: bool,
) -> (Vec<Vec<u32>>, Vec<Vec<Vec<f32>>>) {
	use crate::sampler::{Rng, SampleParams};
	use crate::sched::{SampleTopK, ServeBackend, StepMode};
	let (ref_seqs, ref_logits) = reference;
	let n_slots = prompts.len();
	let target = 1 + steps;
	let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(n_slots);
	for slot in 0..n_slots {
		ServeBackend::reset(eng, slot);
	}
	for (slot, p) in prompts.iter().enumerate() {
		let out =
			eng.step(&[(slot, p.as_slice(), StepMode::PrefillLast(SampleTopK::None))]).expect("prefill");
		assert_eq!(out.len(), 1);
		assert_eq!(out[0].token, ref_seqs[slot][0], "slot {slot} prefill token diverged");
		seqs.push(vec![out[0].token]);
	}
	let mut rng = Rng::new(7);
	let params = SampleParams { temperature: 0.7, top_k: 20, top_p: 0.95, min_p: 0.0, seed: 7 };
	let mut round = 0usize;
	let (mut worst_cos, mut worst_abs) = (1.0f64, 0.0f32);
	let mut step_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n_slots];
	let mut verify_s = 0.0f64;
	while seqs.iter().any(|s| s.len() < target) {
		round += 1;
		assert!(round < 64, "verify rounds did not converge");
		let mut blocks: Vec<Vec<u32>> = Vec::with_capacity(n_slots);
		let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(n_slots);
		for slot in 0..n_slots {
			let have = seqs[slot].len();
			let mut block = vec![*seqs[slot].last().unwrap()];
			let mut d = Vec::with_capacity(7);
			for j in 0..7usize {
				let token = if oracle && have + j < ref_seqs[slot].len() {
					ref_seqs[slot][have + j]
				} else {
					150 + (slot * 16 + j) as u32
				};
				d.push(token);
				block.push(token);
			}
			blocks.push(block);
			drafts.push(d);
		}
		let sample_k = if round == 1 { SampleTopK::Top32 } else { SampleTopK::None };
		let groups: Vec<(usize, &[u32], StepMode)> = blocks
			.iter()
			.enumerate()
			.map(|(slot, b)| (slot, b.as_slice(), StepMode::VerifyAll(sample_k)))
			.collect();
		let t_step = std::time::Instant::now();
		let out = eng.step(&groups).expect("batched verify");
		verify_s += t_step.elapsed().as_secs_f64();
		assert_eq!(out.len(), n_slots * 8, "one argmax row per verify row");
		if check_sample && round == 1 {
			// Up to 64 rows with Top32: the cached top-K row read must succeed.
			assert!(eng.sample_row(out.len() - 1, &params, &mut rng).is_some());
		}
		for slot in 0..n_slots {
			let have = seqs[slot].len();
			if have >= target {
				continue;
			}
			// Row 0 of this block sees the committed state plus the anchor token, i.e. the same
			// context the single-slot reference decoded at step `have - 1`.
			let got = eng.logits(slot * 8);
			// Once a near-tie has steered the sequence off the reference path the two contexts
			// differ, so only compare logits while the prefix still matches.
			if seqs[slot][..have] == ref_seqs[slot][..have] {
				let want = &ref_logits[slot][have - 1];
				let (cos, max_abs) = logit_agreement(&got, want);
				worst_cos = worst_cos.min(cos);
				worst_abs = worst_abs.max(max_abs);
				// The first step (right after prefill) is the real state check; later positions
				// sit in a degenerate loop where cross-shape routing noise flattens the cosine,
				// and the exact bound is carried by the same-shape checks in the caller.
				if have == 1 {
					assert!(
						cos > 0.99 && max_abs < 1.5,
						"slot {slot} step 1: verify logits diverge from single-slot decode: cos {cos:.6}, max_abs {max_abs:.4}"
					);
				}
			}
			step_logits[slot].push(got);
			let rows = &out[slot * 8..(slot + 1) * 8];
			let d = &drafts[slot];
			let mut toks = Vec::new();
			let mut used = 0usize;
			for j in 0..8 {
				let t = rows[j].token;
				toks.push(t);
				used += 1;
				if j >= d.len() || d[j] != t {
					break;
				}
			}
			ServeBackend::accept(eng, slot, used);
			seqs[slot].extend(toks);
		}
	}
	if check_sample {
		eprintln!(
			"verify vs single-slot decode (cross-shape): worst cosine {worst_cos:.7}, worst max_abs {worst_abs:.4}"
		);
	}
	eprintln!(
		"{} verify: {round} steps at b={} rows, {:.1} ms/step",
		if oracle { "oracle" } else { "decoy" },
		n_slots * 8,
		verify_s * 1e3 / round as f64
	);
	(seqs, step_logits)
}

fn multi_slot_verify_drive(
	dir: &Path, prompts: &[Vec<u32>], reference: &(Vec<Vec<u32>>, Vec<Vec<Vec<f32>>>), steps: usize,
	ctx: usize,
) {
	let n_slots = prompts.len();
	let mut eng =
		QwenEngine::load_with_slots(dir, ctx, 2, PlePlacement::Vram, n_slots).expect("load multi-slot");
	let (oracle, oracle_logits) =
		multi_slot_verify_pass(&mut eng, prompts, steps, reference, true, true);
	let (decoy, decoy_logits) =
		multi_slot_verify_pass(&mut eng, prompts, steps, reference, false, false);
	// Rotate the prompts across slots at the same 64-row shape: each sequence must come out
	// identical wherever it sits (per-slot state, page map, PLE and indexer isolation).
	let rotate: Vec<usize> = (1..n_slots).chain(0..1).collect();
	let prompts_rot: Vec<Vec<u32>> = rotate.iter().map(|&i| prompts[i].clone()).collect();
	let ref_rot = (
		rotate.iter().map(|&i| reference.0[i].clone()).collect(),
		rotate.iter().map(|&i| reference.1[i].clone()).collect(),
	);
	let (rotated, _) = multi_slot_verify_pass(&mut eng, &prompts_rot, steps, &ref_rot, true, false);
	let target = 1 + steps;
	// Both passes ran the first round at the same position and 64-row shape (they start from the
	// same prefilled state); their row-0 logits must agree far tighter than the cross-shape bound.
	let mut worst_same = (1.0f64, 0.0f32);
	for slot in 0..n_slots {
		let (cos, max_abs) = logit_agreement(&oracle_logits[slot][0], &decoy_logits[slot][0]);
		worst_same = (worst_same.0.min(cos), worst_same.1.max(max_abs));
	}
	assert!(
		worst_same.0 > 0.99999 && worst_same.1 < 1e-2,
		"oracle vs decoy row-0 logits: cosine {:.8} max_abs {:.5}",
		worst_same.0,
		worst_same.1
	);
	eprintln!(
		"oracle vs decoy same-shape row-0 logits: worst cosine {:.8}, worst max_abs {:.5}",
		worst_same.0, worst_same.1
	);
	for slot in 0..n_slots {
		// Same 64-row shape every round: full acceptance and anchor-only acceptance must land on
		// identical committed sequences (lossless rollback, per-slot snapshots and commit).
		assert_eq!(
			&oracle[slot][..target],
			&decoy[slot][..target],
			"slot {slot}: oracle-draft and decoy-draft verify passes diverged"
		);
	}
	for (pos, &orig) in rotate.iter().enumerate() {
		assert_eq!(
			&rotated[pos][..target],
			&oracle[orig][..target],
			"prompt {orig} diverged when moved from slot {orig} to slot {pos}"
		);
	}
	eprintln!(
		"multi-slot verify parity ok: {n_slots} slots x {target} tokens; oracle == decoy == rotated, logits match single-slot decode"
	);
}

#[test]
#[ignore = "requires 2x ROCm GPUs and the Qwen4-35B-A3B-FITQ checkpoint"]
fn qwen4_35b_multi_slot_verify_parity() {
	let dir = std::path::PathBuf::from(
		std::env::var("QWEN4_MODEL_DIR")
			.unwrap_or_else(|_| "/home/mikekey/models/fitq/qwen/Qwen4-35B-A3B-FITQ".into()),
	);
	let tok = Tokenizer::from_model_dir(&dir).expect("tokenizer");
	let tmpl = ChatTemplate::from_model_dir(&dir).expect("chat template");
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let prompt = |text: &str| {
		let msgs = serde_json::json!([{"role": "user", "content": text}]);
		tmpl.encode(&tok, &msgs, None, &kw).expect("encode")
	};
	// Slot 0 crosses the 2048-token QSA budget so verify takes the sparse indexer path; the
	// other seven slots stay short. Together they exercise the 64-row (8 slot x 8 row) verify.
	let mut prompts = vec![prompt(&"The quick brown fox jumps over the lazy dog. ".repeat(240))];
	for slot in 1..8usize {
		prompts.push(if slot % 2 == 1 {
			prompt("What is the capital of France? Answer in one word.")
		} else {
			prompt("Name three prime numbers under twenty, separated by commas.")
		});
	}
	let steps = 16;
	const CTX: usize = 4096;
	assert!(prompts[0].len() > 2048, "slot 0 prompt should exceed the QSA budget");
	let reference = greedy_reference(&dir, &prompts, steps, CTX);
	multi_slot_verify_drive(&dir, &prompts, &reference, steps, CTX);
}

#[test]
#[ignore = "requires 2x ROCm GPUs and the Qwen3.8-27B-FITQ checkpoint"]
fn qwen38_27b_multi_slot_verify_parity() {
	let dir = std::path::PathBuf::from(
		std::env::var("QWEN38_MODEL_DIR")
			.unwrap_or_else(|_| "/home/mikekey/models/fitq/qwen/Qwen3.8-27B-FITQ".into()),
	);
	let tok = Tokenizer::from_model_dir(&dir).expect("tokenizer");
	let tmpl = ChatTemplate::from_model_dir(&dir).expect("chat template");
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let prompt = |text: &str| {
		let msgs = serde_json::json!([{"role": "user", "content": text}]);
		tmpl.encode(&tok, &msgs, None, &kw).expect("encode")
	};
	// 8 slots x 8 rows = the full 64-row verify forward.
	let prompts: Vec<Vec<u32>> = (0..8usize)
		.map(|slot| {
			prompt(if slot % 2 == 0 {
				"What is the capital of France? Answer in one word."
			} else {
				"Name three prime numbers under twenty, separated by commas."
			})
		})
		.collect();
	let steps = 16;
	const CTX: usize = 4096;
	let reference = greedy_reference(&dir, &prompts, steps, CTX);
	multi_slot_verify_drive(&dir, &prompts, &reference, steps, CTX);
}

#[test]
#[ignore = "requires 2x ROCm GPUs and the Qwen4-35B-A3B-FITQ target and DFlash2 drafter on disk"]
fn qwen4_35b_multi_slot_dflash_parity() {
	use crate::sched::{SampleTopK, ServeBackend, StepMode};
	// Eight-slot batched drafting: per-slot context rings, batched draft kernels and the
	// per-slot top-16 seam must give slot-isolated drafts (permutation-exact at the same batch
	// shape) that agree with the single-slot drafter up to cross-shape numeric ties, and the
	// 64-row verify forward must score each slot's block against the single-slot target.
	let dir = std::path::PathBuf::from(
		std::env::var("QWEN4_MODEL_DIR")
			.unwrap_or_else(|_| "/home/mikekey/models/fitq/qwen/Qwen4-35B-A3B-FITQ".into()),
	);
	let drafter_dir = std::path::PathBuf::from(
		std::env::var("DFLASH_DIR")
			.unwrap_or_else(|_| "/home/mikekey/models/fitq/qwen/Qwen4-35B-A3B-DFlash2-FITQ-t6".into()),
	);
	let tok = Tokenizer::from_model_dir(&dir).expect("tokenizer");
	let tmpl = ChatTemplate::from_model_dir(&dir).expect("chat template");
	let mut kw = serde_json::Map::new();
	kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
	let prompt = |text: &str| {
		let msgs = serde_json::json!([{"role": "user", "content": text}]);
		tmpl.encode(&tok, &msgs, None, &kw).expect("encode")
	};
	let prompts: Vec<Vec<u32>> = (0..8usize)
		.map(|i| {
			if i % 2 == 0 {
				prompt(&format!("What is the capital of France? Answer in one word. ({i})"))
			} else {
				prompt(&format!("Name {i} prime numbers under twenty, separated by commas."))
			}
		})
		.collect();
	let n_slots = prompts.len();
	let n = 7;

	// Single-slot reference: each prompt alone, drafts and next token from slot 0.
	let (anchors, next_tokens, ref_drafts) = {
		let mut eng = QwenEngine::load(&dir, 4096, 2, PlePlacement::Vram).expect("load reference");
		eng.load_drafter(&drafter_dir).expect("load drafter");
		let mut anchors = Vec::new();
		let mut nexts = Vec::new();
		let mut drafts = Vec::new();
		for p in &prompts {
			eng.reset();
			let anchor = eng.prefill(p).expect("reference prefill");
			let d = eng.draft_tokens(anchor, n);
			assert_eq!(d.len(), n);
			let next = eng.forward_chunk(&[anchor], false, None).expect("reference decode").0[0];
			anchors.push(anchor);
			nexts.push(next);
			drafts.push(d);
		}
		(anchors, nexts, drafts)
	};

	let mut eng =
		QwenEngine::load_with_slots(&dir, 4096, 2, PlePlacement::Vram, n_slots).expect("load 8-slot");
	eng.load_drafter(&drafter_dir).expect("load drafter");
	let prefill_all = |eng: &mut QwenEngine, ps: &[Vec<u32>]| -> Vec<u32> {
		let mut got = Vec::new();
		for (slot, p) in ps.iter().enumerate() {
			ServeBackend::reset(eng, slot);
			ServeBackend::prefill_len(eng, p.len());
			let out =
				eng.step(&[(slot, p.as_slice(), StepMode::PrefillLast(SampleTopK::None))]).expect("prefill");
			got.push(out[0].token);
		}
		got
	};
	let got_anchors = prefill_all(&mut eng, &prompts);
	assert_eq!(got_anchors, anchors, "prefill tokens must match the single-slot reference");
	let pos_rows: Vec<(usize, u32)> = got_anchors.iter().enumerate().map(|(s, &a)| (s, a)).collect();
	let got = eng.draft_tokens_slots(&pos_rows, n);
	assert_eq!(got.len(), n_slots, "one draft list per requested slot");
	let got2 = eng.draft_tokens_slots(&pos_rows, n);
	assert_eq!(got2, got, "second batched pass must be deterministic");

	// Per-slot agreement with the single-slot drafter for the distinct prompts.
	let per_slot: Vec<usize> =
		(0..n_slots).map(|s| got[s].iter().zip(&ref_drafts[s]).filter(|(a, b)| a == b).count()).collect();
	eprintln!("per-slot agreement vs single-slot drafter: {per_slot:?}");

	// Same prompt on every slot at the same 8-slot shape: every slot must draft identically
	// (per-slot rings, meta and top-16 seam are isolated and position-parallel).
	let same: Vec<Vec<u32>> = (0..n_slots).map(|_| prompts[0].clone()).collect();
	let anchors_same = prefill_all(&mut eng, &same);
	let pos_same: Vec<(usize, u32)> = anchors_same.iter().enumerate().map(|(s, &a)| (s, a)).collect();
	let got_same = eng.draft_tokens_slots(&pos_same, n);
	for slot in 0..n_slots {
		assert_eq!(
			got_same[slot], got_same[0],
			"slot {slot} drafted {:?} while slot 0 drafted {:?} for the same prompt",
			got_same[slot], got_same[0]
		);
	}
	eprintln!(
		"same-prompt drafts across 8 slots: {:?} (single-slot ref {:?})",
		got_same[0], ref_drafts[0]
	);
	assert_eq!(
		got_same[0], ref_drafts[0],
		"same-prompt batched drafts must match the single-slot drafter"
	);

	// Fresh prefills and a 64-row verify over all 8 slots: row 0 of each block scores the anchor
	// against the single-slot target's greedy next token, and report draft acceptance.
	let got_anchors = prefill_all(&mut eng, &prompts);
	let pos_rows: Vec<(usize, u32)> = got_anchors.iter().enumerate().map(|(s, &a)| (s, a)).collect();
	let got = eng.draft_tokens_slots(&pos_rows, n);
	let blocks: Vec<Vec<u32>> = (0..n_slots)
		.map(|s| std::iter::once(got_anchors[s]).chain(got[s].iter().copied()).collect())
		.collect();
	let groups: Vec<(usize, &[u32], StepMode)> = blocks
		.iter()
		.enumerate()
		.map(|(s, b)| (s, b.as_slice(), StepMode::VerifyAll(SampleTopK::None)))
		.collect();
	let out = eng.step(&groups).expect("batched verify");
	assert_eq!(out.len(), n_slots * 8);
	let total = n_slots * n;
	let mut accepted = 0usize;
	for slot in 0..n_slots {
		let rows = &out[slot * 8..(slot + 1) * 8];
		assert_eq!(
			rows[0].token, next_tokens[slot],
			"slot {slot} verify row 0 diverged from the single-slot target"
		);
		for j in 0..n {
			if rows[j].token == got[slot][j] {
				accepted += 1;
			}
		}
		ServeBackend::accept(&mut eng, slot, 1);
	}
	eprintln!(
		"35B multi-slot DFlash2 parity ok: {n_slots} slots x {n} drafts, {accepted}/{total} drafted rows accepted by the target"
	);
	assert!(accepted > 0, "no drafted token survived the target verify");
}

/// Bit-for-bit equality of two logit rows, reporting the drift when they differ.
fn assert_bit_identical(a: &[f32], b: &[f32], what: &str) {
	assert_eq!(a.len(), b.len(), "{what}: lengths differ ({} vs {})", a.len(), b.len());
	let max_abs = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
	let differing = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
	assert!(
		differing == 0,
		"{what}: {differing} of {} elements differ, max_abs {max_abs:.3e}",
		a.len()
	);
}

/// A snapshot taken at a position must restore the slot's decode state exactly: the greedy
/// tokens, the row logits and the committed QSA indexer groups must be bit-identical to the run
/// that never moved, and so must the drafter's drafts, which are the only observable of the
/// restored context rings. Two cuts past the 2048-token QSA budget (so the sparse indexer path
/// runs) cover the whole-page restore (4992) and the partial 16-token page plus partial 4-token
/// indexer group one (5021).
#[test]
#[ignore = "requires 2x ROCm GPUs, Qwen4-35B-A3B-FITQ and DFlash2-FITQ-t6 checkpoints on disk"]
fn qwen4_snapshot_restore_is_lossless() {
	use crate::qwen::forward::HeadMode;
	use crate::sched::{SampleTopK, ServeBackend, StepMode};

	let dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
	let dr_dir = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6");
	let ids = synthetic_ids(5124);
	let mut eng =
		QwenEngine::load_with_slots(dir, 5120, 2, PlePlacement::Vram, 2).expect("load multi-slot");
	let head = HeadMode::AllRows { want_logits: true, sample_k: SampleTopK::None };

	let round = |eng: &mut QwenEngine, cut: usize| {
		// Reference: prefill the prefix and continue 8 tokens in place.
		ServeBackend::reset(eng, 0);
		eng.step(&[(0, &ids[..cut], StepMode::PrefillOnly)]).expect("reference prefix prefill");
		let (ref_am, ref_lg) =
			eng.forward_chunk_slot(0, &ids[cut..cut + 8], head, None).expect("reference continuation");
		let ref_kc = eng.qsa_idx_kc_debug(3, (cut + 8) / IDX_GROUP);

		// Snapshot at `cut`, run the continuation (moving the slot past it), restore, repeat.
		ServeBackend::reset(eng, 0);
		eng.step(&[(0, &ids[..cut], StepMode::PrefillOnly)]).expect("snapshot prefix prefill");
		let id = eng.snapshot_slot(0, cut).expect("snapshot pool entry");
		eng.forward_chunk_slot(0, &ids[cut..cut + 8], head, None).expect("continuation to discard");
		assert!(eng.restore_snapshot(0, id), "restore must find a KV page for the tail page");
		assert_eq!(eng.pos(), cut, "restore must rewind the slot position");
		let (got_am, got_lg) =
			eng.forward_chunk_slot(0, &ids[cut..cut + 8], head, None).expect("restored continuation");
		let got_kc = eng.qsa_idx_kc_debug(3, (cut + 8) / IDX_GROUP);
		eng.release_snapshot(id);

		assert_eq!(got_am, ref_am, "cut {cut}: greedy tokens diverged after restore");
		assert_bit_identical(&got_lg, &ref_lg, &format!("cut {cut}: row logits"));
		assert_eq!(got_kc, ref_kc, "cut {cut}: committed QSA indexer groups diverged after restore");
		eprintln!("snapshot restore at cut {cut}: tokens, row logits and idx_kc bit-identical");
	};
	// 4992 = 312 whole 16-token pages = 1248 whole 4-token indexer groups.
	round(&mut eng, 4992);
	// 5021 has 5 rows in the partial KV page and 1 row in a partial indexer group.
	round(&mut eng, 5021);

	// Drafter context rings: drafts after a restore must match the drafts at the cut.
	eng.load_drafter(dr_dir).expect("load drafter");
	let cut = 5021;
	let anchor = ids[cut - 1];
	ServeBackend::reset(&mut eng, 0);
	eng.step(&[(0, &ids[..cut], StepMode::PrefillOnly)]).expect("prefix prefill");
	let want = eng.draft_tokens_slots(&[(0, anchor)], 7);
	let id = eng.snapshot_slot(0, cut).expect("snapshot pool entry with rings");
	eng.forward_chunk_slot(0, &ids[cut..cut + 8], head, None).expect("continuation to discard");
	// Store the continuation's taps into the moved-on rings, then restore the snapshot.
	let _ = eng.draft_tokens_slots(&[(0, anchor)], 7);
	assert!(eng.restore_snapshot(0, id), "restore must find a KV page for the tail page");
	let got = eng.draft_tokens_slots(&[(0, anchor)], 7);
	eng.release_snapshot(id);
	assert_eq!(got, want, "drafter context rings were not restored from the snapshot");
	eprintln!("snapshot restore at cut {cut}: drafts {got:?} match the un-restored run");
}

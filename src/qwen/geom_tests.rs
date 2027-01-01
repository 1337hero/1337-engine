//! Geometry parsing, shard-plan and kernel-contract tests.

use crate::qwen::engine::{MAX_VERIFY_ROWS, MOE_FUSE_MAX_BATCH};
use crate::qwen::geom::*;
use serde_json::Value;

#[test]
fn moe_fuse_window_matches_the_kernel_constant() {
	// SAFETY: `fk_moe_fuse_max_batch` returns a compile-time constant and touches no device state.
	let kernel = unsafe { crate::hip::fk_moe_fuse_max_batch() };
	assert_eq!(
		kernel,
		i32::try_from(MOE_FUSE_MAX_BATCH).expect("window fits i32"),
		"engine::MOE_FUSE_MAX_BATCH must match MOE_FUSE_MAX_BATCH in kernels/fitq.cpp"
	);
}

#[test]
fn moe_fuse_window_covers_full_multi_slot_verify() {
	const {
		assert!(
			MOE_FUSE_MAX_BATCH >= MAX_VERIFY_ROWS,
			"fused MoE window must cover an 8-slot x 8-row verify batch"
		)
	};
}

#[test]
fn indexer_budget_groups_round_up_like_the_kernels() {
	// The oracle used floor division while the kernels size each selection row to
	// div_ceil, so a budget that is not a multiple of the group size dropped a group.
	assert_eq!(idx_budget_groups(2048, 4), 512);
	assert_eq!(idx_budget_groups(2050, 4), 513);
	assert_eq!(idx_budget_groups(0, 4), 0);
}

pub(super) fn qwen4_cfg() -> Value {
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

pub(super) fn flash_cfg() -> Value {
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

pub(super) fn qwen35_cfg() -> Value {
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

#[test]
fn kernel_contract_accepts_supported_families() {
	let q4 = QwenGeom::from_config(&qwen4_cfg(), PlePlacement::HostMapped).unwrap();
	let fl = QwenGeom::from_config(&flash_cfg(), PlePlacement::HostMapped).unwrap();
	let dn = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::HostMapped).unwrap();
	q4.validate_kernel_contract().unwrap();
	fl.validate_kernel_contract().unwrap();
	dn.validate_kernel_contract().unwrap();
}

#[test]
fn kernel_contract_rejects_shapes_kernels_cannot_run() {
	fn with(patch: impl Fn(&mut serde_json::Value)) -> Result<(), String> {
		let mut cfg = qwen4_cfg();
		patch(&mut cfg);
		QwenGeom::from_config(&cfg, PlePlacement::HostMapped).and_then(|g| g.validate_kernel_contract())
	}

	type Patch = Box<dyn Fn(&mut serde_json::Value)>;
	let cases: Vec<(&str, Patch)> = vec![
		(
			"experts above the routing wave bound",
			Box::new(|c| c["text_config"]["num_experts"] = 1024.into()),
		),
		(
			"top_k above the selection array",
			Box::new(|c| c["text_config"]["num_experts_per_tok"] = 24.into()),
		),
		(
			"moe_inter above the swiglu tile",
			Box::new(|c| c["text_config"]["moe_intermediate_size"] = 1536.into()),
		),
		(
			"moe_inter off the 128 grid",
			Box::new(|c| c["text_config"]["moe_intermediate_size"] = 600.into()),
		),
		(
			"indexer budget above the selection slots",
			Box::new(|c| c["text_config"]["indexer_budget"] = 4096.into()),
		),
		(
			"indexer rotation pinned to 1e7",
			Box::new(|c| c["text_config"]["rope_parameters"]["rope_theta"] = 5_000_000.into()),
		),
		(
			"rotary_dim above the thread-local buffer",
			Box::new(|c| c["text_config"]["partial_rotary_factor"] = 0.75.into()),
		),
		("gdn value head off 128", Box::new(|c| c["text_config"]["linear_value_head_dim"] = 64.into())),
		(
			"hidden off the 128 grid",
			Box::new(|c| {
				c["text_config"]["hidden_size"] = 2000.into();
				c["text_config"]["head_dim"] = 256.into();
			}),
		),
	];
	for (why, patch) in cases {
		let err = with(patch).expect_err(why);
		assert!(!err.is_empty(), "{why}: empty error");
	}
}

#[test]
fn parses_all_three_families() {
	let q4 = QwenGeom::from_config(&qwen4_cfg(), PlePlacement::Vram).unwrap();
	assert_eq!(q4.residual, ResidualKind::HyperConn4 { rank: 256 });
	assert_eq!(q4.hc_dim(), 8192);
	assert_eq!(q4.gdn_gate_act, GdnGateAct::Sigmoid);
	assert_eq!(q4.ple.unwrap().layer, 1);
	assert_eq!(q4.rotary_dim, 64);
	assert!(matches!(q4.ffn, FfnKind::Moe { n_experts: 256, top_k: 8, .. }));

	let fl = QwenGeom::from_config(&flash_cfg(), PlePlacement::HostMapped).unwrap();
	assert_eq!(fl.residual, ResidualKind::HyperConn4 { rank: 320 });
	assert_eq!(fl.hc_dim(), 10240);
	assert_eq!(fl.gdn_v_per_k(), 3);
	assert_eq!(fl.ple.unwrap().placement, PlePlacement::HostMapped);

	let q35 = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::Vram).unwrap();
	assert_eq!(q35.residual, ResidualKind::RmsNorm);
	assert_eq!(q35.hc_dim(), 5120);
	assert_eq!(q35.attn, AttnKind::DenseGqa);
	assert_eq!(q35.gdn_gate_act, GdnGateAct::Silu);
	assert_eq!(q35.ffn, FfnKind::DenseSwiGlu { inter: 17408 });
	assert!(q35.ple.is_none());
}

#[test]
fn rejects_unknown_family_and_non_divisible_hq() {
	let bad = serde_json::json!({"text_config": {"model_type": "llama"}});
	assert!(QwenGeom::from_config(&bad, PlePlacement::Vram).is_err());

	let q4 = QwenGeom::from_config(&qwen4_cfg(), PlePlacement::Vram).unwrap();
	assert!(ShardPlan::new(&q4, 1, 0).is_ok());
	assert!(ShardPlan::new(&q4, 2, 1).is_ok());
	assert!(ShardPlan::new(&q4, 3, 0).is_err());
	assert!(ShardPlan::new(&q4, 4, 0).is_err());
}

#[test]
fn vocab_and_dense_inter_splits_align_on_128() {
	for vocab in [248_320usize, 262_144] {
		for tp in [1, 2, 3] {
			let mut prev = 0;
			for r in 0..tp {
				let (s, e) = block_range(vocab, 128, tp, r);
				assert_eq!(s, prev);
				assert!((e - s).is_multiple_of(128));
				prev = e;
			}
			assert_eq!(prev, vocab);
		}
	}
	assert_eq!(block_range(248_320, 128, 3, 0), (0, 647 * 128));
	assert_eq!(block_range(248_320, 128, 3, 1), (647 * 128, 1294 * 128));
	assert_eq!(block_range(248_320, 128, 3, 2), (1294 * 128, 248_320));

	let q35 = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::Vram).unwrap();
	let lens: Vec<usize> =
		(0..3).map(|r| ShardPlan::new(&q35, 3, r).unwrap().dense_inter_len()).collect();
	assert_eq!(lens, [46 * 128, 45 * 128, 45 * 128]);
}

#[test]
fn flash_and_27b_tp3_sharding_matches_spec() {
	let fl = QwenGeom::from_config(&flash_cfg(), PlePlacement::Vram).unwrap();
	let plans: Vec<_> = (0..3).map(|r| ShardPlan::new(&fl, 3, r).unwrap()).collect();
	assert_eq!(plans.iter().map(|p| p.gdn_hk_local).collect::<Vec<_>>(), [6, 5, 5]);
	assert_eq!(plans.iter().map(|p| p.gdn_hv_local).collect::<Vec<_>>(), [18, 15, 15]);
	assert_eq!(
		plans.iter().map(|p| p.gdn_hv_local * fl.gdn_d).collect::<Vec<_>>(),
		[2304, 1920, 1920]
	);
	assert_eq!(plans.iter().map(|p| p.hkv_local).collect::<Vec<_>>(), [2, 2, 2]);
	assert_eq!(
		plans.iter().map(|p| p.expert_end - p.expert_start).collect::<Vec<_>>(),
		[171, 171, 170]
	);
	assert!(plans.iter().all(|p| p.moe_mode == MoeShardMode::OwnedExperts));

	let q35 = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::Vram).unwrap();
	let p35: Vec<_> = (0..3).map(|r| ShardPlan::new(&q35, 3, r).unwrap()).collect();
	assert_eq!(p35.iter().map(|p| p.hq_local).collect::<Vec<_>>(), [8, 8, 8]);
	assert_eq!(p35.iter().map(|p| p.hkv_local).collect::<Vec<_>>(), [4, 4, 4]);
	assert_eq!(p35[0].kv_group_size, 6);
	assert_eq!(p35[1].hq_start / p35[1].kv_group_size - p35[1].hkv_start, 1);
	assert_eq!((p35[1].hq_start + 4) / p35[1].kv_group_size - p35[1].hkv_start, 2);
}

#[test]
fn moe_mode_and_ple_host_placement() {
	let q4 = QwenGeom::from_config(&qwen4_cfg(), PlePlacement::HostMapped).unwrap();
	assert_eq!(q4.moe_mode(1), MoeShardMode::IntraExpert);
	assert_eq!(q4.moe_mode(2), MoeShardMode::IntraExpert);
	assert_eq!(q4.moe_mode(3), MoeShardMode::OwnedExperts);
	let p = ShardPlan::new(&q4, 2, 1).unwrap();
	assert_eq!((p.ple_shard_start, p.ple_shard_end), (0, 128));

	let fl = QwenGeom::from_config(&flash_cfg(), PlePlacement::Vram).unwrap();
	assert_eq!(fl.moe_mode(1), MoeShardMode::IntraExpert);
	assert_eq!(fl.moe_mode(2), MoeShardMode::OwnedExperts);
	assert_eq!(fl.moe_mode(3), MoeShardMode::OwnedExperts);
	let pv: Vec<_> = (0..3)
		.map(|r| {
			let p = ShardPlan::new(&fl, 3, r).unwrap();
			p.ple_shard_end - p.ple_shard_start
		})
		.collect();
	assert_eq!(pv, [43, 43, 42]);
}

#[test]
fn drafter_anchor_names_the_container_model_type() {
	// A drafter's meta records the checkpoint's top-level model_type, the container name the
	// converter saw; the geometry's own model_type is the text sub-config's. Anchoring the
	// drafter to the derived one refused a correct drafter.
	let q4 = qwen4_cfg();
	let g4 = QwenGeom::from_config(&q4, PlePlacement::Vram).unwrap();
	assert_eq!(g4.model_type, "qwen4_moe_text");
	assert_eq!(anchor_model_type(&q4, &g4.model_type), "qwen4_moe");

	let fl = flash_cfg();
	let gfl = QwenGeom::from_config(&fl, PlePlacement::Vram).unwrap();
	assert_eq!(anchor_model_type(&fl, &gfl.model_type), gfl.model_type);
}

/// qwen3_5 27B's DenseGqa geometry has 16 full-attention layers and no QSA indexer, so its
/// snapshot tail-page regions must be sized and iterated by the full-attention count rather
/// than the indexer layer count.
#[test]
fn dense_gqa_snapshot_saves_and_restores_every_full_attention_tail_page() {
	use crate::qwen::engine::{KvTailPlan, LayerCounts};

	let geom = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::HostMapped).unwrap();
	assert_eq!(geom.attn, AttnKind::DenseGqa, "qwen3_5 27B family has no QSA indexer");
	let counts = LayerCounts::new(&geom);
	assert_eq!(counts.full, 16, "64 layers with full_attention_interval 4 carry 16 KV layers");
	assert_eq!(counts.idx, 0, "DenseGqa has no indexer state to snapshot");

	let plan = ShardPlan::new(&geom, 1, 0).unwrap();
	let kv_tail = KvTailPlan::for_rank(&geom, plan.hkv_local);
	assert_eq!(kv_tail.layers(), 0..counts.full, "every full-attention layer has a tail page");
	let page = kv_tail.page_elems();
	assert!(page > 0);

	let n_snapshots = 4;
	let mut pool = vec![0u16; kv_tail.pool_elems(n_snapshots)];
	let k_live: Vec<Vec<u16>> =
		kv_tail.layers().map(|l| (0..page).map(|i| ((l * 1009 + i) % 65536) as u16).collect()).collect();
	let v_live: Vec<Vec<u16>> = kv_tail
		.layers()
		.map(|l| (0..page).map(|i| ((l * 2003 + i + 7) % 65536) as u16).collect())
		.collect();

	// Save every full-attention layer's partial page into snapshot entry 1, then restore the
	// snapshot's regions the way `restore_snapshot` fills a fresh page.
	for l in kv_tail.layers() {
		let (k, v) = kv_tail.offsets(1, l);
		pool[k..k + page].copy_from_slice(&k_live[l]);
		pool[v..v + page].copy_from_slice(&v_live[l]);
	}
	let mut restored_k = vec![vec![0u16; page]; counts.full];
	let mut restored_v = vec![vec![0u16; page]; counts.full];
	for l in kv_tail.layers() {
		let (k, v) = kv_tail.offsets(1, l);
		restored_k[l].copy_from_slice(&pool[k..k + page]);
		restored_v[l].copy_from_slice(&pool[v..v + page]);
	}
	assert_eq!(restored_k, k_live, "every full-attention layer's K tail page must round-trip");
	assert_eq!(restored_v, v_live, "every full-attention layer's V tail page must round-trip");
}

#[test]
fn v2_target_anchor_reads_meta_model_instead_of_annotated_config_json() {
	use crate::fitq::v2::tests::write_valid_v2_folder;
	use serde_json::json;
	use std::collections::BTreeMap;

	let dir = std::env::temp_dir().join(format!("geom_v2_anchor_{}", std::process::id()));
	let _ = std::fs::remove_dir_all(&dir);
	std::fs::create_dir_all(&dir).unwrap();

	let pre_annot_sha = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba";
	let annotated_cfg = json!({
		"model_type": "qwen3_5",
		"quantization_config": {
			"quant_method": "fitq",
			"version": "2.0",
			"tile_order": "input_major",
			"manifest": "fitq_manifest.json"
		},
		"text_config": {
			"model_type": "qwen3_5_text",
			"hidden_size": 128,
			"num_hidden_layers": 1,
			"vocab_size": 256,
			"linear_num_key_heads": 1,
			"linear_num_value_heads": 1,
			"linear_value_head_dim": 128,
			"linear_conv_kernel_dim": 4,
			"num_attention_heads": 2,
			"num_key_value_heads": 1,
			"head_dim": 256,
			"intermediate_size": 128,
			"layer_types": ["full_attention"],
			"rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
		}
	});
	let cfg_text = serde_json::to_string_pretty(&annotated_cfg).unwrap();
	std::fs::write(dir.join("config.json"), &cfg_text).unwrap();

	let mut tensors = serde_json::Map::new();
	let mut parts: BTreeMap<String, (String, Vec<usize>, Vec<u8>)> = BTreeMap::new();
	// Minimum tensors needed by QwenGeom::from_config_and_fitq + validate.
	tensors.insert(
		"model.embed_tokens.weight".into(),
		json!({"kind": "int8row", "layer": -1, "role": "embed", "shape": [256, 128], "shard": 0,
			"parts": {"scale": "model.embed_tokens.weight.scales", "u8": "model.embed_tokens.weight.q"}}),
	);
	parts
		.insert("model.embed_tokens.weight.scales".into(), ("F16".into(), vec![256], vec![0u8; 256 * 2]));
	parts.insert(
		"model.embed_tokens.weight.q".into(),
		("U8".into(), vec![256, 128], vec![128u8; 256 * 128]),
	);
	tensors.insert(
		"lm_head.weight".into(),
		json!({"kind": "plain8", "layer": -1, "role": "head", "shape": [256, 128], "rot_in": 1,
			"rot_out": 1, "sign_in": null, "shard": 0,
			"parts": {"s_row": "lm_head.weight.s_row", "u8": "lm_head.weight.q"}}),
	);
	parts.insert(
		"lm_head.weight.s_row".into(),
		("F32".into(), vec![256], 1.0f32.to_le_bytes().repeat(256)),
	);
	parts.insert("lm_head.weight.q".into(), ("U8".into(), vec![256, 128], vec![128u8; 256 * 128]));
	for probe in [
		"model.layers.0.input_layernorm.weight",
		"model.layers.0.post_attention_layernorm.weight",
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.0.self_attn.o_proj.weight",
		"model.layers.0.mlp.gate_proj.weight",
		"model.layers.0.mlp.up_proj.weight",
		"model.layers.0.mlp.down_proj.weight",
	] {
		tensors.insert(
			probe.into(),
			json!({"kind": "exact", "dtype": "BF16", "layer": 0, "role": "weight", "shape": [128],
				"shard": 0, "parts": {"data": probe}}),
		);
		parts.insert(probe.into(), ("BF16".into(), vec![128], vec![0u8; 128 * 2]));
	}

	let mut extra_meta = serde_json::Map::new();
	extra_meta
		.insert("model".into(), json!({"model_type": "qwen3_5", "config_sha256": pre_annot_sha}));
	write_valid_v2_folder(&dir, &extra_meta, tensors, &parts);

	let fq = crate::fitq::Fitq::open(&dir).unwrap();
	let geom = QwenGeom::from_config_and_fitq(&dir, &fq, PlePlacement::Vram).unwrap();
	let target = geom.target_anchor.expect("v2 target anchor present");
	assert_eq!(target.model_type, "qwen3_5");
	assert_eq!(target.config_sha256, pre_annot_sha);
	assert_ne!(target.config_sha256, crate::fitq::codec::sha256_hex(cfg_text.as_bytes()));
	assert_eq!(target.weights_sha256.as_deref(), fq.meta["weights_sha256"].as_str());

	// Generic drafter anchor pairs by (model_type, config_sha256).
	let generic = declared_anchor(
		&json!({"drafter": {"target": {"model_type": "qwen3_5", "config_sha256": pre_annot_sha}}}),
		&["drafter", "target"],
		"drafter",
	)
	.unwrap();
	require_matching_anchor("drafter", &generic, &target).unwrap();

	// Pinned drafter anchor pairs only when weights_sha256 matches.
	let wsha = target.weights_sha256.clone().unwrap();
	let pinned = declared_anchor(
		&json!({"drafter": {"target": {"model_type": "qwen3_5", "config_sha256": pre_annot_sha, "weights_sha256": wsha}}}),
		&["drafter", "target"],
		"drafter",
	)
	.unwrap();
	require_matching_anchor("drafter", &pinned, &target).unwrap();

	let wrong_pin = declared_anchor(
		&json!({"drafter": {"target": {"model_type": "qwen3_5", "config_sha256": pre_annot_sha, "weights_sha256": "a".repeat(64)}}}),
		&["drafter", "target"],
		"drafter",
	)
	.unwrap();
	let err = require_matching_anchor("drafter", &wrong_pin, &target).unwrap_err();
	assert!(err.contains("weights_sha256"), "{err}");

	let _ = std::fs::remove_dir_all(&dir);
}

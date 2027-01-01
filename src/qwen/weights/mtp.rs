//! Built-in 1-layer MTP block loaded from the target checkpoint's `mtp.*` tensors.
//!
//! The block shares the target's embedding and `lm_head`; this module only resolves and loads
//! the weights. A checkpoint without `mtp.*` tensors has no block and loads unchanged.

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind, Span};
use crate::hip::{DevBuf, Stream};
use crate::qwen::geom::{
	AttnKind, FfnKind, QwenGeom, ShardPlan, declared_anchor, require_matching_anchor,
};

use super::plain8::validate_quant_rot;
use super::{
	DenseSwiGluWeights, FullAttnWeights, ProjDev, load_dense_swiglu, load_full_attn, load_proj_rows,
	upload_bf16,
};

/// Tensor whose presence marks a checkpoint that carries the built-in MTP block.
pub const MTP_PROBE: &str = "mtp.fc.weight";

/// A FITQ 2.0 Qwen4-MoE MTP block projects embedding and hidden with two separate
/// `fc_*` tensors into a full MoE layer (Hyper-Connections, QSA indexer, 256 routed
/// experts). This build loads only the dense GQA block above, so that layout is
/// recognised and left unloaded instead of failing the target checkpoint.
const MTP_MOE_FC: [&str; 2] = ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"];

const MTP_ROOT: &str = "mtp.";
const MTP_LAYER: &str = "mtp.layers.0.";

/// The built-in 1-layer MTP block, sharded across TP like one dense target layer.
#[expect(
	dead_code,
	reason = "loaded by the weights loader; read by the forward wiring in a follow-up"
)]
pub struct MtpBlock {
	pub fc: ProjDev,
	pub pre_fc_norm_embedding: DevBuf<u16>,
	pub pre_fc_norm_hidden: DevBuf<u16>,
	pub layer: MtpLayerWeights,
	pub norm: DevBuf<u16>,
}

#[expect(
	dead_code,
	reason = "loaded by the weights loader; read by the forward wiring in a follow-up"
)]
pub struct MtpLayerWeights {
	pub input_layernorm: DevBuf<u16>,
	pub attn: FullAttnWeights,
	pub post_attention_layernorm: DevBuf<u16>,
	pub mlp: DenseSwiGluWeights,
}

struct MtpShapes {
	hidden: usize,
	head_dim: usize,
	q_rows: usize,
	kv_rows: usize,
	o_cols: usize,
	inter: usize,
}

fn mtp_shapes(geom: &QwenGeom) -> Result<MtpShapes, String> {
	if geom.attn != AttnKind::DenseGqa {
		return Err(format!(
			"built-in mtp block requires dense GQA attention, target has {:?}",
			geom.attn
		));
	}
	let FfnKind::DenseSwiGlu { inter } = geom.ffn else {
		return Err(format!("built-in mtp block requires a dense SwiGLU mlp, target has {:?}", geom.ffn));
	};
	let head_dim = geom.head_dim;
	let q_rows =
		geom.hq.checked_mul(2 * head_dim).ok_or_else(|| "mtp q_proj row count overflows".to_string())?;
	let kv_rows =
		geom.hkv.checked_mul(head_dim).ok_or_else(|| "mtp kv_proj row count overflows".to_string())?;
	let o_cols =
		geom.hq.checked_mul(head_dim).ok_or_else(|| "mtp o_proj column count overflows".to_string())?;
	Ok(MtpShapes { hidden: geom.hidden, head_dim, q_rows, kv_rows, o_cols, inter })
}

fn expect_exact_bf16(fq: &Fitq, name: &str, want_shape: &[usize]) -> Result<(), String> {
	let rec = fq.get(name)?;
	if rec.shape.as_slice() != want_shape {
		return Err(format!("{name}: shape {:?} != {want_shape:?}", rec.shape));
	}
	let RecordKind::Exact { dtype, data } = &rec.kind else {
		return Err(format!("{name}: expected exact BF16"));
	};
	if dtype != "BF16" {
		return Err(format!("{name}: expected BF16, got {dtype}"));
	}
	let elems = want_shape
		.iter()
		.try_fold(1usize, |acc, &d| acc.checked_mul(d))
		.ok_or_else(|| format!("{name}: shape {want_shape:?} overflows"))?;
	let bytes = elems.checked_mul(2).ok_or_else(|| format!("{name}: byte length overflows"))?;
	if data.len != bytes {
		return Err(format!(
			"{name}: exact payload holds {} bytes, expected {bytes} for {want_shape:?}",
			data.len
		));
	}
	Ok(())
}

fn expect_span_len(name: &str, part: &str, span: &Span, want: usize) -> Result<(), String> {
	if span.len != want {
		return Err(format!("{name}: {part} holds {} bytes, expected {want}", span.len));
	}
	Ok(())
}

fn expect_signs(fq: &Fitq, proj: &str, sign_name: &str, cols: usize) -> Result<(), String> {
	let rec = fq.get(sign_name).map_err(|e| format!("{proj}: {e}"))?;
	let RecordKind::Signs { bits, .. } = &rec.kind else {
		return Err(format!("{sign_name}: expected signs record for {proj}"));
	};
	let need =
		(cols / 32).checked_mul(4).ok_or_else(|| format!("{sign_name}: sign byte length overflows"))?;
	if bits.len != need {
		return Err(format!(
			"{proj}: sign_in {sign_name:?} holds {} bytes, expected {need} for cols={cols}",
			bits.len
		));
	}
	Ok(())
}

#[allow(clippy::too_many_arguments)]
fn check_quant_parts(
	fq: &Fitq, name: &str, rows: usize, cols: usize, rot_in: usize, rot_out: usize,
	sign_in: Option<&str>, s_row: &Span, out_signs: Option<&Span>,
) -> Result<(), String> {
	validate_quant_rot(name, rows, cols, rot_in, rot_out, out_signs.is_some())?;
	let s_row_elem = if fq.version == 2 { 4 } else { 2 };
	let s_row_bytes =
		rows.checked_mul(s_row_elem).ok_or_else(|| format!("{name}: s_row size overflows"))?;
	expect_span_len(name, "s_row", s_row, s_row_bytes)?;
	if let Some(sp) = out_signs {
		let os_bytes =
			(rows / 32).checked_mul(4).ok_or_else(|| format!("{name}: out_signs size overflows"))?;
		expect_span_len(name, "out_signs", sp, os_bytes)?;
	}
	if rot_in > 1 {
		let sn = sign_in.ok_or_else(|| format!("{name}: rot_in={rot_in} requires sign_in"))?;
		expect_signs(fq, name, sn, cols)?;
	}
	Ok(())
}

fn expect_proj(fq: &Fitq, name: &str, want_rows: usize, want_cols: usize) -> Result<(), String> {
	let rec = fq.get(name)?;
	if rec.shape.len() != 2 || rec.shape[0] != want_rows || rec.shape[1] != want_cols {
		return Err(format!("{name}: shape {:?} != [{want_rows}, {want_cols}]", rec.shape));
	}
	match &rec.kind {
		RecordKind::Exact { dtype, data } => {
			if dtype != "BF16" {
				return Err(format!("{name}: expected BF16, got {dtype}"));
			}
			let elems = want_rows
				.checked_mul(want_cols)
				.ok_or_else(|| format!("{name}: shape [{want_rows}, {want_cols}] overflows"))?;
			let bytes = elems.checked_mul(2).ok_or_else(|| format!("{name}: byte length overflows"))?;
			if data.len != bytes {
				return Err(format!("{name}: exact payload holds {} bytes, expected {bytes}", data.len));
			}
		}
		RecordKind::Packed { code, rot_in, rot_out, sign_in, s_row, streams, out_signs, .. } => {
			let supported = if fq.version == 2 {
				code.fq_id().is_some()
			} else {
				matches!(code.name, CodeName::T4 | CodeName::T6)
			};
			if !supported {
				return Err(format!(
					"{name}: unsupported packed code {:?} for container v{}",
					code.name, fq.version
				));
			}
			check_quant_parts(
				fq,
				name,
				want_rows,
				want_cols,
				*rot_in,
				*rot_out,
				sign_in.as_deref(),
				s_row,
				out_signs.as_ref(),
			)?;
			let row_words = (want_cols / 16)
				.checked_mul(code.w)
				.ok_or_else(|| format!("{name}: packed row_words overflows"))?;
			let words = (want_rows / 16)
				.checked_mul(row_words)
				.ok_or_else(|| format!("{name}: packed streams size overflows"))?;
			let bytes = words.checked_mul(4).ok_or_else(|| format!("{name}: packed byte size overflows"))?;
			if streams.len != bytes {
				return Err(format!("{name}: packed streams hold {} bytes, expected {bytes}", streams.len));
			}
		}
		RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } => {
			check_quant_parts(
				fq,
				name,
				want_rows,
				want_cols,
				*rot_in,
				*rot_out,
				sign_in.as_deref(),
				s_row,
				out_signs.as_ref(),
			)?;
			let bytes =
				want_rows.checked_mul(want_cols).ok_or_else(|| format!("{name}: u8 body size overflows"))?;
			if u8_part.len != bytes {
				return Err(format!("{name}: u8 body holds {} bytes, expected {bytes}", u8_part.len));
			}
		}
		_ => return Err(format!("{name}: expected exact BF16, plain8, or packed T4/T6")),
	}
	Ok(())
}

/// Validate the built-in MTP block if the checkpoint carries one. Returns `Ok(None)` when no
/// `mtp.*` tensors are present, so checkpoints without an MTP block keep loading unchanged.
pub fn validate(fq: &Fitq, geom: &QwenGeom) -> Result<Option<()>, String> {
	if !fq.tensors.contains_key(MTP_PROBE) {
		if MTP_MOE_FC.iter().all(|k| fq.tensors.contains_key(*k)) {
			return Ok(None);
		}
		if let Some(other) = fq.tensors.keys().find(|k| k.starts_with(MTP_ROOT)) {
			return Err(format!(
				"checkpoint has mtp tensor {other:?} but not {MTP_PROBE:?}: incomplete built-in mtp block"
			));
		}
		return Ok(None);
	}
	let shapes = mtp_shapes(geom)?;
	let target = geom.target_anchor.as_ref().ok_or_else(|| {
		"target geometry carries no config.json anchor, cannot verify the built-in mtp block".to_string()
	})?;
	let declared = declared_anchor(&fq.meta, &["model"], &fq.path.display().to_string())?;
	require_matching_anchor("built-in mtp block", &declared, target)?;

	let fc_cols = shapes.hidden.checked_mul(2).ok_or("mtp fc column count overflows")?;
	expect_exact_bf16(fq, &format!("{MTP_ROOT}pre_fc_norm_embedding.weight"), &[shapes.hidden])?;
	expect_exact_bf16(fq, &format!("{MTP_ROOT}pre_fc_norm_hidden.weight"), &[shapes.hidden])?;
	expect_proj(fq, MTP_PROBE, shapes.hidden, fc_cols)?;
	expect_exact_bf16(fq, &format!("{MTP_LAYER}input_layernorm.weight"), &[shapes.hidden])?;
	expect_proj(fq, &format!("{MTP_LAYER}self_attn.q_proj.weight"), shapes.q_rows, shapes.hidden)?;
	expect_proj(fq, &format!("{MTP_LAYER}self_attn.k_proj.weight"), shapes.kv_rows, shapes.hidden)?;
	expect_proj(fq, &format!("{MTP_LAYER}self_attn.v_proj.weight"), shapes.kv_rows, shapes.hidden)?;
	expect_proj(fq, &format!("{MTP_LAYER}self_attn.o_proj.weight"), shapes.hidden, shapes.o_cols)?;
	expect_exact_bf16(fq, &format!("{MTP_LAYER}self_attn.q_norm.weight"), &[shapes.head_dim])?;
	expect_exact_bf16(fq, &format!("{MTP_LAYER}self_attn.k_norm.weight"), &[shapes.head_dim])?;
	expect_exact_bf16(fq, &format!("{MTP_LAYER}post_attention_layernorm.weight"), &[shapes.hidden])?;
	expect_proj(fq, &format!("{MTP_LAYER}mlp.gate_proj.weight"), shapes.inter, shapes.hidden)?;
	expect_proj(fq, &format!("{MTP_LAYER}mlp.up_proj.weight"), shapes.inter, shapes.hidden)?;
	expect_proj(fq, &format!("{MTP_LAYER}mlp.down_proj.weight"), shapes.hidden, shapes.inter)?;
	expect_exact_bf16(fq, &format!("{MTP_ROOT}norm.weight"), &[shapes.hidden])?;
	Ok(Some(()))
}

/// Load this rank's shard of the built-in MTP block, if the checkpoint carries one.
pub fn load_mtp_block(
	fq: &Fitq, geom: &QwenGeom, plan: &ShardPlan, s: Stream,
) -> Result<Option<MtpBlock>, String> {
	if validate(fq, geom)?.is_none() {
		return Ok(None);
	}
	let fc_cols = geom.hidden.checked_mul(2).ok_or("mtp fc column count overflows")?;
	let fc = load_proj_rows(fq, MTP_PROBE, &[(0, geom.hidden)], fc_cols, true, s)?;
	let pre_fc_norm_embedding =
		upload_bf16(fq, &format!("{MTP_ROOT}pre_fc_norm_embedding.weight"), s)?;
	let pre_fc_norm_hidden = upload_bf16(fq, &format!("{MTP_ROOT}pre_fc_norm_hidden.weight"), s)?;
	let layer = MtpLayerWeights {
		input_layernorm: upload_bf16(fq, &format!("{MTP_LAYER}input_layernorm.weight"), s)?,
		attn: load_full_attn(fq, &format!("{MTP_LAYER}self_attn."), geom, plan, s)?,
		post_attention_layernorm: upload_bf16(
			fq,
			&format!("{MTP_LAYER}post_attention_layernorm.weight"),
			s,
		)?,
		mlp: load_dense_swiglu(fq, &format!("{MTP_LAYER}mlp."), geom, plan, s)?,
	};
	let norm = upload_bf16(fq, &format!("{MTP_ROOT}norm.weight"), s)?;
	Ok(Some(MtpBlock { fc, pre_fc_norm_embedding, pre_fc_norm_hidden, layer, norm }))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::fitq::FITQ_MAGIC;
	use crate::fitq::codec::CodeType;
	use crate::qwen::geom::{PlePlacement, TargetAnchor};
	use serde_json::{Value, json};
	use std::fs;
	use std::path::{Path, PathBuf};
	use std::sync::atomic::{AtomicUsize, Ordering};

	const HIDDEN: usize = 128;
	const HEADS: usize = 2;
	const KV_HEADS: usize = 1;
	const HEAD_DIM: usize = 256;
	const INTER: usize = 128;
	const CONFIG_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

	static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(0);

	fn anchor(model_type: &str, config_sha256: &str) -> TargetAnchor {
		TargetAnchor {
			model_type: model_type.into(),
			config_sha256: config_sha256.into(),
			weights_sha256: None,
		}
	}

	fn tiny_config() -> Value {
		json!({
			"model_type": "qwen3_5",
			"text_config": {
				"model_type": "qwen3_5_text",
				"hidden_size": HIDDEN, "num_hidden_layers": 1, "vocab_size": 256,
				"linear_num_key_heads": 1, "linear_num_value_heads": 1,
				"linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
				"num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
				"intermediate_size": INTER,
				"layer_types": ["full_attention"],
				"rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
			}
		})
	}

	fn tiny_geom(target_anchor: Option<TargetAnchor>) -> QwenGeom {
		let mut geom = QwenGeom::from_config(&tiny_config(), PlePlacement::Vram).unwrap();
		geom.target_anchor = target_anchor;
		geom
	}

	struct HeaderBuilder {
		payload: Vec<u8>,
		tensors: serde_json::Map<String, Value>,
	}

	impl HeaderBuilder {
		fn new() -> Self {
			Self { payload: Vec::new(), tensors: serde_json::Map::new() }
		}

		fn blob(&mut self, bytes: usize) -> [u64; 2] {
			let pad = (64 - self.payload.len() % 64) % 64;
			self.payload.resize(self.payload.len() + pad, 0);
			let off = self.payload.len();
			self.payload.resize(off + bytes, 0);
			[off as u64, bytes as u64]
		}

		fn exact(&mut self, name: &str, shape: &[usize]) {
			let elems: usize = shape.iter().product();
			let data = self.blob(elems * 2);
			self.tensors.insert(
				name.into(),
				json!({
					"kind": "exact", "dtype": "BF16", "layer": -1, "role": "mtp",
					"shape": shape, "parts": {"data": data},
				}),
			);
		}

		fn signs(&mut self, name: &str, n: usize, block: usize) {
			let bits = self.blob((n / 32) * 4);
			self.tensors.insert(
				name.into(),
				json!({
					"kind": "signs", "n": n, "block": block, "layer": -1, "role": "signs",
					"shape": [n], "parts": {"bits": bits},
				}),
			);
		}

		fn packed(&mut self, name: &str, rows: usize, cols: usize, rot_in: usize, sign_in: &str) {
			let out_signs = self.blob((rows / 32) * 4);
			let s_row = self.blob(rows * 2);
			let t4_words = CodeType::from_str("t4").expect("t4 code").w;
			let streams = self.blob((rows / 16) * (cols / 16) * t4_words * 4);
			self.tensors.insert(
				name.into(),
				json!({
					"kind": "packed", "code": "t4", "unit": 0.1, "rot_in": rot_in, "rot_out": 128,
					"sign_in": sign_in, "layer": -1, "role": "mtp",
					"shape": [rows, cols],
					"parts": {"out_signs": out_signs, "s_row": s_row, "streams": streams},
				}),
			);
		}
	}

	trait MtpFixtureSink {
		fn signs(&mut self, name: &str, n: usize, block: usize);
		fn exact(&mut self, name: &str, shape: &[usize]);
		fn packed(&mut self, name: &str, rows: usize, cols: usize, rot_in: usize, sign_in: &str);
	}

	impl MtpFixtureSink for HeaderBuilder {
		fn signs(&mut self, name: &str, n: usize, block: usize) {
			HeaderBuilder::signs(self, name, n, block);
		}
		fn exact(&mut self, name: &str, shape: &[usize]) {
			HeaderBuilder::exact(self, name, shape);
		}
		fn packed(&mut self, name: &str, rows: usize, cols: usize, rot_in: usize, sign_in: &str) {
			HeaderBuilder::packed(self, name, rows, cols, rot_in, sign_in);
		}
	}

	fn populate_mtp_tensors(b: &mut impl MtpFixtureSink, fc_block: usize, attn_block: usize) {
		b.signs("MTP.in.fc", 2 * HIDDEN, fc_block);
		b.signs("MTP.in.layers.0.self_attn.q_proj", HIDDEN, attn_block);
		b.signs("MTP.in.layers.0.self_attn.o_proj", HEADS * HEAD_DIM, 128);
		b.signs("MTP.in.layers.0.mlp.gate_proj", HIDDEN, attn_block);
		b.signs("MTP.in.layers.0.mlp.down_proj", INTER, 128);

		b.exact("mtp.pre_fc_norm_embedding.weight", &[HIDDEN]);
		b.exact("mtp.pre_fc_norm_hidden.weight", &[HIDDEN]);
		b.exact("mtp.layers.0.input_layernorm.weight", &[HIDDEN]);
		b.exact("mtp.layers.0.post_attention_layernorm.weight", &[HIDDEN]);
		b.exact("mtp.layers.0.self_attn.q_norm.weight", &[HEAD_DIM]);
		b.exact("mtp.layers.0.self_attn.k_norm.weight", &[HEAD_DIM]);
		b.exact("mtp.norm.weight", &[HIDDEN]);

		b.packed(MTP_PROBE, HIDDEN, 2 * HIDDEN, 256, "MTP.in.fc");
		b.packed(
			"mtp.layers.0.self_attn.q_proj.weight",
			HEADS * 2 * HEAD_DIM,
			HIDDEN,
			128,
			"MTP.in.layers.0.self_attn.q_proj",
		);
		b.packed(
			"mtp.layers.0.self_attn.k_proj.weight",
			KV_HEADS * HEAD_DIM,
			HIDDEN,
			128,
			"MTP.in.layers.0.self_attn.q_proj",
		);
		b.packed(
			"mtp.layers.0.self_attn.v_proj.weight",
			KV_HEADS * HEAD_DIM,
			HIDDEN,
			128,
			"MTP.in.layers.0.self_attn.q_proj",
		);
		b.packed(
			"mtp.layers.0.self_attn.o_proj.weight",
			HIDDEN,
			HEADS * HEAD_DIM,
			128,
			"MTP.in.layers.0.self_attn.o_proj",
		);
		b.packed(
			"mtp.layers.0.mlp.gate_proj.weight",
			INTER,
			HIDDEN,
			128,
			"MTP.in.layers.0.mlp.gate_proj",
		);
		b.packed("mtp.layers.0.mlp.up_proj.weight", INTER, HIDDEN, 128, "MTP.in.layers.0.mlp.gate_proj");
		b.packed(
			"mtp.layers.0.mlp.down_proj.weight",
			HIDDEN,
			INTER,
			128,
			"MTP.in.layers.0.mlp.down_proj",
		);
	}

	fn build_mtp_header(
		declared: &TargetAnchor, omit: Option<&str>, override_shape: Option<(&str, [usize; 2])>,
	) -> (Value, Vec<u8>) {
		let mut b = HeaderBuilder::new();
		populate_mtp_tensors(&mut b, 2048, 1024);

		if let Some(name) = omit {
			b.tensors.remove(name).expect("fixture tensor to omit exists");
		}
		if let Some((name, shape)) = override_shape {
			b.tensors.get_mut(name).expect("fixture tensor to override exists")["shape"] = json!(shape);
		}
		let meta = json!({
			"model": {
				"model_type": declared.model_type,
				"config_sha256": declared.config_sha256,
			}
		});
		(json!({"format": "FITQ", "version": 1, "meta": meta, "tensors": b.tensors}), b.payload)
	}

	fn open_fixture(header: &Value, payload: &[u8]) -> (Fitq, PathBuf) {
		let mut hdr = serde_json::to_vec(header).unwrap();
		let padded = (16 + hdr.len()).div_ceil(64) * 64 - 16;
		hdr.resize(padded, b' ');
		let mut buf = Vec::with_capacity(16 + hdr.len() + payload.len());
		buf.extend_from_slice(FITQ_MAGIC);
		buf.extend_from_slice(&1u32.to_le_bytes());
		buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
		buf.extend_from_slice(&hdr);
		buf.extend_from_slice(payload);
		let path = std::env::temp_dir().join(format!(
			"mtp_fixture_{}_{}.fitq",
			std::process::id(),
			NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
		));
		fs::write(&path, buf).unwrap();
		let fq = Fitq::open(&path).unwrap();
		(fq, path)
	}

	fn remove(path: &Path) {
		let _ = fs::remove_file(path);
	}

	#[test]
	fn validates_a_complete_builtin_mtp_block() {
		let target = anchor("qwen3_5", CONFIG_SHA);
		let (header, payload) = build_mtp_header(&target, None, None);
		let (fq, path) = open_fixture(&header, &payload);
		assert!(fq.tensors.contains_key(MTP_PROBE));
		validate(&fq, &tiny_geom(Some(target))).unwrap().expect("mtp block present");
		remove(&path);
	}

	#[test]
	fn skips_checkpoints_without_mtp_tensors() {
		let header = json!({"format": "FITQ", "version": 1, "meta": {}, "tensors": {}});
		let (fq, path) = open_fixture(&header, &[]);
		assert!(validate(&fq, &tiny_geom(None)).unwrap().is_none());
		remove(&path);
	}

	#[test]
	fn skips_the_v2_moe_layout_mtp_block() {
		let mut b = HeaderBuilder::new();
		b.exact("mtp.fc_embedding.weight", &[HIDDEN, HIDDEN]);
		b.exact("mtp.fc_hidden.weight", &[HIDDEN, HIDDEN]);
		b.exact("mtp.layers.0.mlp.gate.weight", &[4, HIDDEN]);
		let header = json!({"format": "FITQ", "version": 1, "meta": {}, "tensors": b.tensors});
		let (fq, path) = open_fixture(&header, &b.payload);
		assert!(validate(&fq, &tiny_geom(None)).unwrap().is_none());
		remove(&path);
	}

	#[test]
	fn rejects_a_checkpoint_with_only_part_of_the_mtp_block() {
		let target = anchor("qwen3_5", CONFIG_SHA);
		let (header, payload) = build_mtp_header(&target, Some(MTP_PROBE), None);
		let (fq, path) = open_fixture(&header, &payload);
		let err = validate(&fq, &tiny_geom(Some(target))).unwrap_err();
		assert!(err.contains(MTP_PROBE), "{err}");
		remove(&path);
	}

	#[test]
	fn rejects_an_mtp_block_missing_one_tensor() {
		let target = anchor("qwen3_5", CONFIG_SHA);
		let missing = "mtp.layers.0.self_attn.k_proj.weight";
		let (header, payload) = build_mtp_header(&target, Some(missing), None);
		let (fq, path) = open_fixture(&header, &payload);
		let err = validate(&fq, &tiny_geom(Some(target))).unwrap_err();
		assert!(err.contains(missing), "{err}");
		remove(&path);
	}

	#[test]
	fn rejects_an_mtp_block_with_a_wrong_shape() {
		let target = anchor("qwen3_5", CONFIG_SHA);
		let bad = "mtp.layers.0.mlp.up_proj.weight";
		let (header, payload) = build_mtp_header(&target, None, Some((bad, [INTER, 2 * HIDDEN])));
		let (fq, path) = open_fixture(&header, &payload);
		let err = validate(&fq, &tiny_geom(Some(target))).unwrap_err();
		assert!(err.contains(bad), "{err}");
		assert!(err.contains(&format!("[{INTER}, {HIDDEN}]")), "{err}");
		remove(&path);
	}

	#[test]
	fn rejects_an_mtp_projection_whose_rotation_does_not_fit() {
		let target = anchor("qwen3_5", CONFIG_SHA);
		let bad = "mtp.layers.0.mlp.gate_proj.weight";
		let (mut header, payload) = build_mtp_header(&target, None, None);
		header["tensors"][bad]["rot_in"] = json!(8192);
		let (fq, path) = open_fixture(&header, &payload);
		let err = validate(&fq, &tiny_geom(Some(target))).unwrap_err();
		assert!(err.contains(bad) && err.contains("rot_in"), "{err}");
		remove(&path);
	}

	#[test]
	fn rejects_an_mtp_block_anchored_to_another_checkpoint() {
		let declared = anchor("qwen3_5", CONFIG_SHA);
		let (header, payload) = build_mtp_header(&declared, None, None);
		let (fq, path) = open_fixture(&header, &payload);

		let other_sha = anchor("qwen3_5", &"f".repeat(64));
		let err = validate(&fq, &tiny_geom(Some(other_sha))).unwrap_err();
		assert!(err.contains(CONFIG_SHA) && err.contains(&"f".repeat(64)), "{err}");

		let other_type = anchor("qwen4_moe", CONFIG_SHA);
		let err = validate(&fq, &tiny_geom(Some(other_type))).unwrap_err();
		assert!(err.contains("qwen3_5") && err.contains("qwen4_moe"), "{err}");

		let err = validate(&fq, &tiny_geom(None)).unwrap_err();
		assert!(err.contains("anchor"), "{err}");
		remove(&path);
	}

	#[test]
	fn real_mtp_projections_pass_the_quant_rotation_rules() {
		assert!(validate_quant_rot("mtp.fc.weight", 5120, 10240, 2048, 128, true).is_ok());
		assert!(
			validate_quant_rot("mtp.layers.0.self_attn.q_proj.weight", 12288, 5120, 1024, 128, true).is_ok()
		);
		assert!(
			validate_quant_rot("mtp.layers.0.mlp.gate_proj.weight", 17408, 5120, 1024, 128, true).is_ok()
		);
		assert!(
			validate_quant_rot("mtp.layers.0.mlp.down_proj.weight", 5120, 17408, 128, 128, true).is_ok()
		);
	}

	fn qwen38_dir() -> Option<PathBuf> {
		crate::testsupport::fixture_dir("QWEN38_MODEL_DIR")
	}

	fn build_mtp_v2_folder(
		declared: &TargetAnchor, omit: Option<&str>, override_shape: Option<(&str, [usize; 2])>,
		override_rot_in: Option<(&str, usize)>,
	) -> (Fitq, PathBuf) {
		use crate::fitq::v2::tests::write_valid_v2_folder;
		use std::collections::BTreeMap;

		struct V2Builder<'a> {
			tensors: serde_json::Map<String, Value>,
			parts: BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
			override_shape: Option<(&'a str, [usize; 2])>,
			override_rot_in: Option<(&'a str, usize)>,
			fq4_w: usize,
		}
		impl MtpFixtureSink for V2Builder<'_> {
			fn exact(&mut self, name: &str, shape: &[usize]) {
				let elems: usize = shape.iter().product();
				self.tensors.insert(
					name.into(),
					json!({
						"kind": "exact", "dtype": "BF16", "layer": -1, "role": "mtp",
						"shape": shape, "shard": 0, "parts": {"data": name},
					}),
				);
				self.parts.insert(name.into(), ("BF16".into(), shape.to_vec(), vec![0u8; elems * 2]));
			}
			fn signs(&mut self, name: &str, n: usize, block: usize) {
				let st = format!("{name}.signs");
				self.tensors.insert(
					name.into(),
					json!({
						"kind": "signs", "n": n, "block": block, "layer": -1, "role": "signs",
						"shape": [n], "shard": 0, "parts": {"bits": st},
					}),
				);
				self.parts.insert(st, ("U32".into(), vec![n / 32], vec![0u8; (n / 32) * 4]));
			}
			fn packed(&mut self, name: &str, rows: usize, cols: usize, rot_in: usize, sign_in: &str) {
				let st_os = format!("{name}.out_signs");
				let st_sr = format!("{name}.s_row");
				let st_st = format!("{name}.streams");
				let actual_rot_in = self.override_rot_in.filter(|&(n, _)| n == name).map_or(rot_in, |(_, r)| r);
				let actual_shape =
					self.override_shape.filter(|&(n, _)| n == name).map_or([rows, cols], |(_, s)| s);
				let (sr_rows, st_cols) = (actual_shape[0], actual_shape[1]);
				self.tensors.insert(
					name.into(),
					json!({
						"kind": "packed", "code": "fq4", "effort": "1x", "unit": 0.12019884f32,
						"rot_in": actual_rot_in, "rot_out": 128, "sign_in": sign_in,
						"tile_order": "input_major", "layer": -1, "role": "mtp",
						"shape": actual_shape, "shard": 0,
						"parts": {"out_signs": st_os, "s_row": st_sr, "streams": st_st},
					}),
				);
				self.parts.insert(st_os, ("U32".into(), vec![sr_rows / 32], vec![0u8; (sr_rows / 32) * 4]));
				self.parts.insert(st_sr, ("F32".into(), vec![sr_rows], 1.0f32.to_le_bytes().repeat(sr_rows)));
				self.parts.insert(
					st_st,
					(
						"U32".into(),
						vec![st_cols / 16, sr_rows / 16, self.fq4_w],
						vec![0u8; (st_cols / 16) * (sr_rows / 16) * self.fq4_w * 4],
					),
				);
			}
		}

		let mut b = V2Builder {
			tensors: serde_json::Map::new(),
			parts: BTreeMap::new(),
			override_shape,
			override_rot_in,
			fq4_w: CodeType::from_str_v2("fq4").expect("fq4 code").w,
		};

		populate_mtp_tensors(&mut b, 256, 128);

		if let Some(name) = omit {
			b.tensors.remove(name).expect("fixture tensor to omit exists");
		}
		let mut extra_meta = serde_json::Map::new();
		extra_meta.insert(
			"model".into(),
			json!({
				"model_type": declared.model_type,
				"config_sha256": declared.config_sha256,
			}),
		);
		let dir = std::env::temp_dir().join(format!(
			"mtp_v2_fixture_{}_{}",
			std::process::id(),
			NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
		));
		let _ = fs::remove_dir_all(&dir);
		write_valid_v2_folder(&dir, &extra_meta, b.tensors, &b.parts);
		let fq = Fitq::open(&dir).unwrap();
		(fq, dir)
	}

	#[test]
	fn validates_and_rejects_v2_builtin_mtp_fixtures() {
		let target = anchor("qwen3_5", CONFIG_SHA);

		let (fq, dir) = build_mtp_v2_folder(&target, None, None, None);
		assert_eq!(fq.version, 2);
		validate(&fq, &tiny_geom(Some(target.clone()))).unwrap().expect("v2 mtp block present");
		let _ = fs::remove_dir_all(&dir);

		let (fq, dir) = build_mtp_v2_folder(&target, Some(MTP_PROBE), None, None);
		let err = validate(&fq, &tiny_geom(Some(target.clone()))).unwrap_err();
		assert!(err.contains(MTP_PROBE), "{err}");
		let _ = fs::remove_dir_all(&dir);

		let missing = "mtp.layers.0.self_attn.k_proj.weight";
		let (fq, dir) = build_mtp_v2_folder(&target, Some(missing), None, None);
		let err = validate(&fq, &tiny_geom(Some(target.clone()))).unwrap_err();
		assert!(err.contains(missing), "{err}");
		let _ = fs::remove_dir_all(&dir);

		let bad_shape = "mtp.layers.0.mlp.up_proj.weight";
		let (fq, dir) = build_mtp_v2_folder(&target, None, Some((bad_shape, [INTER, 2 * HIDDEN])), None);
		let err = validate(&fq, &tiny_geom(Some(target.clone()))).unwrap_err();
		assert!(err.contains(bad_shape), "{err}");
		let _ = fs::remove_dir_all(&dir);

		let (fq, dir) = build_mtp_v2_folder(&target, None, None, None);
		let other = anchor("qwen3_5", &"f".repeat(64));
		let err = validate(&fq, &tiny_geom(Some(other))).unwrap_err();
		assert!(err.contains(CONFIG_SHA), "{err}");
		let _ = fs::remove_dir_all(&dir);

		let dir = std::env::temp_dir().join(format!(
			"mtp_v2_empty_{}_{}",
			std::process::id(),
			NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed)
		));
		let _ = fs::remove_dir_all(&dir);
		crate::fitq::v2::tests::write_valid_v2_folder(
			&dir,
			&serde_json::Map::new(),
			serde_json::Map::new(),
			&std::collections::BTreeMap::new(),
		);
		let fq = Fitq::open(&dir).unwrap();
		assert!(validate(&fq, &tiny_geom(None)).unwrap().is_none());
		let _ = fs::remove_dir_all(&dir);
	}

	#[test]
	fn qwen38_27b_mtp_header_validates() {
		let Some(dir) = qwen38_dir() else {
			eprintln!("skipping: set $QWEN38_MODEL_DIR to the Qwen3.8-27B-FITQ directory");
			return;
		};
		if !dir.join("model.fitq").exists() && !dir.join("fitq_manifest.json").exists() {
			return;
		}
		let fq = Fitq::open(&dir).expect("open Qwen3.8-27B-FITQ");
		let geom = QwenGeom::from_config_and_fitq(&dir, &fq, PlePlacement::Vram).expect("geom");
		validate(&fq, &geom).expect("validate built-in mtp").expect("checkpoint carries mtp.* tensors");
	}

	#[test]
	#[ignore = "requires a ROCm GPU and the local Qwen3.8-27B-FITQ checkpoint"]
	fn qwen38_27b_builtin_mtp_block_loads() {
		let dir = qwen38_dir().expect("qwen38_27b_builtin_mtp_block_loads: set $QWEN38_MODEL_DIR");
		let fq = Fitq::open(&dir).expect("open Qwen3.8-27B-FITQ");
		let geom = QwenGeom::from_config_and_fitq(&dir, &fq, PlePlacement::Vram).expect("geom");
		validate(&fq, &geom).expect("validate built-in mtp").expect("checkpoint carries mtp.* tensors");

		let n_dev = crate::hip::init();
		assert!(n_dev >= 1, "need at least one ROCm GPU");
		crate::hip::set_device(0);
		let s = crate::hip::stream_create();
		let plan = ShardPlan::new(&geom, 1, 0).expect("TP=1 shard plan");
		let block = load_mtp_block(&fq, &geom, &plan, s)
			.expect("load built-in mtp block")
			.expect("checkpoint carries mtp.* tensors");
		assert_eq!(block.fc.rows(), geom.hidden);
		assert_eq!(block.layer.attn.q_proj.rows(), plan.hq_local * 2 * geom.head_dim);
		assert_eq!(block.layer.mlp.inter_local, plan.dense_inter_len());
		crate::hip::sync(s);
		drop(block);
		// SAFETY: `s` was synced above and every device allocation that used it has dropped.
		unsafe { crate::hip::stream_destroy(s) };
	}
}

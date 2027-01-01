//! Geometry-driven tensor-parallel weight loader for Qwen-family FITQ containers.

pub(super) mod moe;
pub mod mtp;
pub(super) mod plain8;
pub(crate) use plain8::{load_drafter_linear, load_lm_head_hot_rows};
#[cfg(test)]
pub(crate) use plain8::{packed_streams_col_slice_major, packed_streams_row_slice_major};
pub(super) mod ple;

use moe::load_moe;
use plain8::{
	load_paired_proj, load_plain8_dual, load_plain8_full, load_proj_cols, load_proj_concat_rows,
	load_proj_rows, upload_bf16_concat_rows,
};
use ple::{load_ple, load_ple_host_table};

use std::sync::Arc;

use crate::fitq::{Fitq, RecordKind, Span, TensorRec};
use crate::hip::{self, DevBuf, HostMappedBuf, Stream};
use crate::qwen::PLE_HEADS;
use crate::qwen::geom::{AttnKind, FfnKind, PlePlacement, QwenGeom, ResidualKind, ShardPlan};

pub struct ExactDev {
	pub w: DevBuf<u16>,
	pub rows: usize,
	pub cols: usize,
}

/// Per-row scale table: FP16 in container v1, FP32 in v2.
pub enum SRowDev {
	F16(DevBuf<u16>),
	F32(DevBuf<f32>),
}

impl SRowDev {
	pub fn ptr_u16(&self) -> *const u16 {
		match self {
			Self::F16(d) => d.ptr(),
			Self::F32(_) => unreachable!("FP32 s_row read as FP16"),
		}
	}

	pub fn ptr_f32(&self) -> *const f32 {
		match self {
			Self::F32(d) => d.ptr(),
			Self::F16(_) => unreachable!("FP16 s_row read as FP32"),
		}
	}

	/// # Safety
	/// All pointers must be valid device pointers on `s`'s device matching the kernel dimensions.
	#[allow(clippy::too_many_arguments)]
	pub unsafe fn plain8_tiled_had128(
		&self, s: Stream, u8_w: *const u8, x: *const f32, sign_in: *const u32, y: *mut f32, rows: i64,
		cols: i32, b: i32, y_stride: i32,
	) {
		// SAFETY: caller guarantees valid device buffers and matching dimensions.
		unsafe {
			match self {
				Self::F32(d) => {
					hip::fk_plain8_tiled_had128_f32(s, u8_w, d.ptr(), x, sign_in, y, rows, cols, b, y_stride)
				}
				Self::F16(d) => {
					hip::fk_plain8_tiled_had128(s, u8_w, d.ptr(), x, sign_in, y, rows, cols, b, y_stride)
				}
			}
		}
	}

	/// # Safety
	/// All pointers must be valid device pointers on `s`'s device matching the kernel dimensions.
	#[allow(clippy::too_many_arguments)]
	pub unsafe fn plain8_tiled(
		&self, s: Stream, u8_w: *const u8, xq: *const i8, xd: *const f32, xs: i32, row_off: i32,
		y: *mut f32, rows: i64, cols: i32, b: i32, y_stride: i32,
	) {
		// SAFETY: caller guarantees valid device buffers and matching dimensions.
		unsafe {
			match self {
				Self::F32(d) => {
					hip::fk_plain8_tiled_f32(s, u8_w, d.ptr(), xq, xd, xs, row_off, y, rows, cols, b, y_stride)
				}
				Self::F16(d) => {
					hip::fk_plain8_tiled(s, u8_w, d.ptr(), xq, xd, xs, row_off, y, rows, cols, b, y_stride)
				}
			}
		}
	}

	/// # Safety
	/// All pointers must be valid device pointers on `s`'s device matching the kernel dimensions.
	#[allow(clippy::too_many_arguments)]
	pub unsafe fn plain8_tiled_m64(
		&self, s: Stream, u8_w: *const u8, xq: *const i8, xd: *const f32, xs: i32, row_off: i32,
		y: *mut f32, rows: i64, cols: i32, b: i32, y_stride: i32,
	) {
		// SAFETY: caller guarantees valid device buffers and matching dimensions.
		unsafe {
			match self {
				Self::F32(d) => {
					hip::fk_plain8_tiled_m64_f32(s, u8_w, d.ptr(), xq, xd, xs, row_off, y, rows, cols, b, y_stride)
				}
				Self::F16(d) => {
					hip::fk_plain8_tiled_m64(s, u8_w, d.ptr(), xq, xd, xs, row_off, y, rows, cols, b, y_stride)
				}
			}
		}
	}

	/// # Safety
	/// All pointers must be valid device pointers on `s`'s device matching the kernel dimensions.
	#[allow(clippy::too_many_arguments)]
	pub unsafe fn plain8_sdot4(
		&self, s: Stream, u8_w: *const u8, xq: *const i8, xd: *const f32, xs: i32, y: *mut f32,
		rows: i32, cols: i32, b: i32, y_stride: i32,
	) {
		// SAFETY: caller guarantees valid device buffers and matching dimensions.
		unsafe {
			match self {
				Self::F32(d) => {
					hip::fk_plain8_sdot4_f32(s, u8_w, d.ptr(), xq, xd, xs, y, rows, cols, b, y_stride)
				}
				Self::F16(d) => hip::fk_plain8_sdot4(s, u8_w, d.ptr(), xq, xd, xs, y, rows, cols, b, y_stride),
			}
		}
	}

	/// # Safety
	/// All pointers must be valid device pointers on `s`'s device matching the kernel dimensions.
	#[allow(clippy::too_many_arguments)]
	pub unsafe fn hc_up_combine(
		&self, s: Stream, u8_w: *const u8, out_signs: *const u32, xq: *const i8, xd: *const f32, xs: i32,
		hc_normed: *const f32, mixed: *mut f32, h: i32, hc_rank: i32, b: i32,
	) {
		// SAFETY: caller guarantees valid device buffers and matching dimensions.
		unsafe {
			match self {
				Self::F32(d) => hip::fk_hc_up_combine_f32(
					s,
					u8_w,
					d.ptr(),
					out_signs,
					xq,
					xd,
					xs,
					hc_normed,
					mixed,
					h,
					hc_rank,
					b,
				),
				Self::F16(d) => {
					hip::fk_hc_up_combine(s, u8_w, d.ptr(), out_signs, xq, xd, xs, hc_normed, mixed, h, hc_rank, b)
				}
			}
		}
	}

	/// # Safety
	/// All pointers must be valid device pointers on `s`'s device matching the kernel dimensions.
	#[allow(clippy::too_many_arguments)]
	pub unsafe fn hc_lora_up_combine(
		&self, s: Stream, u8_w: *const u8, out_signs: *const u32, hc_lora: *const f32,
		down_sout: *const u32, up_sin: *const u32, hc_normed: *const f32, mixed: *mut f32, h: i32,
		hc_rank: i32, b: i32, q_sign: *const u32, q_xq: *mut i8, q_xd: *mut f32, q_xtot: *mut f32,
		q_xs: i32, quant_done: *mut u32, spin: i32, err: *mut i32,
	) -> i32 {
		// SAFETY: caller guarantees valid device buffers and matching dimensions.
		unsafe {
			match self {
				Self::F32(d) => hip::fk_hc_lora_up_combine_f32(
					s,
					u8_w,
					d.ptr(),
					out_signs,
					hc_lora,
					down_sout,
					up_sin,
					hc_normed,
					mixed,
					h,
					hc_rank,
					b,
					q_sign,
					q_xq,
					q_xd,
					q_xtot,
					q_xs,
					quant_done,
					spin,
					err,
				),
				Self::F16(d) => hip::fk_hc_lora_up_combine(
					s,
					u8_w,
					d.ptr(),
					out_signs,
					hc_lora,
					down_sout,
					up_sin,
					hc_normed,
					mixed,
					h,
					hc_rank,
					b,
					q_sign,
					q_xq,
					q_xd,
					q_xtot,
					q_xs,
					quant_done,
					spin,
					err,
				),
			}
		}
	}

	/// # Safety
	/// All pointers must be valid device pointers on `s`'s device matching the kernel dimensions,
	/// and `self` (`w_down.s_row`) and `up_srow` (`w_up.s_row`) must share the same precision.
	#[allow(clippy::too_many_arguments)]
	pub unsafe fn hc_du_combine(
		&self, up_srow: &Self, s: Stream, h4: *mut f32, hc_norm: *const u16, w_inject: *const u16,
		down_sin: *const u32, hc_normed: *mut f32, hc_inj: *mut f32, xq: *mut i8, xd: *mut f32, xs: i32,
		own_out: *const f32, bf16_scratch: *const u64, bf16_flags: *const u64, bf16_recv_seq: *mut u32,
		rank_idx: i32, tp: i32, b: i32, spin: i32, err: *mut i32, down_u8: *const u8, hc_lora: *mut f32,
		hc_rank: i32, hc_dim: i32, hc_down_ready: *mut u32, hc_down_produced: *mut u32,
		hc_down_consumed: *mut u32, hc_lora_done: *mut u32, hc_lora_ack: *mut u32, up_u8: *const u8,
		up_sout: *const u32, down_sout: *const u32, up_sin: *const u32, p_sout: *const u32, p_had: i32,
		push_own: *mut f32, bf16_push_seq: *mut u32, bf16_arrival: *mut u32, bf16_row_hash: *mut u32,
		peer0_scratch: *mut u64, peer0_flags: *mut u64, peer1_scratch: *mut u64, peer1_flags: *mut u64,
		p_on: i32, mixed: *mut f32, h: i32, q_sign: *const u32, q_xq: *mut i8, q_xd: *mut f32,
		q_xtot: *mut f32, q_xs: i32, quant_done: *mut u32,
	) -> i32 {
		// SAFETY: caller guarantees valid device buffers and matching dimensions.
		unsafe {
			match (self, up_srow) {
				(Self::F32(ds), Self::F32(us)) => hip::fk_hc_du_combine_f32(
					s,
					h4,
					hc_norm,
					w_inject,
					down_sin,
					hc_normed,
					hc_inj,
					xq,
					xd,
					xs,
					own_out,
					bf16_scratch,
					bf16_flags,
					bf16_recv_seq,
					rank_idx,
					tp,
					b,
					spin,
					err,
					down_u8,
					ds.ptr(),
					hc_lora,
					hc_rank,
					hc_dim,
					hc_down_ready,
					hc_down_produced,
					hc_down_consumed,
					hc_lora_done,
					hc_lora_ack,
					up_u8,
					us.ptr(),
					up_sout,
					down_sout,
					up_sin,
					p_sout,
					p_had,
					push_own,
					bf16_push_seq,
					bf16_arrival,
					bf16_row_hash,
					peer0_scratch,
					peer0_flags,
					peer1_scratch,
					peer1_flags,
					p_on,
					mixed,
					h,
					q_sign,
					q_xq,
					q_xd,
					q_xtot,
					q_xs,
					quant_done,
				),
				(Self::F16(ds), Self::F16(us)) => hip::fk_hc_du_combine(
					s,
					h4,
					hc_norm,
					w_inject,
					down_sin,
					hc_normed,
					hc_inj,
					xq,
					xd,
					xs,
					own_out,
					bf16_scratch,
					bf16_flags,
					bf16_recv_seq,
					rank_idx,
					tp,
					b,
					spin,
					err,
					down_u8,
					ds.ptr(),
					hc_lora,
					hc_rank,
					hc_dim,
					hc_down_ready,
					hc_down_produced,
					hc_down_consumed,
					hc_lora_done,
					hc_lora_ack,
					up_u8,
					us.ptr(),
					up_sout,
					down_sout,
					up_sin,
					p_sout,
					p_had,
					push_own,
					bf16_push_seq,
					bf16_arrival,
					bf16_row_hash,
					peer0_scratch,
					peer0_flags,
					peer1_scratch,
					peer1_flags,
					p_on,
					mixed,
					h,
					q_sign,
					q_xq,
					q_xd,
					q_xtot,
					q_xs,
					quant_done,
				),
				_ => unreachable!("HC w_down and w_up s_row precisions must match"),
			}
		}
	}
}

pub struct Plain8Dev {
	pub u8_w: DevBuf<u8>,
	pub s_row: SRowDev,
	pub sign_in: Option<DevBuf<u32>>,
	pub out_signs: Option<DevBuf<u32>>,
	pub rows: usize,
	pub cols: usize,
	pub rot_in: usize,
	pub rot_out: usize,
}

pub struct PackedDev {
	pub is_t6: bool,
	/// Device decoder id for `fq` codes; `None` for v1 `t4`/`t6`.
	pub fq_id: Option<i32>,
	pub streams: DevBuf<u32>,
	pub s_row: SRowDev,
	pub unit: f32,
	pub sign_in: Option<DevBuf<u32>>,
	pub out_signs: Option<DevBuf<u32>>,
	pub rows: usize,
	pub cols: usize,
	pub rot_in: usize,
	pub rot_out: usize,
}

pub enum ProjDev {
	Exact(ExactDev),
	Plain8(Plain8Dev),
	Packed(PackedDev),
}

impl ProjDev {
	pub fn rows(&self) -> usize {
		match self {
			Self::Exact(w) => w.rows,
			Self::Plain8(w) => w.rows,
			Self::Packed(w) => w.rows,
		}
	}
}

pub enum PairedProj {
	Concat(ProjDev),
	Split { first: Box<ProjDev>, second: Box<ProjDev> },
}

pub struct HcWeights {
	pub hc_norm: DevBuf<u16>,
	pub w_down: Plain8Dev,
	pub w_down_tiled: DevBuf<u8>,
	pub w_up: Plain8Dev,
	pub w_up_tiled: DevBuf<u8>,
	pub w_inject: DevBuf<u16>,
}

pub enum ResidualWeights {
	HyperConn(Box<HcWeights>),
	RmsNorm(DevBuf<u16>),
}

pub struct FinalHcWeights {
	pub hc_norm: DevBuf<u16>,
	pub w_down: DevBuf<u16>,
	pub w_up: DevBuf<u16>,
}

pub enum FinalNormWeights {
	HyperConn(FinalHcWeights),
	RmsNorm(DevBuf<u16>),
}

/// Row storage of the n-gram PLE table: `t4` packed rows (container v1) or `int8row` rows (v2).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PleTableKind {
	PackedT4,
	Int8Row,
}

pub enum PleHostRows {
	PackedT4(Vec<HostMappedBuf<u32>>),
	Int8Row(Vec<HostMappedBuf<u8>>),
}

pub enum PleVramRows {
	PackedT4 { _streams: Vec<DevBuf<u32>> },
	Int8Row { _rows: Vec<DevBuf<u8>> },
}

pub struct PleHostTable {
	pub unit: f32,
	pub rows: PleHostRows,
	pub scales: Vec<HostMappedBuf<u16>>,
}

pub enum PleStorage {
	Vram { _rows: PleVramRows, _scales: Vec<DevBuf<u16>> },
	HostMapped { _table: Arc<PleHostTable> },
}

pub struct PleWeights {
	pub kind: PleTableKind,
	pub shard_base: usize,
	pub n_local_shards: usize,
	pub needs_allreduce: bool,
	pub unit: f32,
	pub _storage: PleStorage,
	pub shard_rows_ptrs: DevBuf<u64>,
	pub shard_scales_ptrs: DevBuf<u64>,
	pub key_proj: Plain8Dev,
	pub value_proj: Plain8Dev,
	pub norm_key: DevBuf<u16>,
	pub norm_query: DevBuf<u16>,
	pub norm_conv: DevBuf<u16>,
	pub conv1d: DevBuf<u16>,
}

pub struct GdnWeights {
	pub hk_local: usize,
	pub hv_local: usize,
	pub in_proj_qkvz: ProjDev,
	pub in_proj_ab: DevBuf<u16>,
	pub conv1d: DevBuf<u16>,
	pub a_log: DevBuf<u16>,
	pub dt_bias: DevBuf<u16>,
	pub norm_w: DevBuf<u16>,
	pub out_proj: ProjDev,
}

pub struct QsaIndexerWeights {
	pub qk_proj: ProjDev,
	pub q_norm: DevBuf<u16>,
	pub k_norm: DevBuf<u16>,
}

pub struct FullAttnWeights {
	pub hq_local: usize,
	pub hkv_local: usize,
	pub q_head_start: usize,
	pub kv_head_start: usize,
	pub kv_group_size: usize,
	pub q_proj: ProjDev,
	pub kv_proj: PairedProj,
	pub q_norm: DevBuf<u16>,
	pub k_norm: DevBuf<u16>,
	pub o_proj: ProjDev,
	pub indexer: Option<Box<QsaIndexerWeights>>,
}

pub enum AttnWeights {
	Gdn(GdnWeights),
	Full(FullAttnWeights),
}

pub struct SharedExpertV2Weights {
	pub gate_up: PairedProj,
	pub down: ProjDev,
}

pub struct SharedExpertWeights {
	pub inter_local: usize,
	pub gate_u8: DevBuf<u8>,
	pub gate_srow: DevBuf<u16>,
	pub up_u8: DevBuf<u8>,
	pub up_srow: DevBuf<u16>,
	pub down_u8: DevBuf<u8>,
	pub down_srow: DevBuf<u16>,
	pub down_rot_in_128: bool,
	pub gate_proj: DevBuf<u16>,
	pub v2: Option<SharedExpertV2Weights>,
}

pub struct MoeV2Weights {
	pub gu_fq_id: DevBuf<i32>,
	pub down_fq_id: DevBuf<i32>,
	pub gu_srow: DevBuf<f32>,
	pub down_srow: DevBuf<f32>,
	pub gu_rot_out: usize,
	pub down_rot_out: usize,
}

pub struct MoeWeights {
	pub router: DevBuf<u16>,
	pub expert_offset: usize,
	pub n_local_experts: usize,
	pub inter_local: usize,
	pub gu_rot_in: usize,
	pub down_rot_in: usize,
	pub gu_sign_in: DevBuf<u32>,
	pub gu_streams: DevBuf<u32>,
	pub gu_word_off: DevBuf<i64>,
	pub gu_is_t6: DevBuf<u8>,
	pub gu_srow: DevBuf<u16>,
	pub gu_units: DevBuf<f32>,
	pub gu_out_signs: DevBuf<u32>,
	pub down_in_signs: DevBuf<u32>,
	pub down_streams: DevBuf<u32>,
	pub down_word_off: DevBuf<i64>,
	pub down_is_t6: DevBuf<u8>,
	pub down_srow: DevBuf<u16>,
	pub down_units: DevBuf<f32>,
	pub down_out_signs: DevBuf<u32>,
	pub shared: Option<Box<SharedExpertWeights>>,
	pub v2: Option<MoeV2Weights>,
}

pub struct DenseSwiGluWeights {
	pub inter_local: usize,
	pub gate_up: PairedProj,
	pub down: ProjDev,
}

pub enum FfnWeights {
	Moe(MoeWeights),
	DenseSwiGlu(DenseSwiGluWeights),
}

pub struct LayerWeights {
	pub ple: Option<PleWeights>,
	pub attn_res: ResidualWeights,
	pub attn: AttnWeights,
	pub mlp_res: ResidualWeights,
	pub ffn: FfnWeights,
}

pub struct QwenRankWeights {
	pub vocab0: usize,
	pub vocab_n: usize,
	pub embed_u8: DevBuf<u8>,
	pub embed_scale: DevBuf<u16>,
	pub layers: Vec<LayerWeights>,
	pub final_norm: FinalNormWeights,
	pub lm_head: ProjDev,
	#[expect(dead_code, reason = "loaded now; wired into the decode loop in the follow-up")]
	pub mtp: Option<mtp::MtpBlock>,
}

pub struct PleHashMeta {
	pub mult: [i64; 3],
	pub sizes: [i64; PLE_HEADS],
	pub offs: [i64; PLE_HEADS],
}

pub fn load_ple_hash_meta_at(
	fq: &Fitq, prefix: &str, ple_layer: usize,
) -> Result<PleHashMeta, String> {
	let base = format!("{prefix}layers.{ple_layer}.ple.ple_embedding.");
	let mult_v = fq.decode_i64(&format!("{base}layer_multipliers"))?;
	let sizes_v = fq.decode_i64(&format!("{base}ngram_heads_vocab_sizes"))?;
	let offs_v = fq.decode_i64(&format!("{base}ngram_heads_offsets"))?;
	Ok(PleHashMeta {
		mult: mult_v.try_into().map_err(|_| "layer_multipliers len != 3")?,
		sizes: sizes_v.try_into().map_err(|_| "ngram_heads_vocab_sizes len != 16")?,
		offs: offs_v.try_into().map_err(|_| "ngram_heads_offsets len != 16")?,
	})
}

fn bytes_to_u16(raw: &[u8]) -> Vec<u16> {
	raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect()
}

fn bytes_to_u32(raw: &[u8]) -> Vec<u32> {
	raw.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect()
}

/// Row count and flattened column width of a `[rows, cols…]` record. Rank-3 tensors
/// such as `conv1d.weight` `[channels, 1, k]` flatten to `[channels, k]`; a 1-D
/// `[rows]` record such as `A_log` reads as `[rows, 1]`.
fn shape2(rec: &TensorRec, name: &str) -> Result<(usize, usize), String> {
	match rec.shape.split_first() {
		Some((rows, rest)) => Ok((*rows, rest.iter().product::<usize>().max(1))),
		None => Err(format!("{name}: empty shape")),
	}
}

/// Reject a record whose declared shape cannot supply the rows/cols a shard plan slices.
fn check_2d(rec: &TensorRec, name: &str, need_rows: usize, cols: usize) -> Result<(), String> {
	let (rows, got_cols) = shape2(rec, name)?;
	if got_cols != cols || rows < need_rows {
		return Err(format!("{name}: shape {:?} cannot supply [{need_rows}, {cols}]", rec.shape));
	}
	Ok(())
}

/// Bounds-checked slice so a malformed container returns an error, not a panic.
pub(super) fn slice<'a, T>(
	v: &'a [T], r: std::ops::Range<usize>, name: &str, what: &str,
) -> Result<&'a [T], String> {
	v.get(r.clone())
		.ok_or_else(|| format!("{name}: {what} needs [{}, {}), record holds {}", r.start, r.end, v.len()))
}

pub(super) fn expect_len(span: &Span, want: usize, name: &str, what: &str) -> Result<(), String> {
	if span.len != want {
		return Err(format!("{name}: {what} holds {} bytes, geometry needs {want}", span.len));
	}
	Ok(())
}

pub(super) fn read_exact_bf16(fq: &Fitq, name: &str) -> Result<Vec<u16>, String> {
	let rec = fq.get(name)?;
	let RecordKind::Exact { dtype, data } = &rec.kind else {
		return Err(format!("{name}: expected exact BF16"));
	};
	if dtype != "BF16" {
		return Err(format!("{name}: expected BF16, got {dtype}"));
	}
	let raw = fq.read_span(*data).map_err(|e| format!("{name}: {e}"))?;
	let elems: usize = rec.shape.iter().product::<usize>().max(1);
	if raw.len() != elems * 2 {
		return Err(format!("{name}: {} BF16 bytes for shape {:?}", raw.len(), rec.shape));
	}
	Ok(bytes_to_u16(&raw))
}

pub(super) fn upload_bf16(fq: &Fitq, name: &str, s: Stream) -> Result<DevBuf<u16>, String> {
	Ok(DevBuf::from_slice(&read_exact_bf16(fq, name)?, s))
}

pub(super) fn upload_bf16_rows(
	fq: &Fitq, name: &str, row_ranges: &[(usize, usize)], cols: usize, s: Stream,
) -> Result<DevBuf<u16>, String> {
	let need_rows = row_ranges.iter().map(|&(_, b)| b).max().unwrap_or(0);
	check_2d(fq.get(name)?, name, need_rows, cols)?;
	let full = read_exact_bf16(fq, name)?;
	let total_rows: usize = row_ranges.iter().map(|(a, b)| b - a).sum();
	let mut out = Vec::with_capacity(total_rows * cols);
	for &(r0, r1) in row_ranges {
		out.extend_from_slice(slice(&full, r0 * cols..r1 * cols, name, "row range")?);
	}
	Ok(DevBuf::from_slice(&out, s))
}

#[allow(dead_code)]
pub(super) fn upload_bf16_cols(
	fq: &Fitq, name: &str, rows: usize, cols: usize, c0: usize, c1: usize, s: Stream,
) -> Result<DevBuf<u16>, String> {
	check_2d(fq.get(name)?, name, rows, cols)?;
	if c1 < c0 || c1 > cols {
		return Err(format!("{name}: column cut [{c0}..{c1}] outside {cols}"));
	}
	let full = read_exact_bf16(fq, name)?;
	let sub_c = c1 - c0;
	let mut out = Vec::with_capacity(rows * sub_c);
	for r in 0..rows {
		out.extend_from_slice(slice(&full, r * cols + c0..r * cols + c1, name, "column cut")?);
	}
	Ok(DevBuf::from_slice(&out, s))
}

pub(super) fn read_signs_u32(fq: &Fitq, name: &str) -> Result<Vec<u32>, String> {
	let rec = fq.get(name)?;
	let RecordKind::Signs { bits, .. } = &rec.kind else {
		return Err(format!("{name}: expected signs"));
	};
	let raw = fq.read_span(*bits).map_err(|e| format!("{name}: {e}"))?;
	Ok(bytes_to_u32(&raw))
}

pub(super) fn read_span_u32(fq: &Fitq, span: Span, ctx: &str) -> Result<Vec<u32>, String> {
	let raw = fq.read_span(span).map_err(|e| format!("{ctx}: {e}"))?;
	Ok(bytes_to_u32(&raw))
}

pub(super) fn read_span_u16(fq: &Fitq, span: Span, ctx: &str) -> Result<Vec<u16>, String> {
	let raw = fq.read_span(span).map_err(|e| format!("{ctx}: {e}"))?;
	Ok(bytes_to_u16(&raw))
}

pub(super) enum SRowVec {
	U16(Vec<u16>),
	F32(Vec<f32>),
}

impl SRowVec {
	pub fn slice(&self, range: std::ops::Range<usize>, ctx: &str) -> Result<Self, String> {
		match self {
			Self::U16(v) => Ok(Self::U16(slice(v, range, ctx, "s_row rows")?.to_vec())),
			Self::F32(v) => Ok(Self::F32(slice(v, range, ctx, "s_row rows")?.to_vec())),
		}
	}

	pub fn gather(&self, indices: &[u32], ctx: &str) -> Result<Self, String> {
		match self {
			Self::U16(v) => {
				let mut out = Vec::with_capacity(indices.len());
				for &id in indices {
					let &val =
						v.get(id as usize).ok_or_else(|| format!("{ctx}: s_row index {id} out of bounds"))?;
					out.push(val);
				}
				Ok(Self::U16(out))
			}
			Self::F32(v) => {
				let mut out = Vec::with_capacity(indices.len());
				for &id in indices {
					let &val =
						v.get(id as usize).ok_or_else(|| format!("{ctx}: s_row index {id} out of bounds"))?;
					out.push(val);
				}
				Ok(Self::F32(out))
			}
		}
	}

	pub fn merge(parts: Vec<Self>) -> Result<Self, String> {
		let mut iter = parts.into_iter();
		let first = iter.next().ok_or_else(|| "s_row merge needs at least one part".to_string())?;
		match first {
			Self::U16(mut acc) => {
				for part in iter {
					match part {
						Self::U16(v) => acc.extend_from_slice(&v),
						Self::F32(_) => return Err("s_row merge mixes FP16 and FP32".to_string()),
					}
				}
				Ok(Self::U16(acc))
			}
			Self::F32(mut acc) => {
				for part in iter {
					match part {
						Self::F32(v) => acc.extend_from_slice(&v),
						Self::U16(_) => return Err("s_row merge mixes FP16 and FP32".to_string()),
					}
				}
				Ok(Self::F32(acc))
			}
		}
	}

	pub fn upload(self, s: Stream) -> SRowDev {
		match self {
			Self::U16(v) => SRowDev::F16(DevBuf::from_slice(&v, s)),
			Self::F32(v) => SRowDev::F32(DevBuf::from_slice(&v, s)),
		}
	}
}

pub(super) fn read_s_row(fq: &Fitq, span: Span, ctx: &str, rows: usize) -> Result<SRowVec, String> {
	if fq.version == 2 {
		if span.len != rows * 4 {
			return Err(format!(
				"{ctx}: s_row has {} bytes, expected {} for {rows} rows",
				span.len,
				rows * 4
			));
		}
		let raw = fq.read_span(span).map_err(|e| format!("{ctx}: {e}"))?;
		Ok(SRowVec::F32(raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect()))
	} else {
		if span.len != rows * 2 {
			return Err(format!(
				"{ctx}: s_row has {} bytes, expected {} for {rows} rows",
				span.len,
				rows * 2
			));
		}
		Ok(SRowVec::U16(read_span_u16(fq, span, ctx)?))
	}
}

pub(super) fn pack_plain8_tiled(u8_rm: &[u8], rows: usize, cols: usize) -> Result<Vec<u8>, String> {
	if !rows.is_multiple_of(16) || !cols.is_multiple_of(32) {
		return Err(format!(
			"plain8 tile needs 16-aligned rows and 32-aligned cols, got [{rows}, {cols}]"
		));
	}
	if u8_rm.len() != rows * cols {
		return Err(format!("plain8 body holds {} bytes for [{rows}, {cols}]", u8_rm.len()));
	}
	let ntr = rows / 16;
	let nb = cols / 32;
	let mut out = vec![0u8; rows * cols];
	for tile in 0..ntr {
		for blk in 0..nb {
			let dst_base = (tile * nb + blk) * 512;
			for lane in 0..32 {
				let lo = lane & 15;
				let hi = lane >> 4;
				let src = (tile * 16 + lo) * cols + blk * 32 + hi * 8;
				let dst = dst_base + lane * 16;
				for i in 0..8 {
					out[dst + i] = u8_rm[src + i] ^ 0x80;
					out[dst + 8 + i] = u8_rm[src + 16 + i] ^ 0x80;
				}
			}
		}
	}
	Ok(out)
}

fn load_hc(fq: &Fitq, prefix: &str, s: Stream) -> Result<HcWeights, String> {
	let (w_down, w_down_tiled) =
		load_plain8_dual(fq, &format!("{prefix}input_mix_weight_down.weight"), true, s)?;
	let (w_up, w_up_tiled) =
		load_plain8_dual(fq, &format!("{prefix}input_mix_weight_up.weight"), true, s)?;
	Ok(HcWeights {
		hc_norm: upload_bf16(fq, &format!("{prefix}hc_norm.weight"), s)?,
		w_down,
		w_down_tiled,
		w_up,
		w_up_tiled,
		w_inject: upload_bf16(fq, &format!("{prefix}block_inject_weight.weight"), s)?,
	})
}

fn load_gdn(
	fq: &Fitq, l: usize, geom: &QwenGeom, plan: &ShardPlan, s: Stream,
) -> Result<GdnWeights, String> {
	let p = format!("{}layers.{l}.linear_attn.", geom.tensor_prefix);
	let hk = geom.gdn_hk;
	let hd = geom.gdn_d;
	let hk_local = plan.gdn_hk_local;
	let hv_local = plan.gdn_hv_local;
	let k0 = plan.gdn_hk_start * hd;
	let k1 = k0 + hk_local * hd;
	let v0 = plan.gdn_hv_start * hd;
	let v1 = v0 + hv_local * hd;

	let qkv_ranges = [(k0, k1), (hk * hd + k0, hk * hd + k1), (2 * hk * hd + v0, 2 * hk * hd + v1)];
	let z_ranges = [(v0, v1)];
	let vh0 = plan.gdn_hv_start;
	let vh1 = vh0 + hv_local;

	let qkv_name = format!("{p}in_proj_qkv.weight");
	let z_name = format!("{p}in_proj_z.weight");
	let a_name = format!("{p}in_proj_a.weight");
	let b_name = format!("{p}in_proj_b.weight");

	Ok(GdnWeights {
		hk_local,
		hv_local,
		in_proj_qkvz: load_proj_concat_rows(
			fq,
			&[(&qkv_name, &qkv_ranges), (&z_name, &z_ranges)],
			geom.hidden,
			s,
		)?,
		in_proj_ab: upload_bf16_concat_rows(
			fq,
			&[(&a_name, vh0, vh1), (&b_name, vh0, vh1)],
			geom.hidden,
			s,
		)?,
		conv1d: upload_bf16_rows(fq, &format!("{p}conv1d.weight"), &qkv_ranges, geom.gdn_conv_k, s)?,
		a_log: upload_bf16_rows(fq, &format!("{p}A_log"), &[(vh0, vh1)], 1, s)?,
		dt_bias: upload_bf16_rows(fq, &format!("{p}dt_bias"), &[(vh0, vh1)], 1, s)?,
		norm_w: upload_bf16(fq, &format!("{p}norm.weight"), s)?,
		out_proj: load_proj_cols(fq, &format!("{p}out_proj.weight"), v0, v1, s)?,
	})
}

fn load_full_attn(
	fq: &Fitq, prefix: &str, geom: &QwenGeom, plan: &ShardPlan, s: Stream,
) -> Result<FullAttnWeights, String> {
	let p = prefix;
	let d = geom.head_dim;
	let hq_local = plan.hq_local;
	let hkv_local = plan.hkv_local;
	let qg0 = plan.hq_start * (2 * d);
	let qg1 = qg0 + hq_local * (2 * d);
	let kv0 = plan.hkv_start * d;
	let kv1 = kv0 + hkv_local * d;
	let o0 = plan.hq_start * d;
	let o1 = o0 + hq_local * d;

	let k_name = format!("{p}k_proj.weight");
	let v_name = format!("{p}v_proj.weight");

	let indexer = match geom.attn {
		AttnKind::Qsa { .. } => {
			let qk_name = format!("{p}indexer.index_qk_proj.weight");
			let qk_rows = shape2(fq.get(&qk_name)?, &qk_name)?.0;
			Some(Box::new(QsaIndexerWeights {
				qk_proj: load_proj_rows(fq, &qk_name, &[(0, qk_rows)], geom.hidden, true, s)?,
				q_norm: upload_bf16(fq, &format!("{p}indexer.q_layernorm.weight"), s)?,
				k_norm: upload_bf16(fq, &format!("{p}indexer.k_layernorm.weight"), s)?,
			}))
		}
		AttnKind::DenseGqa => None,
	};

	Ok(FullAttnWeights {
		hq_local,
		hkv_local,
		q_head_start: plan.hq_start,
		kv_head_start: plan.hkv_start,
		kv_group_size: plan.kv_group_size,
		q_proj: load_proj_rows(fq, &format!("{p}q_proj.weight"), &[(qg0, qg1)], geom.hidden, true, s)?,
		kv_proj: load_paired_proj(fq, &k_name, &v_name, kv0, kv1, geom.hidden, s)?,
		q_norm: upload_bf16(fq, &format!("{p}q_norm.weight"), s)?,
		k_norm: upload_bf16(fq, &format!("{p}k_norm.weight"), s)?,
		o_proj: load_proj_cols(fq, &format!("{p}o_proj.weight"), o0, o1, s)?,
		indexer,
	})
}

fn load_dense_swiglu(
	fq: &Fitq, prefix: &str, geom: &QwenGeom, plan: &ShardPlan, s: Stream,
) -> Result<DenseSwiGluWeights, String> {
	let p = prefix;
	let i0 = plan.dense_inter_start;
	let i1 = plan.dense_inter_end;
	let gate_name = format!("{p}gate_proj.weight");
	let up_name = format!("{p}up_proj.weight");
	Ok(DenseSwiGluWeights {
		inter_local: i1 - i0,
		gate_up: load_paired_proj(fq, &gate_name, &up_name, i0, i1, geom.hidden, s)?,
		down: load_proj_cols(fq, &format!("{p}down_proj.weight"), i0, i1, s)?,
	})
}

pub fn load_all_ranks(
	fq: &Fitq, geom: &QwenGeom, plans: &[ShardPlan], devs: &[usize],
) -> Result<Vec<(usize, Stream, QwenRankWeights)>, String> {
	if devs.is_empty() || devs.len() != plans.len() {
		return Err("device/plan count mismatch".into());
	}
	geom.validate_tp(fq, devs.len(), plans)?;
	mtp::validate(fq, geom)?;

	let host_ple = match geom.ple {
		Some(ple) if ple.placement == PlePlacement::HostMapped => {
			Some(load_ple_host_table(fq, &geom.tensor_prefix, ple)?)
		}
		_ => None,
	};

	let loaded: Vec<Result<(usize, Stream, QwenRankWeights), String>> = std::thread::scope(|scope| {
		let handles: Vec<_> = devs
			.iter()
			.enumerate()
			.map(|(rank, &dev)| {
				let host_ple = host_ple.as_ref();
				let plan = &plans[rank];
				scope.spawn(move || -> Result<(usize, SendStream, QwenRankWeights), String> {
					hip::set_device(dev);
					let s = hip::stream_create();
					let w = match load_one_rank(fq, geom, plan, host_ple, s) {
						Ok(w) => w,
						Err(e) => {
							// SAFETY: `s` was created above on this thread and nothing has
							// been queued on it since the failing load did not complete.
							unsafe { hip::stream_destroy(s) };
							return Err(e);
						}
					};
					hip::sync(s);
					Ok((dev, SendStream(s), w))
				})
			})
			.collect();
		handles
			.into_iter()
			.map(|h| match h.join() {
				Ok(Ok((dev, s, w))) => Ok((dev, s.0, w)),
				Ok(Err(e)) => Err(e),
				Err(_) => Err("rank loader panicked".to_string()),
			})
			.collect()
	});

	loaded.into_iter().collect()
}

/// HIP stream handles belong to a device's primary context, so a stream created on
/// one host thread is valid on another once `hip::set_device` selects that device.
struct SendStream(Stream);

// SAFETY: a Stream is a HIP context handle, not a pointer to thread-local state;
// moving it between host threads that each select the owning device is sound.
unsafe impl Send for SendStream {}

fn load_one_rank(
	fq: &Fitq, geom: &QwenGeom, plan: &ShardPlan, host_ple: Option<&Arc<PleHostTable>>, s: Stream,
) -> Result<QwenRankWeights, String> {
	let p = &geom.tensor_prefix;
	let emb_rec = fq.get(&format!("{p}embed_tokens.weight"))?;
	let RecordKind::Int8Row { scale, u8_part } = &emb_rec.kind else {
		return Err("embed_tokens: expected int8row".into());
	};
	let embed_u8 =
		DevBuf::from_slice(&fq.read_span(*u8_part).map_err(|e| format!("embed u8: {e}"))?, s);
	let embed_scale = DevBuf::from_slice(&read_span_u16(fq, *scale, "embed scale")?, s);

	let mut layers = Vec::with_capacity(geom.n_layers);
	for l in 0..geom.n_layers {
		let lp = format!("{p}layers.{l}.");
		let ple = match geom.ple {
			Some(pc) if pc.layer == l => Some(load_ple(fq, geom, pc, plan, host_ple, s)?),
			_ => None,
		};
		let attn_res = match geom.residual {
			ResidualKind::HyperConn4 { .. } => {
				ResidualWeights::HyperConn(Box::new(load_hc(fq, &format!("{lp}attn_hyper_connection."), s)?))
			}
			ResidualKind::RmsNorm => {
				ResidualWeights::RmsNorm(upload_bf16(fq, &format!("{lp}input_layernorm.weight"), s)?)
			}
		};
		let attn = if geom.is_full_attn(l) {
			AttnWeights::Full(load_full_attn(fq, &format!("{lp}self_attn."), geom, plan, s)?)
		} else {
			AttnWeights::Gdn(load_gdn(fq, l, geom, plan, s)?)
		};
		let mlp_res = match geom.residual {
			ResidualKind::HyperConn4 { .. } => {
				ResidualWeights::HyperConn(Box::new(load_hc(fq, &format!("{lp}mlp_hyper_connection."), s)?))
			}
			ResidualKind::RmsNorm => {
				ResidualWeights::RmsNorm(upload_bf16(fq, &format!("{lp}post_attention_layernorm.weight"), s)?)
			}
		};
		let ffn = match geom.ffn {
			FfnKind::Moe { .. } => FfnWeights::Moe(load_moe(fq, l, geom, plan, s)?),
			FfnKind::DenseSwiGlu { .. } => {
				FfnWeights::DenseSwiGlu(load_dense_swiglu(fq, &format!("{lp}mlp."), geom, plan, s)?)
			}
		};
		layers.push(LayerWeights { ple, attn_res, attn, mlp_res, ffn });
	}

	let final_norm = match geom.residual {
		ResidualKind::HyperConn4 { .. } => {
			let fhc = format!("{p}hyper_connection_mixer.");
			FinalNormWeights::HyperConn(FinalHcWeights {
				hc_norm: upload_bf16(fq, &format!("{fhc}hc_norm.weight"), s)?,
				w_down: upload_bf16(fq, &format!("{fhc}input_mix_weight_down.weight"), s)?,
				w_up: upload_bf16(fq, &format!("{fhc}input_mix_weight_up.weight"), s)?,
			})
		}
		ResidualKind::RmsNorm => {
			FinalNormWeights::RmsNorm(upload_bf16(fq, &format!("{p}norm.weight"), s)?)
		}
	};

	let vocab0 = plan.vocab_start;
	let vocab_n = plan.vocab_len();
	let lm_head =
		load_proj_rows(fq, "lm_head.weight", &[(vocab0, vocab0 + vocab_n)], geom.hidden, true, s)?;
	let mtp = mtp::load_mtp_block(fq, geom, plan, s)?;

	Ok(QwenRankWeights { vocab0, vocab_n, embed_u8, embed_scale, layers, final_norm, lm_head, mtp })
}

#[cfg(test)]
mod tests {
	use super::*;

	fn rec_with_shape(shape: &[usize]) -> TensorRec {
		TensorRec {
			name: "t".into(),
			layer: 0,
			role: "weight".into(),
			shape: shape.to_vec(),
			kind: RecordKind::Exact { dtype: "BF16".into(), data: Span { shard: 0, offset: 0, len: 0 } },
		}
	}

	#[test]
	fn tiled_pack_rejects_unaligned_shapes() {
		assert!(pack_plain8_tiled(&[0u8; 15 * 32], 15, 32).is_err());
		assert!(pack_plain8_tiled(&[0u8; 16 * 30], 16, 30).is_err());
		let ok = pack_plain8_tiled(&[0u8; 16 * 32], 16, 32).unwrap();
		assert_eq!(ok.len(), 16 * 32);
	}

	#[test]
	fn rank3_records_flatten_to_rows_and_cols() {
		let rec = rec_with_shape(&[8192, 1, 4]);
		check_2d(&rec, "conv1d", 6144, 4).unwrap();
		assert!(check_2d(&rec, "conv1d", 8193, 4).is_err());
		assert_eq!(shape2(&rec, "conv1d").unwrap(), (8192, 4));
	}

	#[test]
	fn rank1_records_read_as_single_column() {
		let rec = rec_with_shape(&[32]);
		assert_eq!(shape2(&rec, "A_log").unwrap(), (32, 1));
		check_2d(&rec, "A_log", 16, 1).unwrap();
		assert!(check_2d(&rec, "A_log", 16, 4).is_err());
	}

	#[test]
	fn shape_guards_reject_short_records() {
		let rec = rec_with_shape(&[128, 2048]);
		check_2d(&rec, "t", 128, 2048).unwrap();
		assert!(check_2d(&rec, "t", 129, 2048).is_err());
		assert!(check_2d(&rec, "t", 128, 1024).is_err());
		assert!(shape2(&rec_with_shape(&[2048, 0]), "t").is_ok());
		assert!(shape2(&rec_with_shape(&[]), "t").is_err());
	}

	#[test]
	fn slices_report_instead_of_panicking() {
		let v = vec![1u16, 2, 3];
		assert!(slice(&v, 0..3, "t", "rows").is_ok());
		let err = slice(&v, 1..4, "t", "rows").unwrap_err();
		assert!(err.contains("record holds 3"), "{err}");
	}
}

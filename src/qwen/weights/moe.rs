//! MoE shard loading (routed + shared experts).

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind};
use crate::hip::{DevBuf, Stream};
use crate::qwen::geom::{FfnKind, MoeShardMode, QwenGeom, ShardPlan};

use super::plain8::{
	load_paired_proj, load_proj_cols, packed_dispatch, packed_streams_col_slice_major,
	packed_streams_row_slice_major, row_cut_align, span_len, validate_quant_rot, validate_row_ranges,
};
use super::{
	MoeV2Weights, MoeWeights, PairedProj, ProjDev, SRowVec, SharedExpertV2Weights,
	SharedExpertWeights, check_2d, expect_len, pack_plain8_tiled, read_exact_bf16, read_s_row,
	read_signs_u32, read_span_u16, read_span_u32, shape2, slice, upload_bf16,
};

fn bf16_to_f32(b: u16) -> f32 {
	f32::from_bits((b as u32) << 16)
}

fn f32_to_f16_bits(v: f32) -> u16 {
	let bits = v.to_bits();
	let sign = ((bits >> 16) & 0x8000) as u16;
	let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
	let frac = bits & 0x7fffff;
	if exp <= 0 {
		if exp < -10 {
			return sign;
		}
		let mant = (frac | 0x800000) >> (1 - exp);
		let round = (mant + 0x1000) >> 13;
		return sign | (round as u16);
	}
	if exp >= 31 {
		return sign | 0x7bff;
	}
	let round = frac + 0x1000;
	if round >= 0x800000 {
		if exp + 1 >= 31 {
			return sign | 0x7bff;
		}
		return sign | (((exp + 1) as u16) << 10);
	}
	sign | ((exp as u16) << 10) | ((round >> 13) as u16)
}

fn f16_bits_to_f32(h: u16) -> f32 {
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

fn fwht_inplace(x: &mut [f32]) {
	let n = x.len();
	let mut h = 1usize;
	while h < n {
		for base in (0..n).step_by(h * 2) {
			for j in 0..h {
				let a = x[base + j];
				let b = x[base + j + h];
				x[base + j] = a + b;
				x[base + j + h] = a - b;
			}
		}
		h <<= 1;
	}
	let sc = 1.0 / (n as f32).sqrt();
	for v in x.iter_mut() {
		*v *= sc;
	}
}

/// Quantize a row-major `[rows, cols]` BF16 matrix into `plain8` (`u8`, `s_row`), optionally
/// tile-packed for IU8 WMMA, with optional input sign-flip + block-FWHT of width `rot_in`.
fn quantize_bf16_to_plain8(
	bf16_rm: &[u16], rows: usize, cols: usize, rot_in: usize, sign_in: Option<&[u32]>, tiled: bool,
	s: Stream,
) -> Result<(DevBuf<u8>, DevBuf<u16>), String> {
	let mut u8_rm = vec![128u8; rows * cols];
	let mut s_row = vec![0u16; rows];
	let mut row_f = vec![0.0f32; cols];
	for r in 0..rows {
		let src = &bf16_rm[r * cols..(r + 1) * cols];
		for c in 0..cols {
			let mut v = bf16_to_f32(src[c]);
			if let Some(sb) = sign_in
				&& ((sb[c >> 5] >> (c & 31)) & 1) != 0
			{
				v = -v;
			}
			row_f[c] = v;
		}
		if rot_in > 1 {
			for blk in row_f.chunks_exact_mut(rot_in) {
				fwht_inplace(blk);
			}
		}
		let amax = row_f.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
		let scale_f = amax / 127.0;
		let scale_h = f32_to_f16_bits(scale_f);
		s_row[r] = scale_h;
		let s_eff = f16_bits_to_f32(scale_h);
		let inv_s = if s_eff > 0.0 { 1.0 / s_eff } else { 0.0 };
		let dst = &mut u8_rm[r * cols..(r + 1) * cols];
		for c in 0..cols {
			let q = (row_f[c] * inv_s).round().clamp(-127.0, 127.0) as i32;
			dst[c] = (q + 128) as u8;
		}
	}
	let body = if tiled { pack_plain8_tiled(&u8_rm, rows, cols)? } else { u8_rm };
	Ok((DevBuf::from_slice(&body, s), DevBuf::from_slice(&s_row, s)))
}

pub(super) fn load_moe(
	fq: &Fitq, l: usize, geom: &QwenGeom, plan: &ShardPlan, s: Stream,
) -> Result<MoeWeights, String> {
	if fq.version == 2 {
		return load_moe_v2(fq, l, geom, plan, s);
	}
	if fq.version != 1 {
		return Err(format!("layer {l}: unsupported FITQ container v{}", fq.version));
	}
	let p = format!("{}layers.{l}.mlp.", geom.tensor_prefix);
	let FfnKind::Moe { moe_inter, shared_inter, .. } = geom.ffn else {
		return Err(format!("layer {l}: expected MoE"));
	};
	let hidden = geom.hidden;
	let owned = plan.moe_mode == MoeShardMode::OwnedExperts;

	let (i0, i1) = if owned {
		(0, moe_inter)
	} else {
		let inter_local = moe_inter / plan.tp;
		(plan.rank * inter_local, (plan.rank + 1) * inter_local)
	};
	let inter_local = i1 - i0;
	let tr_i0 = i0 / 16;
	let tr_i1 = i1 / 16;
	let tr_u0 = (moe_inter + i0) / 16;
	let tr_u1 = (moe_inter + i1) / 16;
	let nt_c_gu = hidden / 16;

	let tc_d0 = i0 / 16;
	let tc_d1 = i1 / 16;
	let nt_c_dn = moe_inter / 16;
	let nt_r_dn = hidden / 16;

	let expert_range = plan.expert_start..plan.expert_end;
	let n_local = expert_range.len();

	let gu_sign_name = format!("L{l}.in.mlp.experts.gate_up");
	let gu_sign_in_host = read_signs_u32(fq, &gu_sign_name)?;
	let gu_sign_in = DevBuf::from_slice(&gu_sign_in_host, s);

	let mut gu_streams = Vec::<u32>::new();
	let mut gu_word_off = Vec::<i64>::with_capacity(n_local);
	let mut gu_is_t6 = Vec::<u8>::with_capacity(n_local);
	let mut gu_srow = Vec::<u16>::with_capacity(n_local * 2 * inter_local);
	let mut gu_units = Vec::<f32>::with_capacity(n_local);
	let mut gu_out_signs = Vec::<u32>::with_capacity(n_local * (2 * inter_local / 32));

	let mut down_in_signs = Vec::<u32>::with_capacity(n_local * (inter_local / 32));
	let mut down_streams = Vec::<u32>::new();
	let mut down_word_off = Vec::<i64>::with_capacity(n_local);
	let mut down_is_t6 = Vec::<u8>::with_capacity(n_local);
	let mut down_srow = Vec::<u16>::with_capacity(n_local * hidden);
	let mut down_units = Vec::<f32>::with_capacity(n_local);
	let mut down_out_signs = Vec::<u32>::with_capacity(n_local * (hidden / 32));
	let mut gu_rot_in = 0usize;
	let mut down_rot_in = 0usize;

	for e in expert_range {
		let gu_name = format!("{p}experts.{e}.gate_up");
		let rec = fq.get(&gu_name)?;
		let RecordKind::Packed { code, unit, rot_in, s_row, streams, out_signs, .. } = &rec.kind else {
			return Err(format!("{gu_name}: expected packed"));
		};
		gu_rot_in = *rot_in;
		let is_t6 = match code.name {
			CodeName::T6 => 1u8,
			CodeName::T4 => 0u8,
			other => return Err(format!("{gu_name}: unsupported code {other:?}")),
		};
		let w = code.w;
		gu_word_off.push(gu_streams.len() as i64);
		gu_is_t6.push(is_t6);
		gu_units.push(*unit);

		let all_st = read_span_u32(fq, *streams, &gu_name)?;
		let row_words = nt_c_gu * w;
		gu_streams.extend_from_slice(slice(
			&all_st,
			tr_i0 * row_words..tr_i1 * row_words,
			&gu_name,
			"gate streams",
		)?);
		gu_streams.extend_from_slice(slice(
			&all_st,
			tr_u0 * row_words..tr_u1 * row_words,
			&gu_name,
			"up streams",
		)?);

		let sr = read_span_u16(fq, *s_row, &gu_name)?;
		expect_len(s_row, 2 * moe_inter * 2, &gu_name, "s_row")?;
		gu_srow.extend_from_slice(slice(&sr, i0..i1, &gu_name, "gate s_row")?);
		gu_srow.extend_from_slice(slice(&sr, moe_inter + i0..moe_inter + i1, &gu_name, "up s_row")?);

		let os_span = out_signs.ok_or_else(|| format!("{gu_name}: missing out_signs"))?;
		expect_len(&os_span, (2 * moe_inter / 32) * 4, &gu_name, "out_signs")?;
		let os = read_span_u32(fq, os_span, &gu_name)?;
		gu_out_signs.extend_from_slice(slice(&os, i0 / 32..i1 / 32, &gu_name, "gate signs")?);
		gu_out_signs.extend_from_slice(slice(
			&os,
			(moe_inter + i0) / 32..(moe_inter + i1) / 32,
			&gu_name,
			"up signs",
		)?);

		let dn_name = format!("{p}experts.{e}.down");
		let rec = fq.get(&dn_name)?;
		let RecordKind::Packed { code, unit, rot_in, sign_in, s_row, streams, out_signs, .. } = &rec.kind
		else {
			return Err(format!("{dn_name}: expected packed"));
		};
		if *rot_in > 1 && (!i0.is_multiple_of(*rot_in) || !inter_local.is_multiple_of(*rot_in)) {
			return Err(format!("{dn_name}: TP col cut [{i0}..{i1}] crosses rot_in={rot_in}"));
		}
		down_rot_in = *rot_in;
		let is_t6 = match code.name {
			CodeName::T6 => 1u8,
			CodeName::T4 => 0u8,
			other => return Err(format!("{dn_name}: unsupported code {other:?}")),
		};
		let w = code.w;
		down_word_off.push(down_streams.len() as i64);
		down_is_t6.push(is_t6);
		down_units.push(*unit);

		let all_st = read_span_u32(fq, *streams, &dn_name)?;
		for tr in 0..nt_r_dn {
			let base = (tr * nt_c_dn + tc_d0) * w;
			let len = (tc_d1 - tc_d0) * w;
			down_streams.extend_from_slice(slice(&all_st, base..base + len, &dn_name, "down streams")?);
		}
		down_srow.extend_from_slice(&read_span_u16(fq, *s_row, &dn_name)?);
		down_out_signs.extend_from_slice(&read_span_u32(
			fq,
			out_signs.ok_or_else(|| format!("{dn_name}: missing out_signs"))?,
			&dn_name,
		)?);
		let sin_name = sign_in.as_deref().ok_or_else(|| format!("{dn_name}: missing sign_in"))?;
		let sin = read_signs_u32(fq, sin_name)?;
		down_in_signs.extend_from_slice(slice(&sin, i0 / 32..i1 / 32, &dn_name, "down sign_in")?);
	}

	let shared = if owned && plan.rank != 0 {
		None
	} else {
		let (sh0, sh1) = if owned {
			(0, shared_inter)
		} else {
			let sh_local = shared_inter / plan.tp;
			(plan.rank * sh_local, (plan.rank + 1) * sh_local)
		};
		let sh_local = sh1 - sh0;
		let gate_name = format!("{p}shared_expert.gate_proj.weight");
		let up_name = format!("{p}shared_expert.up_proj.weight");
		let down_name = format!("{p}shared_expert.down_proj.weight");

		check_2d(fq.get(&gate_name)?, &gate_name, sh1, hidden)?;
		let gate_full = read_exact_bf16(fq, &gate_name)?;
		let gate_sub = slice(&gate_full, sh0 * hidden..sh1 * hidden, &gate_name, "rows")?;
		let (gate_u8, gate_srow) = quantize_bf16_to_plain8(
			gate_sub,
			sh_local,
			hidden,
			gu_rot_in,
			Some(&gu_sign_in_host),
			false,
			s,
		)?;

		check_2d(fq.get(&up_name)?, &up_name, sh1, hidden)?;
		let up_full = read_exact_bf16(fq, &up_name)?;
		let up_sub = slice(&up_full, sh0 * hidden..sh1 * hidden, &up_name, "rows")?;
		let (up_u8, up_srow) =
			quantize_bf16_to_plain8(up_sub, sh_local, hidden, gu_rot_in, Some(&gu_sign_in_host), false, s)?;

		check_2d(fq.get(&down_name)?, &down_name, hidden, shared_inter)?;
		let down_full = read_exact_bf16(fq, &down_name)?;
		let mut down_sub = Vec::with_capacity(hidden * sh_local);
		for r in 0..hidden {
			down_sub.extend_from_slice(slice(
				&down_full,
				r * shared_inter + sh0..r * shared_inter + sh1,
				&down_name,
				"cols",
			)?);
		}
		let down_rot_in_128 = sh_local.is_multiple_of(128);
		let (down_u8, down_srow) = quantize_bf16_to_plain8(
			&down_sub,
			hidden,
			sh_local,
			if down_rot_in_128 { 128 } else { 1 },
			None,
			true,
			s,
		)?;

		Some(Box::new(SharedExpertWeights {
			inter_local: sh_local,
			gate_u8,
			gate_srow,
			up_u8,
			up_srow,
			down_u8,
			down_srow,
			down_rot_in_128,
			gate_proj: upload_bf16(fq, &format!("{p}shared_expert_gate.weight"), s)?,
			v2: None,
		}))
	};

	Ok(MoeWeights {
		router: upload_bf16(fq, &format!("{p}gate.weight"), s)?,
		expert_offset: plan.expert_start,
		n_local_experts: n_local,
		inter_local,
		gu_rot_in,
		down_rot_in,
		gu_sign_in,
		gu_streams: DevBuf::from_slice(&gu_streams, s),
		gu_word_off: DevBuf::from_slice(&gu_word_off, s),
		gu_is_t6: DevBuf::from_slice(&gu_is_t6, s),
		gu_srow: DevBuf::from_slice(&gu_srow, s),
		gu_units: DevBuf::from_slice(&gu_units, s),
		gu_out_signs: DevBuf::from_slice(&gu_out_signs, s),
		down_in_signs: DevBuf::from_slice(&down_in_signs, s),
		down_streams: DevBuf::from_slice(&down_streams, s),
		down_word_off: DevBuf::from_slice(&down_word_off, s),
		down_is_t6: DevBuf::from_slice(&down_is_t6, s),
		down_srow: DevBuf::from_slice(&down_srow, s),
		down_units: DevBuf::from_slice(&down_units, s),
		down_out_signs: DevBuf::from_slice(&down_out_signs, s),
		shared,
		v2: None,
	})
}

fn validate_v2_shared_proj(name: &str, proj: &ProjDev) -> Result<(), String> {
	let (rot_in, has_sign_in) = match proj {
		ProjDev::Exact(_) => return Ok(()),
		ProjDev::Plain8(p) => (p.rot_in, p.sign_in.is_some()),
		ProjDev::Packed(p) => (p.rot_in, p.sign_in.is_some()),
	};
	if rot_in > 1 && !has_sign_in {
		return Err(format!("{name}: rotated shared projection is missing sign_in"));
	}
	Ok(())
}

fn validate_v2_shared_paired(name: &str, proj: &PairedProj) -> Result<(), String> {
	match proj {
		PairedProj::Concat(p) => validate_v2_shared_proj(name, p),
		PairedProj::Split { first, second } => {
			validate_v2_shared_proj(name, first)?;
			validate_v2_shared_proj(name, second)
		}
	}
}

fn append_f32_srow(
	dst: &mut Vec<f32>, sr: &SRowVec, range: std::ops::Range<usize>, name: &str,
) -> Result<(), String> {
	match sr {
		SRowVec::F32(v) => {
			dst.extend_from_slice(slice(v, range, name, "s_row rows")?);
			Ok(())
		}
		SRowVec::U16(_) => Err(format!("{name}: v2 s_row is not FP32")),
	}
}

fn load_moe_v2(
	fq: &Fitq, l: usize, geom: &QwenGeom, plan: &ShardPlan, s: Stream,
) -> Result<MoeWeights, String> {
	let p = format!("{}layers.{l}.mlp.", geom.tensor_prefix);
	let FfnKind::Moe { moe_inter, shared_inter, .. } = geom.ffn else {
		return Err(format!("layer {l}: expected MoE"));
	};
	let hidden = geom.hidden;
	let owned = plan.moe_mode == MoeShardMode::OwnedExperts;
	let (i0, i1) = if owned {
		(0, moe_inter)
	} else {
		let inter_local = moe_inter / plan.tp;
		(plan.rank * inter_local, (plan.rank + 1) * inter_local)
	};
	let inter_local = i1 - i0;
	if inter_local == 0 || !inter_local.is_multiple_of(32) || !hidden.is_multiple_of(32) {
		return Err(format!(
			"layer {l}: v2 MoE needs a non-empty 32-aligned local expert width, got {inter_local} x {hidden}"
		));
	}
	let expert_range = plan.expert_start..plan.expert_end;
	let n_local = expert_range.len();
	let gu_sign_name = format!("L{l}.in.mlp.experts.gate_up");
	let gu_sign_in_host = match fq.tensors.get(&gu_sign_name) {
		Some(rec) if matches!(rec.kind, RecordKind::Signs { .. }) => read_signs_u32(fq, &gu_sign_name)?,
		Some(_) => return Err(format!("{gu_sign_name}: expected signs")),
		None => Vec::new(),
	};
	let gu_sign_in = DevBuf::from_slice(&gu_sign_in_host, s);

	let mut gu_streams = Vec::<u32>::new();
	let mut gu_word_off = Vec::<i64>::with_capacity(n_local);
	let mut gu_is_t6 = Vec::<u8>::with_capacity(n_local);
	let mut gu_fq_id = Vec::<i32>::with_capacity(n_local);
	let mut gu_srow = Vec::<f32>::with_capacity(n_local * 2 * inter_local);
	let mut gu_units = Vec::<f32>::with_capacity(n_local);
	let mut gu_out_signs = Vec::<u32>::with_capacity(n_local * (2 * inter_local / 32));
	let mut down_in_signs = Vec::<u32>::with_capacity(n_local * (inter_local / 32));
	let mut down_streams = Vec::<u32>::new();
	let mut down_word_off = Vec::<i64>::with_capacity(n_local);
	let mut down_is_t6 = Vec::<u8>::with_capacity(n_local);
	let mut down_fq_id = Vec::<i32>::with_capacity(n_local);
	let mut down_srow = Vec::<f32>::with_capacity(n_local * hidden);
	let mut down_units = Vec::<f32>::with_capacity(n_local);
	let mut down_out_signs = Vec::<u32>::with_capacity(n_local * (hidden / 32));
	let mut gu_rot_in = 0usize;
	let mut gu_rot_out = 1usize;
	let mut down_rot_in = 0usize;
	let mut down_rot_out = 1usize;

	for e in expert_range {
		let gu_name = format!("{p}experts.{e}.gate_up");
		let rec = fq.get(&gu_name)?;
		let (full_rows, full_cols) = shape2(rec, &gu_name)?;
		if full_rows != 2 * moe_inter || full_cols != hidden {
			return Err(format!(
				"{gu_name}: expected [{}, {hidden}], got [{full_rows}, {full_cols}]",
				2 * moe_inter
			));
		}
		let RecordKind::Packed { code, unit, rot_in, rot_out, sign_in, s_row, streams, out_signs } =
			&rec.kind
		else {
			return Err(format!("{gu_name}: expected packed"));
		};
		let (_, fq_id) = packed_dispatch(&gu_name, *code)?;
		let fq_id = fq_id.ok_or_else(|| format!("{gu_name}: v2 requires an fq code"))?;
		let ranges = [(i0, i1), (moe_inter + i0, moe_inter + i1)];
		let total_rows =
			validate_row_ranges(&gu_name, &ranges, full_rows, row_cut_align(*rot_out, out_signs.is_some()))?;
		validate_quant_rot(&gu_name, total_rows, hidden, *rot_in, *rot_out, out_signs.is_some())?;
		expect_len(s_row, span_len(&gu_name, "s_row", full_rows, 4)?, &gu_name, "s_row")?;
		if let Some(sp) = out_signs {
			expect_len(sp, span_len(&gu_name, "out_signs", full_rows / 32, 4)?, &gu_name, "out_signs")?;
		}
		if gu_rot_in == 0 {
			gu_rot_in = *rot_in;
			gu_rot_out = *rot_out;
		} else if gu_rot_in != *rot_in || gu_rot_out != *rot_out {
			return Err(format!("{gu_name}: experts disagree on gate_up rotations"));
		}
		if *rot_in > 1 {
			let sin = sign_in.as_deref().ok_or_else(|| format!("{gu_name}: missing sign_in"))?;
			if sin != gu_sign_name {
				return Err(format!("{gu_name}: expected shared gate_up sign_in {gu_sign_name:?}"));
			}
			if gu_sign_in_host.is_empty() {
				return Err(format!("{gu_name}: missing shared gate_up sign_in {gu_sign_name:?}"));
			}
		}

		gu_word_off.push(gu_streams.len() as i64);
		gu_is_t6.push(0);
		gu_fq_id.push(fq_id);
		gu_units.push(*unit);
		let all_st = read_span_u32(fq, *streams, &gu_name)?;
		gu_streams.extend_from_slice(&packed_streams_row_slice_major(
			&all_st, full_rows, hidden, code.w, &ranges, &gu_name,
		)?);
		let sr = read_s_row(fq, *s_row, &gu_name, full_rows)?;
		append_f32_srow(&mut gu_srow, &sr, i0..i1, &gu_name)?;
		append_f32_srow(&mut gu_srow, &sr, moe_inter + i0..moe_inter + i1, &gu_name)?;
		if let Some(sp) = out_signs {
			let os = read_span_u32(fq, *sp, &gu_name)?;
			gu_out_signs.extend_from_slice(slice(&os, i0 / 32..i1 / 32, &gu_name, "gate signs")?);
			gu_out_signs.extend_from_slice(slice(
				&os,
				(moe_inter + i0) / 32..(moe_inter + i1) / 32,
				&gu_name,
				"up signs",
			)?);
		} else {
			gu_out_signs.resize(gu_out_signs.len() + 2 * inter_local / 32, 0);
		}

		let dn_name = format!("{p}experts.{e}.down");
		let rec = fq.get(&dn_name)?;
		let (full_rows, full_cols) = shape2(rec, &dn_name)?;
		if full_rows != hidden || full_cols != moe_inter {
			return Err(format!(
				"{dn_name}: expected [{hidden}, {moe_inter}], got [{full_rows}, {full_cols}]"
			));
		}
		let RecordKind::Packed { code, unit, rot_in, rot_out, sign_in, s_row, streams, out_signs } =
			&rec.kind
		else {
			return Err(format!("{dn_name}: expected packed"));
		};
		let (_, fq_id) = packed_dispatch(&dn_name, *code)?;
		let fq_id = fq_id.ok_or_else(|| format!("{dn_name}: v2 requires an fq code"))?;
		if !i0.is_multiple_of(32) || !inter_local.is_multiple_of(32) {
			return Err(format!("{dn_name}: packed column cut is not 32-aligned"));
		}
		if *rot_in > 1 && (!i0.is_multiple_of(*rot_in) || !inter_local.is_multiple_of(*rot_in)) {
			return Err(format!("{dn_name}: TP col cut crosses rot_in={rot_in}"));
		}
		validate_quant_rot(&dn_name, hidden, inter_local, *rot_in, *rot_out, out_signs.is_some())?;
		expect_len(s_row, span_len(&dn_name, "s_row", full_rows, 4)?, &dn_name, "s_row")?;
		if let Some(sp) = out_signs {
			expect_len(sp, span_len(&dn_name, "out_signs", full_rows / 32, 4)?, &dn_name, "out_signs")?;
		}
		if down_rot_in == 0 {
			down_rot_in = *rot_in;
			down_rot_out = *rot_out;
		} else if down_rot_in != *rot_in || down_rot_out != *rot_out {
			return Err(format!("{dn_name}: experts disagree on down rotations"));
		}

		down_word_off.push(down_streams.len() as i64);
		down_is_t6.push(0);
		down_fq_id.push(fq_id);
		down_units.push(*unit);
		let all_st = read_span_u32(fq, *streams, &dn_name)?;
		down_streams.extend_from_slice(&packed_streams_col_slice_major(
			&all_st, hidden, moe_inter, code.w, i0, i1, &dn_name,
		)?);
		let sr = read_s_row(fq, *s_row, &dn_name, full_rows)?;
		append_f32_srow(&mut down_srow, &sr, 0..hidden, &dn_name)?;
		if let Some(sp) = out_signs {
			down_out_signs.extend_from_slice(&read_span_u32(fq, *sp, &dn_name)?);
		} else {
			down_out_signs.resize(down_out_signs.len() + hidden / 32, 0);
		}
		if let Some(sin_name) = sign_in.as_deref() {
			let sin = read_signs_u32(fq, sin_name)?;
			down_in_signs.extend_from_slice(slice(&sin, i0 / 32..i1 / 32, &dn_name, "down sign_in")?);
		} else {
			if *rot_in > 1 {
				return Err(format!("{dn_name}: missing sign_in"));
			}
			down_in_signs.resize(down_in_signs.len() + inter_local / 32, 0);
		}
	}

	let shared = if owned && plan.rank != 0 {
		None
	} else {
		let (sh0, sh1) = if owned {
			(0, shared_inter)
		} else {
			let sh_local = shared_inter / plan.tp;
			(plan.rank * sh_local, (plan.rank + 1) * sh_local)
		};
		let sh_local = sh1 - sh0;
		let gate_name = format!("{p}shared_expert.gate_proj.weight");
		let up_name = format!("{p}shared_expert.up_proj.weight");
		let down_name = format!("{p}shared_expert.down_proj.weight");
		let gate_up = load_paired_proj(fq, &gate_name, &up_name, sh0, sh1, hidden, s)?;
		let down = load_proj_cols(fq, &down_name, sh0, sh1, s)?;
		validate_v2_shared_paired(&gate_name, &gate_up)?;
		validate_v2_shared_proj(&down_name, &down)?;
		Some(Box::new(SharedExpertWeights {
			inter_local: sh_local,
			gate_u8: DevBuf::from_slice(&[], s),
			gate_srow: DevBuf::from_slice(&[], s),
			up_u8: DevBuf::from_slice(&[], s),
			up_srow: DevBuf::from_slice(&[], s),
			down_u8: DevBuf::from_slice(&[], s),
			down_srow: DevBuf::from_slice(&[], s),
			down_rot_in_128: false,
			gate_proj: upload_bf16(fq, &format!("{p}shared_expert_gate.weight"), s)?,
			v2: Some(SharedExpertV2Weights { gate_up, down }),
		}))
	};

	Ok(MoeWeights {
		router: upload_bf16(fq, &format!("{p}gate.weight"), s)?,
		expert_offset: plan.expert_start,
		n_local_experts: n_local,
		inter_local,
		gu_rot_in,
		down_rot_in,
		gu_sign_in,
		gu_streams: DevBuf::from_slice(&gu_streams, s),
		gu_word_off: DevBuf::from_slice(&gu_word_off, s),
		gu_is_t6: DevBuf::from_slice(&gu_is_t6, s),
		gu_srow: DevBuf::from_slice(&[], s),
		gu_units: DevBuf::from_slice(&gu_units, s),
		gu_out_signs: DevBuf::from_slice(&gu_out_signs, s),
		down_in_signs: DevBuf::from_slice(&down_in_signs, s),
		down_streams: DevBuf::from_slice(&down_streams, s),
		down_word_off: DevBuf::from_slice(&down_word_off, s),
		down_is_t6: DevBuf::from_slice(&down_is_t6, s),
		down_srow: DevBuf::from_slice(&[], s),
		down_units: DevBuf::from_slice(&down_units, s),
		down_out_signs: DevBuf::from_slice(&down_out_signs, s),
		shared,
		v2: Some(MoeV2Weights {
			gu_fq_id: DevBuf::from_slice(&gu_fq_id, s),
			down_fq_id: DevBuf::from_slice(&down_fq_id, s),
			gu_srow: DevBuf::from_slice(&gu_srow, s),
			down_srow: DevBuf::from_slice(&down_srow, s),
			gu_rot_out,
			down_rot_out,
		}),
	})
}

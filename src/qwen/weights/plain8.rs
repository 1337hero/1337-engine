//! Linear projection weight readers (`Exact` BF16, `Plain8`, `Packed` T4/T6)
//! with geometry-derived shard slicing.

use crate::fitq::codec::{CodeName, CodeType};
use crate::fitq::{Fitq, RecordKind, Span};
use crate::hip::{DevBuf, Stream};

use super::{
	ExactDev, PackedDev, PairedProj, Plain8Dev, ProjDev, check_2d, expect_len, pack_plain8_tiled,
	read_exact_bf16, read_s_row, read_signs_u32, read_span_u32, shape2, slice,
};

pub(super) fn validate_quant_rot(
	name: &str, rows: usize, cols: usize, rot_in: usize, rot_out: usize, has_out_signs: bool,
) -> Result<(), String> {
	if !rows.is_multiple_of(16) || !cols.is_multiple_of(32) {
		return Err(format!(
			"{name}: quantized projection needs 16-aligned rows and 32-aligned cols, got [{rows}, {cols}]"
		));
	}
	let valid_rot_in = (rot_in == 1 && (cols <= 8192 || cols.is_multiple_of(128)))
		|| (rot_in.is_power_of_two() && (128..=8192).contains(&rot_in) && cols.is_multiple_of(rot_in));
	if !valid_rot_in {
		return Err(format!("{name}: unsupported rot_in={rot_in} for cols={cols}"));
	}
	if rot_out != 1 && rot_out != 128 {
		return Err(format!("{name}: unsupported rot_out={rot_out}"));
	}
	if rot_out > 1 && !rows.is_multiple_of(rot_out) {
		return Err(format!("{name}: rows={rows} is not a multiple of rot_out={rot_out}"));
	}
	if rot_out == 128 && !has_out_signs {
		return Err(format!("{name}: rot_out=128 requires out_signs"));
	}
	// out_signs carries one u32 per 32 rows and the kernel reads `out_signs[r >> 5]`,
	// so a row count that is not a multiple of 32 leaves the last group unmapped.
	if has_out_signs && !rows.is_multiple_of(32) {
		return Err(format!("{name}: rows={rows} is not a multiple of 32 for out_signs"));
	}
	Ok(())
}

fn read_checked_sign_in(
	fq: &Fitq, sign_in_name: &str, cols: usize, tensor_name: &str,
) -> Result<Vec<u32>, String> {
	let v = read_signs_u32(fq, sign_in_name)?;
	let need = cols / 32;
	if v.len() != need {
		return Err(format!(
			"{tensor_name}: sign_in {sign_in_name:?} has {} u32s, expected {need} for cols={cols}",
			v.len()
		));
	}
	Ok(v)
}

/// `(is_t6, fq_id)`: v1 `t4`/`t6` use the IS_T6 kernel; `fq` codes use `fk_packed_code`.
pub(super) fn packed_dispatch(name: &str, code: CodeType) -> Result<(bool, Option<i32>), String> {
	match code.name {
		CodeName::T4 => Ok((false, None)),
		CodeName::T6 => Ok((true, None)),
		_ => code
			.fq_id()
			.map(|id| (false, Some(id)))
			.ok_or_else(|| format!("{name}: unsupported packed code {:?}", code.name)),
	}
}

fn s_row_per_row(fq: &Fitq) -> usize {
	if fq.version == 2 { 4 } else { 2 }
}

/// Row-cut alignment a quantized projection can survive. The out_signs table
/// indexes 32-row groups, and `fk_had_out128` rotates 128-row groups, so a cut
/// that is not a multiple of `rot_out` would rotate rows the source tensor
/// never grouped together.
pub(super) fn row_cut_align(rot_out: usize, has_out_signs: bool) -> usize {
	if rot_out > 1 {
		rot_out.max(32)
	} else if has_out_signs {
		32
	} else {
		16
	}
}

/// `rows` comes from the file, so the derived span lengths are computed checked:
/// a wrapping product would let `expect_len` pass against a short span.
pub(super) fn span_len(
	name: &str, what: &str, rows: usize, per_row: usize,
) -> Result<usize, String> {
	rows.checked_mul(per_row).ok_or_else(|| format!("{name}: {what} length overflows"))
}

pub(super) fn validate_row_ranges(
	name: &str, row_ranges: &[(usize, usize)], full_rows: usize, align: usize,
) -> Result<usize, String> {
	let mut total = 0usize;
	for &(r0, r1) in row_ranges {
		if r1 < r0 || r1 > full_rows {
			return Err(format!("{name}: row cut [{r0}..{r1}] outside {full_rows} rows"));
		}
		if align > 1 && (!r0.is_multiple_of(align) || !r1.is_multiple_of(align)) {
			return Err(format!("{name}: row cut [{r0}..{r1}] not {align}-aligned"));
		}
		total = total.checked_add(r1 - r0).ok_or_else(|| format!("{name}: row total overflow"))?;
	}
	Ok(total)
}

fn packed_streams_row_slice(
	streams: &[u32], full_rows: usize, cols: usize, code_w: usize, row_ranges: &[(usize, usize)],
	name: &str,
) -> Result<Vec<u32>, String> {
	let ntr_full = full_rows / 16;
	let ntc = cols / 16;
	let row_words =
		ntc.checked_mul(code_w).ok_or_else(|| format!("{name}: packed row_words overflow"))?;
	let need_words =
		ntr_full.checked_mul(row_words).ok_or_else(|| format!("{name}: packed streams size overflow"))?;
	if streams.len() != need_words {
		return Err(format!(
			"{name}: packed streams hold {} u32s, geometry needs {need_words}",
			streams.len()
		));
	}
	let total_tiles: usize = row_ranges.iter().map(|(a, b)| (b - a) / 16).sum();
	let mut out = Vec::with_capacity(
		total_tiles
			.checked_mul(row_words)
			.ok_or_else(|| format!("{name}: packed output size overflow"))?,
	);
	for &(r0, r1) in row_ranges {
		let tr0 = r0 / 16;
		let tr1 = r1 / 16;
		out.extend_from_slice(slice(
			streams,
			tr0 * row_words..tr1 * row_words,
			name,
			"packed stream rows",
		)?);
	}
	Ok(out)
}

fn packed_streams_col_slice(
	streams: &[u32], rows: usize, full_cols: usize, code_w: usize, col0: usize, col1: usize,
	name: &str,
) -> Result<Vec<u32>, String> {
	let ntr = rows / 16;
	let ntc_full = full_cols / 16;
	let tc0 = col0 / 16;
	let tc1 = col1 / 16;
	let row_words =
		ntc_full.checked_mul(code_w).ok_or_else(|| format!("{name}: packed row_words overflow"))?;
	let need_words =
		ntr.checked_mul(row_words).ok_or_else(|| format!("{name}: packed streams size overflow"))?;
	if streams.len() != need_words {
		return Err(format!(
			"{name}: packed streams hold {} u32s, geometry needs {need_words}",
			streams.len()
		));
	}
	let sub_words =
		(tc1 - tc0).checked_mul(code_w).ok_or_else(|| format!("{name}: packed col slice overflow"))?;
	let mut out = Vec::with_capacity(
		ntr.checked_mul(sub_words).ok_or_else(|| format!("{name}: packed output size overflow"))?,
	);
	for tr in 0..ntr {
		let base = tr * row_words;
		out.extend_from_slice(slice(
			streams,
			base + tc0 * code_w..base + tc1 * code_w,
			name,
			"packed stream cols",
		)?);
	}
	Ok(out)
}

/// Row cut for input-major (`[K/16, N/16, W]`) streams: tiles emitted column-major
/// over the selected row tiles, matching `fk_packed_code`'s tile indexing.
pub(crate) fn packed_streams_row_slice_major(
	streams: &[u32], full_rows: usize, cols: usize, code_w: usize, row_ranges: &[(usize, usize)],
	name: &str,
) -> Result<Vec<u32>, String> {
	let ntr_full = full_rows / 16;
	let ntc = cols / 16;
	let need_words = ntr_full
		.checked_mul(ntc)
		.and_then(|v| v.checked_mul(code_w))
		.ok_or_else(|| format!("{name}: packed stream size overflow"))?;
	if streams.len() != need_words {
		return Err(format!(
			"{name}: packed streams hold {} u32s, geometry needs {need_words}",
			streams.len()
		));
	}
	let total_tiles: usize = row_ranges.iter().map(|(a, b)| (b - a) / 16).sum();
	let mut out = Vec::with_capacity(total_tiles * ntc * code_w);
	for tc in 0..ntc {
		for &(r0, r1) in row_ranges {
			for tr in r0 / 16..r1 / 16 {
				let base = (tc * ntr_full + tr) * code_w;
				out.extend_from_slice(slice(streams, base..base + code_w, name, "packed stream rows")?);
			}
		}
	}
	Ok(out)
}

/// Column cut for input-major streams: tiles emitted column-major over all rows.
pub(crate) fn packed_streams_col_slice_major(
	streams: &[u32], rows: usize, full_cols: usize, code_w: usize, col0: usize, col1: usize,
	name: &str,
) -> Result<Vec<u32>, String> {
	let ntr = rows / 16;
	let need_words = ntr
		.checked_mul(full_cols / 16)
		.and_then(|v| v.checked_mul(code_w))
		.ok_or_else(|| format!("{name}: packed stream size overflow"))?;
	if streams.len() != need_words {
		return Err(format!(
			"{name}: packed streams hold {} u32s, geometry needs {need_words}",
			streams.len()
		));
	}
	let mut out = Vec::with_capacity(ntr * ((col1 - col0) / 16) * code_w);
	for tc in col0 / 16..col1 / 16 {
		for tr in 0..ntr {
			let base = (tc * ntr + tr) * code_w;
			out.extend_from_slice(slice(streams, base..base + code_w, name, "packed stream cols")?);
		}
	}
	Ok(out)
}

pub(super) fn load_plain8_full(
	fq: &Fitq, name: &str, load_sign_in: bool, tiled: bool, s: Stream,
) -> Result<Plain8Dev, String> {
	let rec = fq.get(name)?;
	let (rows, cols) = shape2(rec, name)?;
	let RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } = &rec.kind else {
		return Err(format!("{name}: expected plain8"));
	};
	expect_len(u8_part, span_len(name, "u8 body", rows, cols)?, name, "u8 body")?;
	expect_len(s_row, span_len(name, "s_row", rows, s_row_per_row(fq))?, name, "s_row")?;
	if let Some(sp) = out_signs {
		expect_len(sp, span_len(name, "out_signs", rows / 32, 4)?, name, "out_signs")?;
	}
	let u8_raw = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
	let u8_up = if tiled { pack_plain8_tiled(&u8_raw, rows, cols)? } else { u8_raw };
	let sr = read_s_row(fq, *s_row, name, rows)?;
	let sin = if load_sign_in {
		match sign_in {
			Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
			None => None,
		}
	} else {
		None
	};
	let os = match out_signs {
		Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
		None => None,
	};
	Ok(Plain8Dev {
		u8_w: DevBuf::from_slice(&u8_up, s),
		s_row: sr.upload(s),
		sign_in: sin,
		out_signs: os,
		rows,
		cols,
		rot_in: *rot_in,
		rot_out: *rot_out,
	})
}

/// Load a `Plain8Dev` in row-major layout alongside a WMMA-tiled copy for `B > 16` prefill.
pub(super) fn load_plain8_dual(
	fq: &Fitq, name: &str, load_sign_in: bool, s: Stream,
) -> Result<(Plain8Dev, DevBuf<u8>), String> {
	let rec = fq.get(name)?;
	let (rows, cols) = shape2(rec, name)?;
	let RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } = &rec.kind else {
		return Err(format!("{name}: expected plain8"));
	};
	expect_len(u8_part, span_len(name, "u8 body", rows, cols)?, name, "u8 body")?;
	expect_len(s_row, span_len(name, "s_row", rows, s_row_per_row(fq))?, name, "s_row")?;
	if let Some(sp) = out_signs {
		expect_len(sp, span_len(name, "out_signs", rows / 32, 4)?, name, "out_signs")?;
	}
	let u8_raw = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
	let u8_tiled = pack_plain8_tiled(&u8_raw, rows, cols)?;
	let sr = read_s_row(fq, *s_row, name, rows)?;
	let sin = if load_sign_in {
		match sign_in {
			Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
			None => None,
		}
	} else {
		None
	};
	let os = match out_signs {
		Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
		None => None,
	};
	Ok((
		Plain8Dev {
			u8_w: DevBuf::from_slice(&u8_raw, s),
			s_row: sr.upload(s),
			sign_in: sin,
			out_signs: os,
			rows,
			cols,
			rot_in: *rot_in,
			rot_out: *rot_out,
		},
		DevBuf::from_slice(&u8_tiled, s),
	))
}

pub(super) fn load_plain8_rows(
	fq: &Fitq, name: &str, row_ranges: &[(usize, usize)], cols: usize, load_sign_in: bool,
	tiled: bool, s: Stream,
) -> Result<Plain8Dev, String> {
	let rec = fq.get(name)?;
	let need_rows = row_ranges.iter().map(|&(_, b)| b).max().unwrap_or(0);
	check_2d(rec, name, need_rows, cols)?;
	let (full_rows, _) = shape2(rec, name)?;
	let RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } = &rec.kind else {
		return Err(format!("{name}: expected plain8"));
	};
	expect_len(u8_part, span_len(name, "u8 body", full_rows, cols)?, name, "u8 body")?;
	expect_len(s_row, span_len(name, "s_row", full_rows, s_row_per_row(fq))?, name, "s_row")?;
	if let Some(sp) = out_signs {
		expect_len(sp, span_len(name, "out_signs", full_rows / 32, 4)?, name, "out_signs")?;
	}
	let total_rows =
		validate_row_ranges(name, row_ranges, full_rows, row_cut_align(*rot_out, out_signs.is_some()))?;
	let mut u8_sub = Vec::with_capacity(total_rows * cols);
	let mut sr_sub: Vec<super::SRowVec> = Vec::new();
	let sr_all = read_s_row(fq, *s_row, name, full_rows)?;
	let os_all = match out_signs {
		Some(sp) => Some(read_span_u32(fq, *sp, name)?),
		None => None,
	};
	let mut os_sub = os_all.as_ref().map(|_| Vec::<u32>::with_capacity(total_rows / 32));
	for &(r0, r1) in row_ranges {
		let sub_span = Span {
			shard: u8_part.shard,
			offset: u8_part.offset + (r0 * cols) as u64,
			len: (r1 - r0) * cols,
		};
		let chunk = fq.read_span(sub_span).map_err(|e| format!("{name}: {e}"))?;
		u8_sub.extend_from_slice(&chunk);
		sr_sub.push(sr_all.slice(r0..r1, name)?);
		if let (Some(all), Some(dst)) = (&os_all, &mut os_sub) {
			dst.extend_from_slice(slice(all, r0 / 32..r1 / 32, name, "out_signs rows")?);
		}
	}
	let u8_up = if tiled { pack_plain8_tiled(&u8_sub, total_rows, cols)? } else { u8_sub };
	let sin = if load_sign_in {
		match sign_in {
			Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
			None => None,
		}
	} else {
		None
	};
	Ok(Plain8Dev {
		u8_w: DevBuf::from_slice(&u8_up, s),
		s_row: super::SRowVec::merge(sr_sub)?.upload(s),
		sign_in: sin,
		out_signs: os_sub.map(|v| DevBuf::from_slice(&v, s)),
		rows: total_rows,
		cols,
		rot_in: *rot_in,
		rot_out: *rot_out,
	})
}

pub(super) fn load_plain8_cols(
	fq: &Fitq, name: &str, col0: usize, col1: usize, tiled: bool, s: Stream,
) -> Result<Plain8Dev, String> {
	let rec = fq.get(name)?;
	let (rows, cols) = shape2(rec, name)?;
	let sub_cols = col1 - col0;
	let RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } = &rec.kind else {
		return Err(format!("{name}: expected plain8"));
	};
	if col1 < col0 || col1 > cols {
		return Err(format!("{name}: column cut [{col0}..{col1}] outside {cols}"));
	}
	if *rot_in > 1 && (!col0.is_multiple_of(*rot_in) || !sub_cols.is_multiple_of(*rot_in)) {
		return Err(format!("{name}: column cut [{col0}..{col1}] crosses rot_in={rot_in}"));
	}
	expect_len(u8_part, span_len(name, "u8 body", rows, cols)?, name, "u8 body")?;
	expect_len(s_row, span_len(name, "s_row", rows, s_row_per_row(fq))?, name, "s_row")?;
	if let Some(sp) = out_signs {
		expect_len(sp, span_len(name, "out_signs", rows / 32, 4)?, name, "out_signs")?;
	}
	let u8_all = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
	let mut u8_sub = Vec::with_capacity(rows * sub_cols);
	for r in 0..rows {
		u8_sub.extend_from_slice(slice(&u8_all, r * cols + col0..r * cols + col1, name, "column cut")?);
	}
	let u8_up = if tiled { pack_plain8_tiled(&u8_sub, rows, sub_cols)? } else { u8_sub };
	let sr = read_s_row(fq, *s_row, name, rows)?;
	let sin = match sign_in {
		Some(sn) => {
			let full = read_signs_u32(fq, sn)?;
			if !col0.is_multiple_of(32) || !sub_cols.is_multiple_of(32) {
				return Err(format!("{name}: column cut [{col0}..{col1}] not 32-aligned for sign_in"));
			}
			Some(DevBuf::from_slice(slice(&full, col0 / 32..col1 / 32, name, "sign_in cols")?, s))
		}
		None => None,
	};
	let os = match out_signs {
		Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
		None => None,
	};
	Ok(Plain8Dev {
		u8_w: DevBuf::from_slice(&u8_up, s),
		s_row: sr.upload(s),
		sign_in: sin,
		out_signs: os,
		rows,
		cols: sub_cols,
		rot_in: *rot_in,
		rot_out: *rot_out,
	})
}

pub(super) fn load_plain8_concat_rows(
	fq: &Fitq, specs: &[(&str, &[(usize, usize)])], cols: usize, s: Stream,
) -> Result<Plain8Dev, String> {
	let &(first_name, _) =
		specs.first().ok_or_else(|| "plain8 concat requires at least one spec".to_string())?;
	let mut u8_cat = Vec::<u8>::new();
	let mut sr_cat: Vec<super::SRowVec> = Vec::new();
	let mut os_cat: Option<Vec<u32>> = None;
	let mut sign_in_name: Option<String> = None;
	let mut rot_in = 0usize;
	let mut rot_out = 0usize;
	let mut total_rows = 0usize;
	for &(name, ranges) in specs {
		let rec = fq.get(name)?;
		let RecordKind::Plain8 { rot_in: ri, rot_out: ro, sign_in: si, s_row, u8_part, out_signs } =
			&rec.kind
		else {
			return Err(format!("{name}: expected plain8"));
		};
		if rot_in == 0 {
			rot_in = *ri;
			rot_out = *ro;
			sign_in_name = si.clone();
			if out_signs.is_some() {
				os_cat = Some(Vec::new());
			}
		} else if rot_in != *ri
			|| rot_out != *ro
			|| sign_in_name != *si
			|| os_cat.is_some() != out_signs.is_some()
		{
			return Err(format!("{name}: incompatible sign_in/rot in concat"));
		}
		let (full_rows, full_cols) = shape2(rec, name)?;
		if full_cols != cols {
			return Err(format!("{name}: concat needs {cols} columns, record has {full_cols}"));
		}
		let u8_bytes =
			full_rows.checked_mul(cols).ok_or_else(|| format!("{name}: u8 body size overflow"))?;
		let sr_bytes = full_rows
			.checked_mul(s_row_per_row(fq))
			.ok_or_else(|| format!("{name}: s_row size overflow"))?;
		expect_len(u8_part, u8_bytes, name, "u8 body")?;
		expect_len(s_row, sr_bytes, name, "s_row")?;
		if let Some(sp) = out_signs {
			expect_len(sp, span_len(name, "out_signs", full_rows / 32, 4)?, name, "out_signs")?;
		}
		let sr_all = read_s_row(fq, *s_row, name, full_rows)?;
		let os_all = match out_signs {
			Some(sp) => Some(read_span_u32(fq, *sp, name)?),
			None => None,
		};
		let sub_rows =
			validate_row_ranges(name, ranges, full_rows, row_cut_align(*ro, out_signs.is_some()))?;
		for &(r0, r1) in ranges {
			let byte_off = r0.checked_mul(cols).ok_or_else(|| format!("{name}: row offset overflow"))?;
			let sub_span = Span {
				shard: u8_part.shard,
				offset: u8_part
					.offset
					.checked_add(byte_off as u64)
					.ok_or_else(|| format!("{name}: span offset overflow"))?,
				len: (r1 - r0) * cols,
			};
			let chunk = fq.read_span(sub_span).map_err(|e| format!("{name}: {e}"))?;
			u8_cat.extend_from_slice(&chunk);
			sr_cat.push(sr_all.slice(r0..r1, name)?);
			if let (Some(all), Some(dst)) = (&os_all, &mut os_cat) {
				dst.extend_from_slice(slice(all, r0 / 32..r1 / 32, name, "out_signs rows")?);
			}
		}
		total_rows =
			total_rows.checked_add(sub_rows).ok_or_else(|| format!("{name}: total rows overflow"))?;
	}
	validate_quant_rot(first_name, total_rows, cols, rot_in, rot_out, os_cat.is_some())?;
	let u8_tiled = pack_plain8_tiled(&u8_cat, total_rows, cols)?;
	let sin = match sign_in_name {
		Some(sn) => Some(DevBuf::from_slice(&read_checked_sign_in(fq, &sn, cols, first_name)?, s)),
		None => None,
	};
	Ok(Plain8Dev {
		u8_w: DevBuf::from_slice(&u8_tiled, s),
		s_row: super::SRowVec::merge(sr_cat)?.upload(s),
		sign_in: sin,
		out_signs: os_cat.map(|v| DevBuf::from_slice(&v, s)),
		rows: total_rows,
		cols,
		rot_in,
		rot_out,
	})
}

/// DFlash2 drafter linear: one packed (`t6` / v2 `fq4`/`fq5`/`fq6`) or `plain8` (unrotated
/// `rot_in=1` or rotated `rot_in=128`) projection, optionally row- or column-sliced for TP.
pub(crate) fn load_drafter_linear(
	fq: &Fitq, name: &str, row_range: Option<(usize, usize)>, col_range: Option<(usize, usize)>,
	s: Stream,
) -> Result<ProjDev, String> {
	let rec = fq.get(name)?;
	let (full_rows, full_cols) = shape2(rec, name)?;
	match &rec.kind {
		RecordKind::Packed { .. } => {
			let dev = match (row_range, col_range) {
				(Some((r0, r1)), None) => load_packed_rows(fq, name, &[(r0, r1)], full_cols, true, s)?,
				(None, Some((c0, c1))) => load_packed_cols(fq, name, c0, c1, s)?,
				(None, None) => load_packed_rows(fq, name, &[(0, full_rows)], full_cols, true, s)?,
				(Some(_), Some(_)) => {
					return Err(format!("{name}: drafter linear takes a row or a column cut, not both"));
				}
			};
			if dev.rot_out != 1 {
				return Err(format!("{name}: drafter linears need rot_out=1, got {}", dev.rot_out));
			}
			Ok(ProjDev::Packed(dev))
		}
		RecordKind::Plain8 { .. } => {
			let dev = match (row_range, col_range) {
				(Some((r0, r1)), None) => load_plain8_rows(fq, name, &[(r0, r1)], full_cols, true, true, s)?,
				(None, Some((c0, c1))) => load_plain8_cols(fq, name, c0, c1, true, s)?,
				(None, None) => load_plain8_rows(fq, name, &[(0, full_rows)], full_cols, true, true, s)?,
				(Some(_), Some(_)) => {
					return Err(format!("{name}: drafter linear takes a row or a column cut, not both"));
				}
			};
			if dev.rot_out != 1 {
				return Err(format!("{name}: drafter linears need rot_out=1, got {}", dev.rot_out));
			}
			if dev.rot_in != 1 && dev.rot_in != 128 {
				return Err(format!(
					"{name}: plain8 drafter linears support rot_in=1 or 128, got {}",
					dev.rot_in
				));
			}
			Ok(ProjDev::Plain8(dev))
		}
		_ => Err(format!("{name}: drafter linears must be packed or plain8")),
	}
}

/// Gather an arbitrary subset of rows from `lm_head.weight` (for a drafter's `hot_vocab`) into a
/// compact `ProjDev` on `s`. Preserves the target's `plain8` or `exact` BF16 storage without
/// repacking math; `hot_ids.len()` must be a positive multiple of 16.
pub(crate) fn load_lm_head_hot_rows(
	fq: &Fitq, name: &str, hot_ids: &[u32], cols: usize, s: Stream,
) -> Result<ProjDev, String> {
	if hot_ids.is_empty() || !hot_ids.len().is_multiple_of(16) {
		return Err(format!(
			"{name}: hot_vocab slice length {} must be a positive multiple of 16",
			hot_ids.len()
		));
	}
	let rec = fq.get(name)?;
	let (full_rows, full_cols) = shape2(rec, name)?;
	if full_cols != cols {
		return Err(format!("{name}: expected {cols} cols, got {full_cols}"));
	}
	for &id in hot_ids {
		if (id as usize) >= full_rows {
			return Err(format!("{name}: hot_vocab token id {id} >= vocab {full_rows}"));
		}
	}
	match &rec.kind {
		RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } => {
			if *rot_out != 1 || out_signs.is_some() {
				return Err(format!(
					"{name}: hot_vocab requires unrotated output rows (rot_out=1), got rot_out={rot_out}"
				));
			}
			validate_quant_rot(name, hot_ids.len(), cols, *rot_in, *rot_out, false)?;
			expect_len(u8_part, span_len(name, "u8 body", full_rows, cols)?, name, "u8 body")?;
			expect_len(s_row, span_len(name, "s_row", full_rows, s_row_per_row(fq))?, name, "s_row")?;
			let u8_all = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
			let sr_all = read_s_row(fq, *s_row, name, full_rows)?;
			let mut u8_sub = Vec::with_capacity(hot_ids.len() * cols);
			for &id in hot_ids {
				let r = id as usize;
				u8_sub.extend_from_slice(slice(&u8_all, r * cols..(r + 1) * cols, name, "hot u8 row")?);
			}
			let sr_sub = sr_all.gather(hot_ids, name)?;
			let sin = match sign_in {
				Some(sn) => Some(DevBuf::from_slice(&read_checked_sign_in(fq, sn, cols, name)?, s)),
				None => None,
			};
			let u8_tiled = pack_plain8_tiled(&u8_sub, hot_ids.len(), cols)?;
			Ok(ProjDev::Plain8(Plain8Dev {
				u8_w: DevBuf::from_slice(&u8_tiled, s),
				s_row: sr_sub.upload(s),
				sign_in: sin,
				out_signs: None,
				rows: hot_ids.len(),
				cols,
				rot_in: *rot_in,
				rot_out: 1,
			}))
		}
		RecordKind::Exact { dtype, .. } => {
			if dtype != "BF16" {
				return Err(format!("{name}: expected BF16 lm_head, got {dtype}"));
			}
			let all = read_exact_bf16(fq, name)?;
			let mut sub = Vec::with_capacity(hot_ids.len() * cols);
			for &id in hot_ids {
				let r = id as usize;
				sub.extend_from_slice(slice(&all, r * cols..(r + 1) * cols, name, "hot bf16 row")?);
			}
			Ok(ProjDev::Exact(ExactDev { w: DevBuf::from_slice(&sub, s), rows: hot_ids.len(), cols }))
		}
		RecordKind::Packed { rot_out, .. } => {
			if *rot_out != 1 {
				return Err(format!(
					"{name}: hot_vocab requires unrotated output rows (rot_out=1), got rot_out={rot_out}"
				));
			}
			let orig = fq.decode_unrotated_f32(name)?;
			let mut sub = Vec::with_capacity(hot_ids.len() * cols);
			for &id in hot_ids {
				let r = id as usize;
				for &v in slice(&orig, r * cols..(r + 1) * cols, name, "hot packed row")? {
					// Round-to-nearest-even FP32 -> BF16.
					let bits = v.to_bits();
					let round = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
					sub.push((round >> 16) as u16);
				}
			}
			Ok(ProjDev::Exact(ExactDev { w: DevBuf::from_slice(&sub, s), rows: hot_ids.len(), cols }))
		}
		_ => Err(format!("{name}: unsupported lm_head storage kind for hot_vocab")),
	}
}

fn load_packed_rows(
	fq: &Fitq, name: &str, row_ranges: &[(usize, usize)], cols: usize, load_sign_in: bool, s: Stream,
) -> Result<PackedDev, String> {
	let rec = fq.get(name)?;
	let need_rows = row_ranges.iter().map(|&(_, b)| b).max().unwrap_or(0);
	check_2d(rec, name, need_rows, cols)?;
	let (full_rows, _) = shape2(rec, name)?;
	let RecordKind::Packed { code, unit, rot_in, rot_out, sign_in, s_row, streams, out_signs } =
		&rec.kind
	else {
		return Err(format!("{name}: expected packed"));
	};
	let (is_t6, fq_id) = packed_dispatch(name, *code)?;
	let total_rows =
		validate_row_ranges(name, row_ranges, full_rows, row_cut_align(*rot_out, out_signs.is_some()))?;
	validate_quant_rot(name, total_rows, cols, *rot_in, *rot_out, out_signs.is_some())?;
	expect_len(s_row, span_len(name, "s_row", full_rows, s_row_per_row(fq))?, name, "s_row")?;
	if let Some(sp) = out_signs {
		expect_len(sp, span_len(name, "out_signs", full_rows / 32, 4)?, name, "out_signs")?;
	}
	let st_all = read_span_u32(fq, *streams, name)?;
	let st_sub = if fq.version == 2 {
		packed_streams_row_slice_major(&st_all, full_rows, cols, code.w, row_ranges, name)?
	} else {
		packed_streams_row_slice(&st_all, full_rows, cols, code.w, row_ranges, name)?
	};
	let sr_all = read_s_row(fq, *s_row, name, full_rows)?;
	let mut sr_sub: Vec<super::SRowVec> = Vec::new();
	let os_all = match out_signs {
		Some(sp) => Some(read_span_u32(fq, *sp, name)?),
		None => None,
	};
	let mut os_sub = os_all.as_ref().map(|_| Vec::<u32>::with_capacity(total_rows / 32));
	for &(r0, r1) in row_ranges {
		sr_sub.push(sr_all.slice(r0..r1, name)?);
		if let (Some(all), Some(dst)) = (&os_all, &mut os_sub) {
			dst.extend_from_slice(slice(all, r0 / 32..r1 / 32, name, "out_signs rows")?);
		}
	}
	let sin = if load_sign_in {
		match sign_in {
			Some(sn) => Some(DevBuf::from_slice(&read_checked_sign_in(fq, sn, cols, name)?, s)),
			None => None,
		}
	} else {
		None
	};
	Ok(PackedDev {
		is_t6,
		fq_id,
		streams: DevBuf::from_slice(&st_sub, s),
		s_row: super::SRowVec::merge(sr_sub)?.upload(s),
		unit: *unit,
		sign_in: sin,
		out_signs: os_sub.map(|v| DevBuf::from_slice(&v, s)),
		rows: total_rows,
		cols,
		rot_in: *rot_in,
		rot_out: *rot_out,
	})
}

fn load_packed_cols(
	fq: &Fitq, name: &str, col0: usize, col1: usize, s: Stream,
) -> Result<PackedDev, String> {
	let rec = fq.get(name)?;
	let (rows, cols) = shape2(rec, name)?;
	if col1 < col0 || col1 > cols {
		return Err(format!("{name}: column cut [{col0}..{col1}] outside {cols}"));
	}
	let sub_cols = col1 - col0;
	let RecordKind::Packed { code, unit, rot_in, rot_out, sign_in, s_row, streams, out_signs } =
		&rec.kind
	else {
		return Err(format!("{name}: expected packed"));
	};
	let (is_t6, fq_id) = packed_dispatch(name, *code)?;
	if !col0.is_multiple_of(32) || !sub_cols.is_multiple_of(32) {
		return Err(format!("{name}: packed column cut [{col0}..{col1}] not 32-aligned"));
	}
	if *rot_in > 1 && (!col0.is_multiple_of(*rot_in) || !sub_cols.is_multiple_of(*rot_in)) {
		return Err(format!("{name}: column cut [{col0}..{col1}] crosses rot_in={rot_in}"));
	}
	validate_quant_rot(name, rows, sub_cols, *rot_in, *rot_out, out_signs.is_some())?;
	expect_len(s_row, span_len(name, "s_row", rows, s_row_per_row(fq))?, name, "s_row")?;
	if let Some(sp) = out_signs {
		expect_len(sp, span_len(name, "out_signs", rows / 32, 4)?, name, "out_signs")?;
	}
	let st_all = read_span_u32(fq, *streams, name)?;
	let st_sub = if fq.version == 2 {
		packed_streams_col_slice_major(&st_all, rows, cols, code.w, col0, col1, name)?
	} else {
		packed_streams_col_slice(&st_all, rows, cols, code.w, col0, col1, name)?
	};
	let sr = read_s_row(fq, *s_row, name, rows)?;
	let sin = match sign_in {
		Some(sn) => {
			let full = read_signs_u32(fq, sn)?;
			Some(DevBuf::from_slice(slice(&full, col0 / 32..col1 / 32, name, "sign_in cols")?, s))
		}
		None => None,
	};
	let os = match out_signs {
		Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
		None => None,
	};
	Ok(PackedDev {
		is_t6,
		fq_id,
		streams: DevBuf::from_slice(&st_sub, s),
		s_row: sr.upload(s),
		unit: *unit,
		sign_in: sin,
		out_signs: os,
		rows,
		cols: sub_cols,
		rot_in: *rot_in,
		rot_out: *rot_out,
	})
}

fn load_packed_concat_rows(
	fq: &Fitq, specs: &[(&str, &[(usize, usize)])], cols: usize, s: Stream,
) -> Result<PackedDev, String> {
	let mut st_parts: Vec<(Vec<u32>, usize)> = Vec::new();
	let mut sr_cat: Vec<super::SRowVec> = Vec::new();
	let mut os_cat: Option<Vec<u32>> = None;
	let mut sign_in_name: Option<String> = None;
	let mut code_opt: Option<CodeType> = None;
	let mut unit = 0.0f32;
	let mut rot_in = 0usize;
	let mut rot_out = 0usize;
	let mut total_rows = 0usize;
	for &(name, ranges) in specs {
		let rec = fq.get(name)?;
		let RecordKind::Packed {
			code,
			unit: u,
			rot_in: ri,
			rot_out: ro,
			sign_in: si,
			s_row,
			streams,
			out_signs,
		} = &rec.kind
		else {
			return Err(format!("{name}: expected packed"));
		};
		let _ = packed_dispatch(name, *code)?;
		if code_opt.is_none() {
			code_opt = Some(*code);
			unit = *u;
			rot_in = *ri;
			rot_out = *ro;
			sign_in_name = si.clone();
			if out_signs.is_some() {
				os_cat = Some(Vec::new());
			}
		} else if code_opt != Some(*code)
			|| unit.to_bits() != u.to_bits()
			|| rot_in != *ri
			|| rot_out != *ro
			|| sign_in_name != *si
			|| os_cat.is_some() != out_signs.is_some()
		{
			return Err(format!("{name}: incompatible code/unit/sign_in/rot in packed concat"));
		}
		let (full_rows, full_cols) = shape2(rec, name)?;
		if full_cols != cols {
			return Err(format!("{name}: concat needs {cols} columns, record has {full_cols}"));
		}
		expect_len(s_row, span_len(name, "s_row", full_rows, s_row_per_row(fq))?, name, "s_row")?;
		if let Some(sp) = out_signs {
			expect_len(sp, span_len(name, "out_signs", full_rows / 32, 4)?, name, "out_signs")?;
		}
		let sub_rows =
			validate_row_ranges(name, ranges, full_rows, row_cut_align(*ro, out_signs.is_some()))?;
		let st_all = read_span_u32(fq, *streams, name)?;
		let (st_sub, local_ntr) = if fq.version == 2 {
			(
				packed_streams_row_slice_major(&st_all, full_rows, cols, code.w, ranges, name)?,
				ranges.iter().map(|(a, b)| (b - a) / 16).sum(),
			)
		} else {
			(
				packed_streams_row_slice(&st_all, full_rows, cols, code.w, ranges, name)?,
				ranges.iter().map(|(a, b)| (b - a) / 16).sum(),
			)
		};
		st_parts.push((st_sub, local_ntr));
		let sr_all = read_s_row(fq, *s_row, name, full_rows)?;
		let os_all = match out_signs {
			Some(sp) => Some(read_span_u32(fq, *sp, name)?),
			None => None,
		};
		for &(r0, r1) in ranges {
			sr_cat.push(sr_all.slice(r0..r1, name)?);
			if let (Some(all), Some(dst)) = (&os_all, &mut os_cat) {
				dst.extend_from_slice(slice(all, r0 / 32..r1 / 32, name, "out_signs rows")?);
			}
		}
		total_rows += sub_rows;
	}
	let code = code_opt.ok_or_else(|| "packed concat requires at least one spec".to_string())?;
	let (is_t6, fq_id) =
		packed_dispatch(specs.first().map(|(n, _)| *n).unwrap_or("packed_concat"), code)?;
	let st_cat = if fq.version == 2 {
		let ntc = cols / 16;
		let mut out = Vec::with_capacity(st_parts.iter().map(|(v, _)| v.len()).sum());
		for tc in 0..ntc {
			for (sub, local_ntr) in &st_parts {
				for tr in 0..*local_ntr {
					out.extend_from_slice(slice(
						sub,
						(tc * local_ntr + tr) * code.w..(tc * local_ntr + tr + 1) * code.w,
						"packed concat",
						"packed stream rows",
					)?);
				}
			}
		}
		out
	} else {
		st_parts.into_iter().flat_map(|(v, _)| v).collect()
	};
	validate_quant_rot(
		specs.first().map(|(n, _)| *n).unwrap_or("packed_concat"),
		total_rows,
		cols,
		rot_in,
		rot_out,
		os_cat.is_some(),
	)?;
	let sin = match sign_in_name {
		Some(sn) => Some(DevBuf::from_slice(
			&read_checked_sign_in(fq, &sn, cols, specs.first().map(|(n, _)| *n).unwrap_or("packed_concat"))?,
			s,
		)),
		None => None,
	};
	Ok(PackedDev {
		is_t6,
		fq_id,
		streams: DevBuf::from_slice(&st_cat, s),
		s_row: super::SRowVec::merge(sr_cat)?.upload(s),
		unit,
		sign_in: sin,
		out_signs: os_cat.map(|v| DevBuf::from_slice(&v, s)),
		rows: total_rows,
		cols,
		rot_in,
		rot_out,
	})
}

pub(super) fn load_proj_rows(
	fq: &Fitq, name: &str, row_ranges: &[(usize, usize)], cols: usize, load_sign_in: bool, s: Stream,
) -> Result<ProjDev, String> {
	let rec = fq.get(name)?;
	match &rec.kind {
		RecordKind::Exact { .. } => {
			let (full_rows, full_cols) = shape2(rec, name)?;
			if full_cols != cols {
				return Err(format!("{name}: expected {cols} cols, got {full_cols}"));
			}
			let total_rows = validate_row_ranges(name, row_ranges, full_rows, 1)?;
			let full = read_exact_bf16(fq, name)?;
			let cap =
				total_rows.checked_mul(cols).ok_or_else(|| format!("{name}: exact row slice overflow"))?;
			let mut out = Vec::with_capacity(cap);
			for &(r0, r1) in row_ranges {
				out.extend_from_slice(slice(&full, r0 * cols..r1 * cols, name, "row range")?);
			}
			Ok(ProjDev::Exact(ExactDev { w: DevBuf::from_slice(&out, s), rows: total_rows, cols }))
		}
		RecordKind::Plain8 { .. } => {
			let p = load_plain8_rows(fq, name, row_ranges, cols, load_sign_in, true, s)?;
			validate_quant_rot(name, p.rows, p.cols, p.rot_in, p.rot_out, p.out_signs.is_some())?;
			Ok(ProjDev::Plain8(p))
		}
		RecordKind::Packed { .. } => {
			Ok(ProjDev::Packed(load_packed_rows(fq, name, row_ranges, cols, load_sign_in, s)?))
		}
		_ => Err(format!("{name}: expected exact BF16, plain8, or packed T4/T6")),
	}
}

pub(super) fn load_proj_cols(
	fq: &Fitq, name: &str, col0: usize, col1: usize, s: Stream,
) -> Result<ProjDev, String> {
	let rec = fq.get(name)?;
	match &rec.kind {
		RecordKind::Exact { .. } => {
			let (rows, cols) = shape2(rec, name)?;
			if col1 < col0 || col1 > cols {
				return Err(format!("{name}: column cut [{col0}..{col1}] outside {cols}"));
			}
			let full = read_exact_bf16(fq, name)?;
			let sub_cols = col1 - col0;
			let mut out = Vec::with_capacity(rows * sub_cols);
			for r in 0..rows {
				out.extend_from_slice(slice(&full, r * cols + col0..r * cols + col1, name, "column cut")?);
			}
			Ok(ProjDev::Exact(ExactDev { w: DevBuf::from_slice(&out, s), rows, cols: sub_cols }))
		}
		RecordKind::Plain8 { .. } => {
			let p = load_plain8_cols(fq, name, col0, col1, true, s)?;
			validate_quant_rot(name, p.rows, p.cols, p.rot_in, p.rot_out, p.out_signs.is_some())?;
			Ok(ProjDev::Plain8(p))
		}
		RecordKind::Packed { .. } => Ok(ProjDev::Packed(load_packed_cols(fq, name, col0, col1, s)?)),
		_ => Err(format!("{name}: expected exact BF16, plain8, or packed T4/T6")),
	}
}

pub(super) fn load_proj_concat_rows(
	fq: &Fitq, specs: &[(&str, &[(usize, usize)])], cols: usize, s: Stream,
) -> Result<ProjDev, String> {
	let &(first_name, _) =
		specs.first().ok_or_else(|| "load_proj_concat_rows requires at least one spec".to_string())?;
	match &fq.get(first_name)?.kind {
		RecordKind::Exact { .. } => {
			let mut out = Vec::<u16>::new();
			let mut total_rows = 0usize;
			for &(name, ranges) in specs {
				let rec = fq.get(name)?;
				let (full_rows, full_cols) = shape2(rec, name)?;
				if full_cols != cols {
					return Err(format!("{name}: expected {cols} cols, got {full_cols}"));
				}
				let sub_rows = validate_row_ranges(name, ranges, full_rows, 1)?;
				let full = read_exact_bf16(fq, name)?;
				for &(r0, r1) in ranges {
					out.extend_from_slice(slice(&full, r0 * cols..r1 * cols, name, "row range")?);
				}
				total_rows =
					total_rows.checked_add(sub_rows).ok_or_else(|| format!("{name}: total rows overflow"))?;
			}
			Ok(ProjDev::Exact(ExactDev { w: DevBuf::from_slice(&out, s), rows: total_rows, cols }))
		}
		RecordKind::Plain8 { .. } => Ok(ProjDev::Plain8(load_plain8_concat_rows(fq, specs, cols, s)?)),
		RecordKind::Packed { .. } => Ok(ProjDev::Packed(load_packed_concat_rows(fq, specs, cols, s)?)),
		_ => Err(format!("{first_name}: expected exact BF16, plain8, or packed T4/T6")),
	}
}

pub(super) fn can_concat_kinds(a: &RecordKind, b: &RecordKind) -> bool {
	match (a, b) {
		(RecordKind::Exact { dtype: da, .. }, RecordKind::Exact { dtype: db, .. }) => {
			da == "BF16" && db == "BF16"
		}
		(
			RecordKind::Plain8 { rot_in: ria, rot_out: roa, sign_in: sia, out_signs: osa, .. },
			RecordKind::Plain8 { rot_in: rib, rot_out: rob, sign_in: sib, out_signs: osb, .. },
		) => ria == rib && roa == rob && sia == sib && osa.is_some() == osb.is_some(),
		(
			RecordKind::Packed {
				code: ca,
				unit: ua,
				rot_in: ria,
				rot_out: roa,
				sign_in: sia,
				out_signs: osa,
				..
			},
			RecordKind::Packed {
				code: cb,
				unit: ub,
				rot_in: rib,
				rot_out: rob,
				sign_in: sib,
				out_signs: osb,
				..
			},
		) => {
			ca == cb
				&& ua.to_bits() == ub.to_bits()
				&& ria == rib
				&& roa == rob
				&& sia == sib
				&& osa.is_some() == osb.is_some()
		}
		_ => false,
	}
}

/// Load a paired row-sharded projection (`k_proj` + `v_proj` or `gate_proj` + `up_proj`).
/// Concatenates into a single GEMM when both tensors share compatible encoding/rotation
/// metadata; otherwise keeps them split (e.g. when `v_proj` uses onesided `rot_out=1`
/// while `k_proj` uses `rot_out=128`).
pub(super) fn load_paired_proj(
	fq: &Fitq, first_name: &str, second_name: &str, r0: usize, r1: usize, cols: usize, s: Stream,
) -> Result<PairedProj, String> {
	let ra = fq.get(first_name)?;
	let rb = fq.get(second_name)?;
	let ranges = [(r0, r1)];
	if can_concat_kinds(&ra.kind, &rb.kind) {
		Ok(PairedProj::Concat(load_proj_concat_rows(
			fq,
			&[(first_name, &ranges), (second_name, &ranges)],
			cols,
			s,
		)?))
	} else {
		Ok(PairedProj::Split {
			first: Box::new(load_proj_rows(fq, first_name, &ranges, cols, true, s)?),
			second: Box::new(load_proj_rows(fq, second_name, &ranges, cols, true, s)?),
		})
	}
}

pub(super) fn upload_bf16_concat_rows(
	fq: &Fitq, specs: &[(&str, usize, usize)], cols: usize, s: Stream,
) -> Result<DevBuf<u16>, String> {
	let mut out = Vec::<u16>::new();
	for &(name, r0, r1) in specs {
		check_2d(fq.get(name)?, name, r1, cols)?;
		let full = read_exact_bf16(fq, name)?;
		out.extend_from_slice(slice(&full, r0 * cols..r1 * cols, name, "row range")?);
	}
	Ok(DevBuf::from_slice(&out, s))
}

#[cfg(test)]
mod tests {
	use super::*;

	fn span(len: usize) -> Span {
		Span { shard: 0, offset: 0, len }
	}

	#[test]
	fn concat_compatibility_splits_onesided_v_proj() {
		let k = RecordKind::Plain8 {
			rot_in: 1024,
			rot_out: 128,
			sign_in: Some("s0".into()),
			s_row: span(2048),
			u8_part: span(1024 * 5120),
			out_signs: Some(span(128)),
		};
		let v_onesided = RecordKind::Plain8 {
			rot_in: 1024,
			rot_out: 1,
			sign_in: Some("s0".into()),
			s_row: span(2048),
			u8_part: span(1024 * 5120),
			out_signs: None,
		};
		let k_same = k.clone();
		assert!(can_concat_kinds(&k, &k_same));
		assert!(!can_concat_kinds(&k, &v_onesided));
	}

	#[test]
	fn packed_stream_row_and_col_slicing() {
		// 32 rows (2 row tiles), 64 cols (4 col tiles), code_w = 2 => 2 * 4 * 2 = 16 u32s.
		let streams: Vec<u32> = (0..16).collect();
		let row1 = packed_streams_row_slice(&streams, 32, 64, 2, &[(16, 32)], "t").unwrap();
		assert_eq!(row1, (8..16).collect::<Vec<u32>>());
		let col_mid = packed_streams_col_slice(&streams, 32, 64, 2, 16, 48, "t").unwrap();
		assert_eq!(col_mid, vec![2, 3, 4, 5, 10, 11, 12, 13]);
	}

	#[test]
	fn packed_stream_input_major_slicing() {
		// 32 rows (2 row tiles), 64 cols (4 col tiles), code_w = 2; tile (tc, tr)
		// lives at index (tc * 2 + tr) * 2.
		let streams: Vec<u32> = (0..16).collect();
		let row1 = packed_streams_row_slice_major(&streams, 32, 64, 2, &[(16, 32)], "t").unwrap();
		assert_eq!(row1, vec![2, 3, 6, 7, 10, 11, 14, 15]);
		let col_mid = packed_streams_col_slice_major(&streams, 32, 64, 2, 16, 48, "t").unwrap();
		assert_eq!(col_mid, vec![4, 5, 6, 7, 8, 9, 10, 11]);
		assert!(packed_streams_row_slice_major(&streams[..15], 32, 64, 2, &[(16, 32)], "t").is_err());
		assert!(packed_streams_col_slice_major(&streams[..15], 32, 64, 2, 16, 48, "t").is_err());
	}

	#[test]
	fn row_cut_align_covers_the_rotation_group() {
		// out_signs indexes 32-row groups, but fk_had_out128 rotates 128-row groups,
		// so a rot_out=128 tensor needs 128-aligned cuts, not 32.
		assert_eq!(row_cut_align(128, true), 128);
		assert_eq!(row_cut_align(128, false), 128);
		assert_eq!(row_cut_align(1, true), 32);
		assert_eq!(row_cut_align(1, false), 16);

		// A 32-aligned cut that is not 128-aligned is rejected for rot_out=128...
		assert!(validate_row_ranges("rot", &[(32, 160)], 512, row_cut_align(128, true)).is_err());
		// ...but accepted for an unrotated tensor.
		assert!(validate_row_ranges("flat", &[(32, 160)], 512, row_cut_align(1, true)).is_ok());
		assert!(validate_row_ranges("ok", &[(128, 256)], 512, row_cut_align(128, true)).is_ok());
	}

	#[test]
	fn span_len_reports_overflow_instead_of_wrapping() {
		assert_eq!(span_len("ok", "s_row", 128, 2).unwrap(), 256);
		assert!(span_len("huge", "s_row", usize::MAX / 2 + 1, 2).is_err());
	}

	#[test]
	fn validate_quant_rot_rejects_bad_params() {
		assert!(validate_quant_rot("ok", 128, 5120, 1024, 128, true).is_ok());
		assert!(validate_quant_rot("onesided", 128, 5120, 1024, 1, false).is_ok());
		assert!(validate_quant_rot("no_os", 128, 5120, 1024, 128, false).is_err());
		assert!(validate_quant_rot("bad_rot_in", 128, 5120, 2048, 128, true).is_err());
		assert!(validate_quant_rot("wide_unrot_128", 128, 10240, 1, 1, false).is_ok());
		assert!(validate_quant_rot("huge_unrot_unaligned", 128, 17440, 1, 1, false).is_err());
		assert!(validate_quant_rot("os_unaligned", 48, 5120, 1024, 1, true).is_err());
		assert!(validate_quant_rot("os_aligned", 64, 5120, 1024, 1, true).is_ok());
	}
}

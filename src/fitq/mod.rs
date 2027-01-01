//! FITQ container reader: v1 `.fitq` files and v2 `fitq_manifest.json` + sharded
//! `safetensors` folders.
//!
//! Tensor parts are read via `pread` on demand so multi-tens-of-gigabyte checkpoints
//! stream straight to GPU without pinning page cache. v2 packed/plain8 decoding lands
//! with the `fq` codec; until then those records open but refuse to decode.

pub mod codec;
pub(crate) mod v2;

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde_json::Value;

use codec::CodeType;

pub const FITQ_MAGIC: &[u8; 4] = b"FITQ";

#[derive(Debug, Clone, Copy)]
pub struct Span {
	/// Shard index into `meta.shards` (always 0 for v1).
	pub shard: usize,
	/// Byte offset relative to the shard's data start (`payload_offset` for v1).
	pub offset: u64,
	pub len: usize,
}

#[derive(Debug, Clone)]
pub enum RecordKind {
	Packed {
		code: CodeType,
		unit: f32,
		rot_in: usize,
		rot_out: usize,
		sign_in: Option<String>,
		s_row: Span,
		streams: Span,
		out_signs: Option<Span>,
	},
	Plain8 {
		rot_in: usize,
		rot_out: usize,
		sign_in: Option<String>,
		s_row: Span,
		u8_part: Span,
		out_signs: Option<Span>,
	},
	Int8Row {
		scale: Span,
		u8_part: Span,
	},
	PackedRow {
		code: CodeType,
		unit: f32,
		scale: Span,
		streams: Span,
	},
	Exact {
		dtype: String,
		data: Span,
	},
	Signs {
		n: usize,
		block: usize,
		bits: Span,
	},
}

#[derive(Debug, Clone)]
pub struct TensorRec {
	pub name: String,
	pub layer: i64,
	pub role: String,
	pub shape: Vec<usize>,
	pub kind: RecordKind,
}

impl TensorRec {
	fn part_spans(&self) -> Vec<(&'static str, Span)> {
		match &self.kind {
			RecordKind::Packed { s_row, streams, out_signs, .. } => {
				let mut v = vec![("s_row", *s_row), ("streams", *streams)];
				if let Some(sp) = out_signs {
					v.push(("out_signs", *sp));
				}
				v
			}
			RecordKind::Plain8 { s_row, u8_part, out_signs, .. } => {
				let mut v = vec![("s_row", *s_row), ("u8", *u8_part)];
				if let Some(sp) = out_signs {
					v.push(("out_signs", *sp));
				}
				v
			}
			RecordKind::Int8Row { scale, u8_part } => vec![("scale", *scale), ("u8", *u8_part)],
			RecordKind::PackedRow { scale, streams, .. } => vec![("scale", *scale), ("streams", *streams)],
			RecordKind::Exact { data, .. } => vec![("data", *data)],
			RecordKind::Signs { bits, .. } => vec![("bits", *bits)],
		}
	}
}

pub struct Fitq {
	pub path: PathBuf,
	pub folder: PathBuf,
	pub version: u32,
	files: Vec<File>,
	data_offsets: Vec<u64>,
	pub file_len: u64,
	pub payload_offset: u64,
	pub meta: Value,
	pub tensors: BTreeMap<String, TensorRec>,
}

impl Fitq {
	pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
		let p = path.as_ref();
		if p.is_dir() && p.join("fitq_manifest.json").is_file() {
			return v2::open_v2(p);
		}
		if p.file_name().is_some_and(|n| n == "fitq_manifest.json") {
			let folder = p.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
			return v2::open_v2(&folder);
		}
		let (folder, file_path) = if p.is_dir() {
			let mut fitqs: Vec<PathBuf> = fs::read_dir(p)
				.map_err(|e| format!("read_dir {}: {e}", p.display()))?
				.filter_map(|e| e.ok().map(|e| e.path()))
				.filter(|ep| ep.is_file() && ep.extension().and_then(|s| s.to_str()) == Some("fitq"))
				.collect();
			fitqs.sort();
			match fitqs.len() {
				1 => (p.to_path_buf(), fitqs.remove(0)),
				0 => return Err(format!("no .fitq file in {}", p.display())),
				_ => return Err(format!("multiple .fitq files in {}", p.display())),
			}
		} else {
			let folder = p.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
			(folder, p.to_path_buf())
		};

		let file = File::open(&file_path).map_err(|e| format!("open {}: {e}", file_path.display()))?;
		let file_len = file.metadata().map_err(|e| format!("stat {}: {e}", file_path.display()))?.len();
		if file_len < 64 {
			return Err(format!("{}: file shorter than 64 bytes", file_path.display()));
		}
		let mut pre = [0u8; 16];
		file.read_exact_at(&mut pre, 0).map_err(|e| format!("read prefix: {e}"))?;
		if &pre[..4] != FITQ_MAGIC {
			return Err(format!("bad FITQ magic {:?}", &pre[..4]));
		}
		let cver = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]);
		if cver != 1 {
			return Err(format!("unsupported FITQ container version {cver}"));
		}
		let h_len = u64::from_le_bytes(pre[8..16].try_into().unwrap());
		let payload_offset =
			16u64.checked_add(h_len).ok_or_else(|| "header length overflow".to_string())?;
		if payload_offset % 64 != 0 || payload_offset > file_len {
			return Err(format!("invalid header boundary {payload_offset} (file_len={file_len})"));
		}

		let mut raw_hdr = vec![0u8; h_len as usize];
		file.read_exact_at(&mut raw_hdr, 16).map_err(|e| format!("read header: {e}"))?;
		let trimmed_len = raw_hdr.iter().rposition(|&b| b != b' ').map_or(0, |i| i + 1);
		if (16 + trimmed_len).div_ceil(64) * 64 != payload_offset as usize {
			return Err("non-minimal header space padding".to_string());
		}
		let hdr: Value =
			serde_json::from_slice(&raw_hdr[..trimmed_len]).map_err(|e| format!("header JSON: {e}"))?;
		let obj = hdr.as_object().ok_or("header is not a JSON object")?;
		if obj.get("format").and_then(Value::as_str) != Some("FITQ")
			|| obj.get("version").and_then(Value::as_u64) != Some(1)
		{
			return Err("unexpected FITQ format/version in header".to_string());
		}
		let meta = obj.get("meta").cloned().ok_or("missing meta")?;
		let raw_tensors =
			obj.get("tensors").and_then(Value::as_object).ok_or("missing tensors object")?;

		let payload_len = file_len - payload_offset;
		let mut tensors = BTreeMap::new();
		for (name, v) in raw_tensors {
			let rec = parse_record(name, v, payload_len)?;
			tensors.insert(name.clone(), rec);
		}

		Ok(Self {
			path: file_path,
			folder,
			version: 1,
			files: vec![file],
			data_offsets: vec![payload_offset],
			file_len,
			payload_offset,
			meta,
			tensors,
		})
	}

	pub fn get(&self, name: &str) -> Result<&TensorRec, String> {
		self.tensors.get(name).ok_or_else(|| format!("missing FITQ tensor {name:?}"))
	}

	pub fn read_span(&self, span: Span) -> io::Result<Vec<u8>> {
		let mut buf = vec![0u8; span.len];
		self.read_span_into(span, &mut buf)?;
		Ok(buf)
	}

	pub fn read_span_into(&self, span: Span, dst: &mut [u8]) -> io::Result<()> {
		assert_eq!(dst.len(), span.len);
		let file =
			self.files.get(span.shard).ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
		file.read_exact_at(dst, self.data_offsets[span.shard] + span.offset)
	}

	pub fn decode_signs(&self, name: &str) -> Result<Vec<u8>, String> {
		let rec = self.get(name)?;
		match &rec.kind {
			RecordKind::Signs { n, bits, .. } => {
				let raw = self.read_span(*bits).map_err(|e| e.to_string())?;
				Ok(codec::unpack_signs(&raw, *n))
			}
			_ => Err(format!("{name:?} is not a signs record")),
		}
	}

	pub fn decode_i64(&self, name: &str) -> Result<Vec<i64>, String> {
		let rec = self.get(name)?;
		let RecordKind::Exact { dtype, data } = &rec.kind else {
			return Err(format!("{name}: expected exact"));
		};
		if dtype != "I64" {
			return Err(format!("{name}: expected I64, got {dtype}"));
		}
		let elems = checked_shape_elems(name, &rec.shape)?;
		let expected_bytes =
			elems.checked_mul(8).ok_or_else(|| format!("{name}: byte length overflows"))?;
		if data.len != expected_bytes {
			return Err(format!(
				"{name}: expected {expected_bytes} bytes for shape {:?}, got {}",
				rec.shape, data.len
			));
		}
		let raw = self.read_span(*data).map_err(|e| format!("{name}: {e}"))?;
		Ok(raw.as_chunks::<8>().0.iter().map(|&b| i64::from_le_bytes(b)).collect())
	}

	/// Verifies `meta.tensor_sha256[name]` over the record's part bytes in sorted
	/// part-name order. v2 only; callers verify on demand, not on open.
	pub fn verify_tensor_sha256(&self, name: &str) -> Result<(), String> {
		if self.version != 2 {
			return Err(format!("{name}: tensor_sha256 is a container v2 check"));
		}
		let rec = self.get(name)?;
		let expected = self
			.meta
			.get("tensor_sha256")
			.and_then(|m| m.get(name))
			.and_then(Value::as_str)
			.ok_or_else(|| format!("{name}: no meta.tensor_sha256 entry"))?;
		let mut parts = rec.part_spans();
		parts.sort_by_key(|(part, _)| *part);
		let mut hasher = codec::Sha256::new();
		for (_, span) in parts {
			let mut buf = vec![0u8; span.len];
			self.read_span_into(span, &mut buf).map_err(|e| format!("{name}: {e}"))?;
			hasher.update(&buf);
		}
		let got = hasher.finish();
		if got != expected {
			return Err(format!("{name}: tensor_sha256 {expected} != computed {got}"));
		}
		Ok(())
	}

	/// `s_row` is FP16 in v1 and FP32 in v2 (`FORMAT.md` §1.2 rule 9).
	fn read_s_row(&self, name: &str, span: Span, rows: usize) -> Result<Vec<f32>, String> {
		if self.version == 2 {
			check_part_rows(name, "s_row", span, rows, 4)?;
			let raw = self.read_span(span).map_err(|e| format!("{name}: {e}"))?;
			Ok(raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
		} else {
			check_part_rows(name, "s_row", span, rows, 2)?;
			let raw = self.read_span(span).map_err(|e| format!("{name}: {e}"))?;
			Ok(codec::f16_slice_to_f32(&raw))
		}
	}

	fn decode_packed_q(&self, raw: &[u8], rows: usize, cols: usize, code: codec::CodeType) -> Vec<u8> {
		if self.version == 2 {
			codec::decode_packed_matrix_q_input_major(raw, rows, cols, code)
		} else {
			codec::decode_packed_matrix_q(raw, rows, cols, code)
		}
	}

	pub fn decode_table_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<f32>, String> {
		let rec = self.get(name)?;
		let &[n_rows, d] = rec.shape.as_slice() else {
			return Err(format!("{name}: table shape {:?} is not 2-D", rec.shape));
		};
		if let Some(&bad) = rows.iter().find(|&&r| r >= n_rows) {
			return Err(format!("{name}: row {bad} out of range [0, {n_rows})"));
		}
		let out_len =
			rows.len().checked_mul(d).ok_or_else(|| format!("{name}: output length overflows"))?;
		let row_span = |part: Span, r: usize, len: usize| -> Result<Span, String> {
			let start = r.checked_mul(len).ok_or_else(|| format!("{name}: row {r} offset overflows"))?;
			let end = start.checked_add(len).ok_or_else(|| format!("{name}: row {r} end overflows"))?;
			if end > part.len {
				return Err(format!("{name}: row {r} runs past its {}-byte part", part.len));
			}
			let offset = part
				.offset
				.checked_add(start as u64)
				.ok_or_else(|| format!("{name}: row {r} file offset overflows"))?;
			Ok(Span { shard: part.shard, offset, len })
		};
		let mut out = Vec::with_capacity(out_len);
		match &rec.kind {
			RecordKind::Int8Row { scale, u8_part } => {
				check_part_rows(name, "scale", *scale, n_rows, 2)?;
				check_part_rows(name, "u8", *u8_part, n_rows, d)?;
				let scale_raw = self.read_span(*scale).map_err(|e| format!("{name}: {e}"))?;
				let mut row_buf = vec![0u8; d];
				for &r in rows {
					let s = codec::f16_bits_to_f32(u16::from_le_bytes([scale_raw[2 * r], scale_raw[2 * r + 1]]));
					self
						.read_span_into(row_span(*u8_part, r, d)?, &mut row_buf)
						.map_err(|e| format!("{name}: {e}"))?;
					out.extend(row_buf.iter().map(|&v| s * (f32::from(v) - 128.0)));
				}
			}
			RecordKind::PackedRow { code, unit, scale, streams } => {
				let row_bytes = code
					.row_words(d)
					.checked_mul(4)
					.ok_or_else(|| format!("{name}: packed row byte size overflows"))?;
				check_part_rows(name, "scale", *scale, n_rows, 2)?;
				check_part_rows(name, "streams", *streams, n_rows, row_bytes)?;
				let scale_raw = self.read_span(*scale).map_err(|e| format!("{name}: {e}"))?;
				let centre = code.centre();
				let mut row_buf = vec![0u8; row_bytes];
				for &r in rows {
					let s = codec::f16_bits_to_f32(u16::from_le_bytes([scale_raw[2 * r], scale_raw[2 * r + 1]]));
					self
						.read_span_into(row_span(*streams, r, row_bytes)?, &mut row_buf)
						.map_err(|e| format!("{name}: {e}"))?;
					let q = codec::decode_packed_rows_q(&row_buf, 1, d, *code);
					out.extend(q.iter().map(|&v| ((f32::from(v) - centre) * *unit) * s));
				}
			}
			_ => return Err(format!("{name:?} is not an int8row / packedrow table")),
		}
		Ok(out)
	}

	pub fn decode_unrotated_f32(&self, name: &str) -> Result<Vec<f32>, String> {
		let rec = self.get(name)?;
		match &rec.kind {
			RecordKind::Exact { dtype, data } => {
				let elems = checked_shape_elems(name, &rec.shape)?;
				let raw = self.read_span(*data).map_err(|e| format!("{name}: {e}"))?;
				let vals = codec::exact_to_f32(dtype, &raw)?;
				if vals.len() != elems {
					return Err(format!(
						"{name}: decoded {} elements, shape {:?} expects {elems}",
						vals.len(),
						rec.shape
					));
				}
				Ok(vals)
			}
			RecordKind::Signs { n, bits, .. } => {
				let raw = self.read_span(*bits).map_err(|e| format!("{name}: {e}"))?;
				Ok(codec::unpack_signs(&raw, *n).into_iter().map(|s| if s != 0 { -1.0 } else { 1.0 }).collect())
			}
			RecordKind::Int8Row { scale, u8_part } => {
				let (rows, cols, total) = checked_2d_shape(name, &rec.shape)?;
				check_part_rows(name, "scale", *scale, rows, 2)?;
				check_part_rows(name, "u8", *u8_part, rows, cols)?;
				let sc = codec::f16_slice_to_f32(&self.read_span(*scale).map_err(|e| format!("{name}: {e}"))?);
				let q = self.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
				let mut out = vec![0.0f32; total];
				for r in 0..rows {
					let s = sc[r];
					for c in 0..cols {
						out[r * cols + c] = s * (f32::from(q[r * cols + c]) - 128.0);
					}
				}
				Ok(out)
			}
			RecordKind::PackedRow { code, unit, scale, streams } => {
				let (rows, cols, total) = checked_2d_shape(name, &rec.shape)?;
				let row_bytes = code
					.row_words(cols)
					.checked_mul(4)
					.ok_or_else(|| format!("{name}: packed row byte size overflows"))?;
				check_part_rows(name, "scale", *scale, rows, 2)?;
				check_part_rows(name, "streams", *streams, rows, row_bytes)?;
				let sc = codec::f16_slice_to_f32(&self.read_span(*scale).map_err(|e| format!("{name}: {e}"))?);
				let raw = self.read_span(*streams).map_err(|e| format!("{name}: {e}"))?;
				let q = codec::decode_packed_rows_q(&raw, rows, cols, *code);
				drop(raw);
				let centre = code.centre();
				let mut out = vec![0.0f32; total];
				for r in 0..rows {
					let s = sc[r];
					for c in 0..cols {
						out[r * cols + c] = ((f32::from(q[r * cols + c]) - centre) * *unit) * s;
					}
				}
				Ok(out)
			}
			RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } => {
				let (rows, cols, total) = checked_2d_shape(name, &rec.shape)?;
				check_part_rows(name, "u8", *u8_part, rows, cols)?;
				let sr = self.read_s_row(name, *s_row, rows)?;
				let q = self.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
				let mut data = vec![0.0f32; total];
				for r in 0..rows {
					let s = sr[r];
					for c in 0..cols {
						data[r * cols + c] = s * (f32::from(q[r * cols + c]) - 128.0);
					}
				}
				drop(q);
				drop(sr);
				self.finish_unrotate(name, &mut data, rows, cols, sign_in, *rot_in, *out_signs, *rot_out)?;
				Ok(data)
			}
			RecordKind::Packed { code, unit, rot_in, rot_out, sign_in, s_row, streams, out_signs } => {
				let (rows, cols, total) = checked_2d_shape(name, &rec.shape)?;
				let sr = self.read_s_row(name, *s_row, rows)?;
				let raw = self.read_span(*streams).map_err(|e| format!("{name}: {e}"))?;
				let q = self.decode_packed_q(&raw, rows, cols, *code);
				drop(raw);
				let centre = code.centre();
				let mut data = vec![0.0f32; total];
				for r in 0..rows {
					let s = sr[r];
					for c in 0..cols {
						data[r * cols + c] = ((f32::from(q[r * cols + c]) - centre) * *unit) * s;
					}
				}
				drop(q);
				drop(sr);
				self.finish_unrotate(name, &mut data, rows, cols, sign_in, *rot_in, *out_signs, *rot_out)?;
				Ok(data)
			}
		}
	}

	#[allow(clippy::too_many_arguments)]
	fn finish_unrotate(
		&self, name: &str, data: &mut [f32], rows: usize, cols: usize, sign_in: &Option<String>,
		rot_in: usize, out_signs: Option<Span>, rot_out: usize,
	) -> Result<(), String> {
		if rot_in > 1 && (cols == 0 || !cols.is_multiple_of(rot_in) || !rot_in.is_power_of_two()) {
			return Err(format!("{name}: invalid rot_in {rot_in} for cols {cols}"));
		}
		if rot_out > 1 && (rows == 0 || !rows.is_multiple_of(rot_out) || !rot_out.is_power_of_two()) {
			return Err(format!("{name}: invalid rot_out {rot_out} for rows {rows}"));
		}
		let si = match sign_in {
			Some(sn) => {
				let s = self.decode_signs(sn)?;
				if rot_in > 1 && s.len() != cols {
					return Err(format!("{name}: sign_in {sn:?} has len {}, expected {cols}", s.len()));
				}
				Some(s)
			}
			None if rot_in > 1 => {
				return Err(format!("{name}: missing sign_in for rot_in {rot_in}"));
			}
			None => None,
		};
		let so = match out_signs {
			Some(sp) => {
				let raw = self.read_span(sp).map_err(|e| format!("{name}: {e}"))?;
				if raw.len() * 8 < rows {
					return Err(format!("{name}: out_signs has {} bytes for {rows} rows", raw.len()));
				}
				Some(codec::unpack_signs(&raw, rows))
			}
			None if rot_out > 1 => {
				return Err(format!("{name}: missing out_signs for rot_out {rot_out}"));
			}
			None => None,
		};
		codec::unrotate_in_place(data, rows, cols, si.as_deref(), rot_in, so.as_deref(), rot_out);
		Ok(())
	}

	/// Reference CPU decode: returns `(rotated_or_table_f32, unrotated_f32)`.
	pub fn decode_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<f32>), String> {
		let rec = self.get(name)?;
		match &rec.kind {
			RecordKind::Exact { dtype, data } => {
				let raw = self.read_span(*data).map_err(|e| e.to_string())?;
				let v = codec::exact_to_f32(dtype, &raw)?;
				Ok((v.clone(), v))
			}
			RecordKind::Signs { n, bits, .. } => {
				let raw = self.read_span(*bits).map_err(|e| e.to_string())?;
				let v: Vec<f32> =
					codec::unpack_signs(&raw, *n).into_iter().map(|s| if s != 0 { -1.0 } else { 1.0 }).collect();
				Ok((v.clone(), v))
			}
			RecordKind::Int8Row { scale, u8_part } => {
				let (rows, cols) = (rec.shape[0], rec.shape[1]);
				let sc = codec::f16_slice_to_f32(&self.read_span(*scale).map_err(|e| e.to_string())?);
				let q = self.read_span(*u8_part).map_err(|e| e.to_string())?;
				let mut v = vec![0.0f32; rows * cols];
				for r in 0..rows {
					let s = sc[r];
					for c in 0..cols {
						v[r * cols + c] = s * (q[r * cols + c] as f32 - 128.0);
					}
				}
				Ok((v.clone(), v))
			}
			RecordKind::PackedRow { code, unit, scale, streams } => {
				let (rows, cols) = (rec.shape[0], rec.shape[1]);
				let sc = codec::f16_slice_to_f32(&self.read_span(*scale).map_err(|e| e.to_string())?);
				let raw = self.read_span(*streams).map_err(|e| e.to_string())?;
				let q = codec::decode_packed_rows_q(&raw, rows, cols, *code);
				let centre = code.centre();
				let mut v = vec![0.0f32; rows * cols];
				for r in 0..rows {
					let s = sc[r];
					for c in 0..cols {
						v[r * cols + c] = ((q[r * cols + c] as f32 - centre) * *unit) * s;
					}
				}
				Ok((v.clone(), v))
			}
			RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } => {
				let (rows, cols) = (rec.shape[0], rec.shape[1]);
				let sr = self.read_s_row(name, *s_row, rows)?;
				let q = self.read_span(*u8_part).map_err(|e| e.to_string())?;
				let mut rot = vec![0.0f32; rows * cols];
				for r in 0..rows {
					let s = sr[r];
					for c in 0..cols {
						rot[r * cols + c] = s * (q[r * cols + c] as f32 - 128.0);
					}
				}
				let si = match sign_in {
					Some(sn) => Some(self.decode_signs(sn)?),
					None => None,
				};
				let so = match out_signs {
					Some(sp) => Some(codec::unpack_signs(&self.read_span(*sp).map_err(|e| e.to_string())?, rows)),
					None => None,
				};
				let orig =
					codec::unrotate_matrix(&rot, rows, cols, si.as_deref(), *rot_in, so.as_deref(), *rot_out);
				Ok((rot, orig))
			}
			RecordKind::Packed { code, unit, rot_in, rot_out, sign_in, s_row, streams, out_signs } => {
				let (rows, cols) = (rec.shape[0], rec.shape[1]);
				let sr = self.read_s_row(name, *s_row, rows)?;
				let raw = self.read_span(*streams).map_err(|e| e.to_string())?;
				let q = self.decode_packed_q(&raw, rows, cols, *code);
				let centre = code.centre();
				let mut rot = vec![0.0f32; rows * cols];
				for r in 0..rows {
					let s = sr[r];
					for c in 0..cols {
						rot[r * cols + c] = ((q[r * cols + c] as f32 - centre) * *unit) * s;
					}
				}
				let si = match sign_in {
					Some(sn) => Some(self.decode_signs(sn)?),
					None => None,
				};
				let so = match out_signs {
					Some(sp) => Some(codec::unpack_signs(&self.read_span(*sp).map_err(|e| e.to_string())?, rows)),
					None => None,
				};
				let orig =
					codec::unrotate_matrix(&rot, rows, cols, si.as_deref(), *rot_in, so.as_deref(), *rot_out);
				Ok((rot, orig))
			}
		}
	}
}

fn checked_shape_elems(name: &str, shape: &[usize]) -> Result<usize, String> {
	shape
		.iter()
		.copied()
		.try_fold(1usize, usize::checked_mul)
		.ok_or_else(|| format!("{name}: shape {shape:?} overflows"))
}

fn checked_2d_shape(name: &str, shape: &[usize]) -> Result<(usize, usize, usize), String> {
	let &[rows, cols] = shape else {
		return Err(format!("{name}: shape {shape:?} is not 2-D"));
	};
	let total = rows.checked_mul(cols).ok_or_else(|| format!("{name}: shape {shape:?} overflows"))?;
	Ok((rows, cols, total))
}

fn check_part_rows(
	name: &str, part_name: &str, part: Span, rows: usize, row_bytes: usize,
) -> Result<(), String> {
	let expected =
		rows.checked_mul(row_bytes).ok_or_else(|| format!("{name}: {part_name} byte size overflows"))?;
	if part.len != expected {
		return Err(format!(
			"{name}: {part_name} expected {expected} bytes for {rows} rows, got {}",
			part.len
		));
	}
	Ok(())
}

fn parse_span(
	parts: &serde_json::Map<String, Value>, key: &str, payload_len: u64,
) -> Result<Span, String> {
	let arr =
		parts.get(key).and_then(Value::as_array).ok_or_else(|| format!("missing part {key:?}"))?;
	if arr.len() != 2 {
		return Err(format!("part {key:?} must be [offset, nbytes]"));
	}
	let offset = arr[0].as_u64().ok_or_else(|| format!("bad offset in {key:?}"))?;
	let len_u64 = arr[1].as_u64().ok_or_else(|| format!("bad len in {key:?}"))?;
	if offset % 64 != 0 || offset.checked_add(len_u64).is_none_or(|e| e > payload_len) {
		return Err(format!("part {key:?} span [{offset}, {len_u64}] out of bounds"));
	}
	Ok(Span { shard: 0, offset, len: len_u64 as usize })
}

pub(super) struct RecordMeta<'a> {
	pub obj: &'a serde_json::Map<String, Value>,
	pub kind: &'a str,
	pub layer: i64,
	pub role: String,
	pub shape: Vec<usize>,
	pub parts: &'a serde_json::Map<String, Value>,
}

pub(super) fn req_str<'a>(
	name: &str, obj: &'a serde_json::Map<String, Value>, field: &str,
) -> Result<&'a str, String> {
	obj.get(field).and_then(Value::as_str).ok_or_else(|| format!("tensor {name:?}: missing {field}"))
}

pub(super) fn parse_record_meta<'a>(name: &str, v: &'a Value) -> Result<RecordMeta<'a>, String> {
	let obj = v.as_object().ok_or_else(|| format!("tensor {name:?}: not an object"))?;
	let kind = req_str(name, obj, "kind")?;
	let layer = obj
		.get("layer")
		.and_then(Value::as_i64)
		.ok_or_else(|| format!("tensor {name:?}: missing layer"))?;
	let role = req_str(name, obj, "role")?.to_string();
	let shape: Vec<usize> = obj
		.get("shape")
		.and_then(Value::as_array)
		.ok_or_else(|| format!("tensor {name:?}: missing shape"))?
		.iter()
		.map(|x| x.as_u64().map(|n| n as usize))
		.collect::<Option<_>>()
		.ok_or_else(|| format!("tensor {name:?}: bad shape"))?;
	let parts = obj
		.get("parts")
		.and_then(Value::as_object)
		.ok_or_else(|| format!("tensor {name:?}: missing parts"))?;
	Ok(RecordMeta { obj, kind, layer, role, shape, parts })
}

fn parse_record(name: &str, v: &Value, payload_len: u64) -> Result<TensorRec, String> {
	let RecordMeta { obj: o, kind: kind_str, layer, role, shape, parts } = parse_record_meta(name, v)?;

	let kind = match kind_str {
		"packed" => {
			let code_s = req_str(name, o, "code")?;
			let code = CodeType::from_str(code_s)
				.ok_or_else(|| format!("tensor {name:?}: unknown code {code_s:?}"))?;
			let unit =
				o.get("unit").and_then(Value::as_f64).ok_or_else(|| format!("tensor {name:?}: missing unit"))?
					as f32;
			let rot_in = o.get("rot_in").and_then(Value::as_u64).unwrap_or(1) as usize;
			let rot_out = o.get("rot_out").and_then(Value::as_u64).unwrap_or(1) as usize;
			let sign_in = o.get("sign_in").and_then(Value::as_str).map(String::from);
			let out_signs =
				if rot_out > 1 { Some(parse_span(parts, "out_signs", payload_len)?) } else { None };
			RecordKind::Packed {
				code,
				unit,
				rot_in,
				rot_out,
				sign_in,
				s_row: parse_span(parts, "s_row", payload_len)?,
				streams: parse_span(parts, "streams", payload_len)?,
				out_signs,
			}
		}
		"plain8" => {
			let rot_in = o.get("rot_in").and_then(Value::as_u64).unwrap_or(1) as usize;
			let rot_out = o.get("rot_out").and_then(Value::as_u64).unwrap_or(1) as usize;
			let sign_in = o.get("sign_in").and_then(Value::as_str).map(String::from);
			let out_signs =
				if rot_out > 1 { Some(parse_span(parts, "out_signs", payload_len)?) } else { None };
			RecordKind::Plain8 {
				rot_in,
				rot_out,
				sign_in,
				s_row: parse_span(parts, "s_row", payload_len)?,
				u8_part: parse_span(parts, "u8", payload_len)?,
				out_signs,
			}
		}
		"int8row" => RecordKind::Int8Row {
			scale: parse_span(parts, "scale", payload_len)?,
			u8_part: parse_span(parts, "u8", payload_len)?,
		},
		"packedrow" => {
			let code_s = req_str(name, o, "code")?;
			let code = CodeType::from_str(code_s)
				.ok_or_else(|| format!("tensor {name:?}: unknown code {code_s:?}"))?;
			let unit =
				o.get("unit").and_then(Value::as_f64).ok_or_else(|| format!("tensor {name:?}: missing unit"))?
					as f32;
			RecordKind::PackedRow {
				code,
				unit,
				scale: parse_span(parts, "scale", payload_len)?,
				streams: parse_span(parts, "streams", payload_len)?,
			}
		}
		"exact" => RecordKind::Exact {
			dtype: req_str(name, o, "dtype")?.to_string(),
			data: parse_span(parts, "data", payload_len)?,
		},
		"signs" => RecordKind::Signs {
			n: o.get("n").and_then(Value::as_u64).unwrap_or(0) as usize,
			block: o.get("block").and_then(Value::as_u64).unwrap_or(1) as usize,
			bits: parse_span(parts, "bits", payload_len)?,
		},
		other => return Err(format!("tensor {name:?}: unsupported kind {other:?}")),
	};

	Ok(TensorRec { name: name.to_string(), layer, role, shape, kind })
}

#[cfg(test)]
mod tests {
	use super::*;
	use codec::sha256_hex;

	fn f32_bytes(v: &[f32]) -> Vec<u8> {
		let mut out = Vec::with_capacity(v.len() * 4);
		for &x in v {
			out.extend_from_slice(&x.to_le_bytes());
		}
		out
	}

	fn b64_decode(s: &str) -> Vec<u8> {
		let mut out = Vec::with_capacity(s.len() * 3 / 4);
		let mut buf = 0u32;
		let mut bits = 0u32;
		for b in s.bytes() {
			let v = match b {
				b'A'..=b'Z' => b - b'A',
				b'a'..=b'z' => b - b'a' + 26,
				b'0'..=b'9' => b - b'0' + 52,
				b'+' => 62,
				b'/' => 63,
				b'=' | b'\n' | b'\r' | b' ' => continue,
				_ => panic!("bad base64 byte {b}"),
			};
			buf = (buf << 6) | v as u32;
			bits += 6;
			if bits >= 8 {
				bits -= 8;
				out.push(((buf >> bits) & 0xff) as u8);
			}
		}
		out
	}

	/// FORMAT.md §7.4 original-basis rule: per row max|a - ref| <= 2^-22 * max|ref|.
	fn assert_rowwise_ok(got: &[f32], exp_bytes: &[u8], cols: usize, ctx: &str) {
		assert_eq!(got.len() * 4, exp_bytes.len(), "{ctx} byte len");
		let scale = 2.0f64.powi(-22);
		for (r, (gr, er)) in got.chunks_exact(cols).zip(exp_bytes.chunks_exact(cols * 4)).enumerate() {
			let mut max_d = 0.0f64;
			let mut max_m = 0.0f64;
			for (&g, &eb) in gr.iter().zip(er.as_chunks::<4>().0) {
				let e = f32::from_le_bytes(eb) as f64;
				let g = g as f64;
				assert!(g.is_finite() && e.is_finite(), "{ctx} row {r} non-finite");
				max_d = max_d.max((g - e).abs());
				max_m = max_m.max(e.abs());
			}
			if max_m == 0.0 {
				assert_eq!(max_d, 0.0, "{ctx} zero row {r} mismatch");
			} else {
				let margin = max_d / (scale * max_m);
				assert!(margin <= 1.0, "{ctx} row {r} margin {margin} > 1.0");
			}
		}
	}

	#[test]
	fn conformance_vectors_match_bit_exact() {
		let Some(vec_dir) = crate::testsupport::fixture_dir("FITQ_VECTORS_DIR") else {
			eprintln!("skipping: set $FITQ_VECTORS_DIR to the FITQ conformance vectors directory");
			return;
		};
		let exp_path = vec_dir.join("EXPECTED.json");
		if !exp_path.exists() {
			return;
		}
		let exp: Value =
			serde_json::from_slice(&fs::read(&exp_path).unwrap()).expect("parse EXPECTED.json");
		let files = exp["files"].as_object().unwrap();
		let mut checked = 0usize;
		for (fname, fval) in files {
			let fq = Fitq::open(vec_dir.join(fname)).unwrap_or_else(|e| panic!("open {fname}: {e}"));
			assert_eq!(fq.file_len, fval["bytes"].as_u64().unwrap());
			for (tname, texp) in fval["tensors"].as_object().unwrap() {
				let rec = fq.get(tname).unwrap();
				match &rec.kind {
					RecordKind::Packed { .. } | RecordKind::Plain8 { .. } => {
						let (rot, orig) = fq.decode_f32(tname).unwrap();
						let unrot = fq.decode_unrotated_f32(tname).unwrap();
						assert_eq!(unrot.len(), orig.len(), "{fname}:{tname} unrot len");
						for (a, b) in unrot.iter().zip(&orig) {
							assert_eq!(a.to_bits(), b.to_bits(), "{fname}:{tname} unrot bits");
						}
						assert_eq!(
							sha256_hex(&f32_bytes(&rot)),
							texp["rotated_f32_sha256"].as_str().unwrap(),
							"{fname}:{tname} rotated sha256"
						);
						if sha256_hex(&f32_bytes(&orig)) != texp["orig_f32_sha256"].as_str().unwrap() {
							let exp_b = b64_decode(texp["orig_f32_b64"].as_str().unwrap());
							let cols = *rec.shape.last().unwrap();
							assert_rowwise_ok(&orig, &exp_b, cols, &format!("{fname}:{tname}"));
						}
					}
					RecordKind::Int8Row { .. } | RecordKind::PackedRow { .. } => {
						let (vals, _) = fq.decode_f32(tname).unwrap();
						assert_eq!(fq.decode_unrotated_f32(tname).unwrap(), vals);
						let (n_rows, cols) = (rec.shape[0], rec.shape[1]);
						if n_rows > 0 {
							let sample_rows = [n_rows - 1, 0, n_rows / 2, 0];
							let sub = fq.decode_table_rows(tname, &sample_rows).unwrap();
							for (i, &r) in sample_rows.iter().enumerate() {
								assert_eq!(
									&sub[i * cols..(i + 1) * cols],
									&vals[r * cols..(r + 1) * cols],
									"{fname}:{tname} row {r}"
								);
							}
						}
						assert_eq!(
							sha256_hex(&f32_bytes(&vals)),
							texp["values_f32_sha256"].as_str().unwrap(),
							"{fname}:{tname} table sha256"
						);
					}
					RecordKind::Exact { data, .. } => {
						let raw = fq.read_span(*data).unwrap();
						assert_eq!(
							sha256_hex(&raw),
							texp["raw_sha256"].as_str().unwrap(),
							"{fname}:{tname} exact sha256"
						);
						let _ = fq.decode_f32(tname).unwrap();
					}
					RecordKind::Signs { .. } => {
						let s = fq.decode_signs(tname).unwrap();
						assert_eq!(
							sha256_hex(&s),
							texp["neg_sha256"].as_str().unwrap(),
							"{fname}:{tname} signs sha256"
						);
					}
				}
				checked += 1;
			}
		}
		assert_eq!(checked, 30);
	}

	#[test]
	fn opens_qwen4_fitq_checkpoints() {
		if let Some(trunk) = crate::testsupport::fixture_dir("QWEN4_MODEL_DIR") {
			let fq = Fitq::open(&trunk).expect("open trunk folder");
			assert_eq!(fq.tensors.len(), 32357);
		}
		if let Some(draft) = crate::testsupport::fixture_dir("DFLASH_DIR") {
			let fq = Fitq::open(&draft).expect("open drafter folder");
			assert_eq!(fq.tensors.len(), 117);
		}
	}

	#[test]
	#[ignore = "requires a ROCm GPU and the Qwen4-35B-A3B-FITQ checkpoint ($QWEN4_MODEL_DIR)"]
	fn gpu_fitq_kernels_match_cpu_reference_and_bench() {
		use crate::hip::{self, DevBuf};
		use std::time::Instant;

		let trunk =
			crate::testsupport::require_fixture("QWEN4_MODEL_DIR", "the Qwen4-35B-A3B-FITQ directory");
		let n_dev = hip::init();
		if n_dev == 0 {
			return;
		}
		let dev = if n_dev > 1 { 1 } else { 0 };
		hip::set_device(dev);
		let stream = hip::stream_create();
		let fq = Fitq::open(trunk).expect("open trunk");

		let check_case = |tname: &str| {
			let rec = fq.get(tname).unwrap().clone();
			let (rows, cols) = (rec.shape[0], rec.shape[1]);
			let (_, w_orig) = fq.decode_f32(tname).unwrap();
			let b = 8usize;
			let mut x_host = vec![0.0f32; b * cols];
			for (i, v) in x_host.iter_mut().enumerate() {
				*v = ((i as f32 * 0.137).sin()) * 0.8 + ((i as f32 * 0.031).cos()) * 0.2;
			}
			let mut y_ref = vec![0.0f32; b * rows];
			for bi in 0..b {
				let xr = &x_host[bi * cols..(bi + 1) * cols];
				for r in 0..rows {
					let wr = &w_orig[r * cols..(r + 1) * cols];
					let mut acc = 0.0f64;
					for c in 0..cols {
						acc += (wr[c] as f64) * (xr[c] as f64);
					}
					y_ref[bi * rows + r] = acc as f32;
				}
			}

			let d_x = DevBuf::<f32>::new(b * cols);
			let d_xq = DevBuf::<i8>::new(16 * cols);
			let d_xd = DevBuf::<f32>::new(16 * (cols / 32));
			let d_xtot = DevBuf::<f32>::new(16);
			let d_y = DevBuf::<f32>::new(b * rows);
			unsafe {
				hip::upload_raw(d_x.ptr() as *mut u8, x_host.as_ptr() as *const u8, x_host.len() * 4, stream);
			}

			match &rec.kind {
				RecordKind::Plain8 { rot_in, rot_out, sign_in, s_row, u8_part, out_signs } => {
					let sb = fq.get(sign_in.as_deref().unwrap()).unwrap();
					let sbytes = match &sb.kind {
						RecordKind::Signs { bits, .. } => fq.read_span(*bits).unwrap(),
						_ => unreachable!(),
					};
					let d_sin = DevBuf::<u32>::new(sbytes.len() / 4);
					let sr_b = fq.read_span(*s_row).unwrap();
					let d_sr = DevBuf::<u16>::new(sr_b.len() / 2);
					let w_b = fq.read_span(*u8_part).unwrap();
					let d_w = DevBuf::<u8>::new(w_b.len());
					let os_b = fq.read_span(out_signs.unwrap()).unwrap();
					let d_os = DevBuf::<u32>::new(os_b.len() / 4);
					unsafe {
						hip::upload_raw(d_sin.ptr() as *mut u8, sbytes.as_ptr(), sbytes.len(), stream);
						hip::upload_raw(d_sr.ptr() as *mut u8, sr_b.as_ptr(), sr_b.len(), stream);
						hip::upload_raw(d_w.ptr(), w_b.as_ptr(), w_b.len(), stream);
						hip::upload_raw(d_os.ptr() as *mut u8, os_b.as_ptr(), os_b.len(), stream);
						hip::fk_had_quant(
							stream,
							d_x.ptr(),
							d_sin.ptr(),
							cols as i32,
							*rot_in as i32,
							b as i32,
							d_xq.ptr(),
							d_xd.ptr(),
							d_xtot.ptr(),
							16,
						);
						hip::fk_plain8(
							stream,
							d_w.ptr(),
							d_sr.ptr(),
							d_xq.ptr(),
							d_xd.ptr(),
							16,
							0,
							d_y.ptr(),
							rows as i64,
							cols as i32,
							b as i32,
							rows as i32,
						);
						assert_eq!(*rot_out, 128);
						hip::fk_had_out128(stream, d_y.ptr(), d_os.ptr(), rows as i32, b as i32, rows as i32);
					}
					let mut y_gpu = vec![0.0f32; b * rows];
					unsafe {
						hip::download_raw(
							y_gpu.as_mut_ptr() as *mut u8,
							d_y.ptr() as *const u8,
							y_gpu.len() * 4,
							stream,
						);
					}
					hip::sync(stream);
					let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
					for (&a, &r) in y_gpu.iter().zip(&y_ref) {
						dot += (a as f64) * (r as f64);
						na += (a as f64) * (a as f64);
						nb += (r as f64) * (r as f64);
					}
					let cos = dot / (na.sqrt() * nb.sqrt());
					let iters = 200;
					let t0 = Instant::now();
					for _ in 0..iters {
						unsafe {
							hip::fk_plain8(
								stream,
								d_w.ptr(),
								d_sr.ptr(),
								d_xq.ptr(),
								d_xd.ptr(),
								16,
								0,
								d_y.ptr(),
								rows as i64,
								cols as i32,
								b as i32,
								rows as i32,
							);
						}
					}
					hip::sync(stream);
					let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
					let bytes = (w_b.len() + sr_b.len()) as f64;
					eprintln!(
						"[fitq-gpu] {tname} plain8 [{rows}x{cols}] B={b}: cos={cos:.7} | {us:.1} us ({:.0} GB/s)",
						bytes / (us * 1e3)
					);
					assert!(cos > 0.9999, "{tname} cosine {cos} < 0.9999");
					return;
				}
				RecordKind::Packed { code, unit, rot_in, rot_out, sign_in, s_row, streams, out_signs } => {
					let sb = fq.get(sign_in.as_deref().unwrap()).unwrap();
					let sbytes = match &sb.kind {
						RecordKind::Signs { bits, .. } => fq.read_span(*bits).unwrap(),
						_ => unreachable!(),
					};
					let d_sin = DevBuf::<u32>::new(sbytes.len() / 4);
					let sr_b = fq.read_span(*s_row).unwrap();
					let d_sr = DevBuf::<u16>::new(sr_b.len() / 2);
					let st_b = fq.read_span(*streams).unwrap();
					let d_st = DevBuf::<u32>::new(st_b.len() / 4);
					let os_b = fq.read_span(out_signs.unwrap()).unwrap();
					let d_os = DevBuf::<u32>::new(os_b.len() / 4);
					let is_t6 = i32::from(code.name == codec::CodeName::T6);
					unsafe {
						hip::upload_raw(d_sin.ptr() as *mut u8, sbytes.as_ptr(), sbytes.len(), stream);
						hip::upload_raw(d_sr.ptr() as *mut u8, sr_b.as_ptr(), sr_b.len(), stream);
						hip::upload_raw(d_st.ptr() as *mut u8, st_b.as_ptr(), st_b.len(), stream);
						hip::upload_raw(d_os.ptr() as *mut u8, os_b.as_ptr(), os_b.len(), stream);
						hip::fk_had_quant(
							stream,
							d_x.ptr(),
							d_sin.ptr(),
							cols as i32,
							*rot_in as i32,
							b as i32,
							d_xq.ptr(),
							d_xd.ptr(),
							d_xtot.ptr(),
							16,
						);
						hip::fk_packed(
							stream,
							is_t6,
							d_st.ptr(),
							d_sr.ptr(),
							*unit,
							d_xq.ptr(),
							d_xd.ptr(),
							d_xtot.ptr(),
							16,
							0,
							d_y.ptr(),
							rows as i64,
							cols as i32,
							b as i32,
							rows as i32,
						);
						assert_eq!(*rot_out, 128);
						hip::fk_had_out128(stream, d_y.ptr(), d_os.ptr(), rows as i32, b as i32, rows as i32);
					}
				}
				_ => unreachable!(),
			}

			let mut y_gpu = vec![0.0f32; b * rows];
			unsafe {
				hip::download_raw(
					y_gpu.as_mut_ptr() as *mut u8,
					d_y.ptr() as *const u8,
					y_gpu.len() * 4,
					stream,
				);
			}
			hip::sync(stream);
			let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
			for (&a, &r) in y_gpu.iter().zip(&y_ref) {
				dot += (a as f64) * (r as f64);
				na += (a as f64) * (a as f64);
				nb += (r as f64) * (r as f64);
			}
			let cos = dot / (na.sqrt() * nb.sqrt());
			eprintln!("[fitq-gpu] {tname}: cosine={cos:.7}");
			assert!(cos > 0.9999, "{tname} cosine {cos} < 0.9999");
		};

		check_case("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
		check_case("model.language_model.layers.1.mlp.experts.0.gate_up");
		check_case("model.language_model.layers.0.mlp.experts.0.down");

		// Grouped MoE top-8-of-256 benchmark on all 256 mixed t4/t6 experts of layer 1 gate_up ([1024, 2048]).
		let (rows, cols) = (1024usize, 2048usize);
		let mut all_st = Vec::<u8>::new();
		let mut word_offs = vec![0i64; 256];
		let mut is_t6_vec = vec![0u8; 256];
		let mut exp_bytes = vec![0usize; 256];
		let mut all_sr = vec![0u8; 256 * rows * 2];
		let mut units = vec![0.0f32; 256];
		for e in 0..256 {
			let nm = format!("model.language_model.layers.1.mlp.experts.{e}.gate_up");
			let rec = fq.get(&nm).unwrap();
			if let RecordKind::Packed { code, unit, s_row, streams, .. } = &rec.kind {
				word_offs[e] = (all_st.len() / 4) as i64;
				is_t6_vec[e] = u8::from(code.name == codec::CodeName::T6);
				exp_bytes[e] = streams.len + s_row.len;
				units[e] = *unit;
				let prev = all_st.len();
				all_st.resize(prev + streams.len, 0);
				fq.read_span_into(*streams, &mut all_st[prev..]).unwrap();
				fq.read_span_into(*s_row, &mut all_sr[e * rows * 2..(e + 1) * rows * 2]).unwrap();
			}
		}
		let d_st = DevBuf::<u32>::new(all_st.len() / 4);
		let d_wo = DevBuf::<i64>::new(256);
		let d_t6 = DevBuf::<u8>::new(256);
		let d_sr = DevBuf::<u16>::new(all_sr.len() / 2);
		let d_u = DevBuf::<f32>::new(256);
		let d_xq = DevBuf::<i8>::zeroed(16 * cols, stream);
		let d_xd = DevBuf::<f32>::zeroed(16 * (cols / 32), stream);
		let d_xtot = DevBuf::<f32>::zeroed(16, stream);
		let n_pairs = 64usize; // B=8 * top-8
		let tok_idx: Vec<i32> = (0..n_pairs).map(|p| (p / 8) as i32).collect();
		let exp_ids: Vec<i32> = (0..n_pairs).map(|p| ((p * 37) % 256) as i32).collect();
		let uniq_ids = {
			let mut s = exp_ids.clone();
			s.sort();
			s.dedup();
			s
		};
		let d_ti = DevBuf::<i32>::new(n_pairs);
		let d_ei = DevBuf::<i32>::new(n_pairs);
		let d_y = DevBuf::<f32>::new(n_pairs * rows);
		unsafe {
			hip::upload_raw(d_st.ptr() as *mut u8, all_st.as_ptr(), all_st.len(), stream);
			hip::upload_raw(d_wo.ptr() as *mut u8, word_offs.as_ptr() as *const u8, 256 * 8, stream);
			hip::upload_raw(d_t6.ptr(), is_t6_vec.as_ptr(), 256, stream);
			hip::upload_raw(d_sr.ptr() as *mut u8, all_sr.as_ptr(), all_sr.len(), stream);
			hip::upload_raw(d_u.ptr() as *mut u8, units.as_ptr() as *const u8, 256 * 4, stream);
			hip::upload_raw(d_ti.ptr() as *mut u8, tok_idx.as_ptr() as *const u8, n_pairs * 4, stream);
			hip::upload_raw(d_ei.ptr() as *mut u8, exp_ids.as_ptr() as *const u8, n_pairs * 4, stream);
			hip::fk_moe_pairs(
				stream,
				d_st.ptr(),
				d_wo.ptr(),
				d_t6.ptr(),
				d_sr.ptr(),
				d_u.ptr(),
				rows as i32,
				cols as i32,
				n_pairs as i32,
				d_ti.ptr(),
				d_ei.ptr(),
				d_xq.ptr(),
				d_xd.ptr(),
				d_xtot.ptr(),
				16,
				d_y.ptr(),
			);
		}
		hip::sync(stream);
		let iters = 200;
		let t0 = Instant::now();
		for _ in 0..iters {
			unsafe {
				hip::fk_moe_pairs(
					stream,
					d_st.ptr(),
					d_wo.ptr(),
					d_t6.ptr(),
					d_sr.ptr(),
					d_u.ptr(),
					rows as i32,
					cols as i32,
					n_pairs as i32,
					d_ti.ptr(),
					d_ei.ptr(),
					d_xq.ptr(),
					d_xd.ptr(),
					d_xtot.ptr(),
					16,
					d_y.ptr(),
				);
			}
		}
		hip::sync(stream);
		let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
		let uniq_bytes: usize = uniq_ids.iter().map(|&e| exp_bytes[e as usize]).sum();
		eprintln!(
			"[fitq-gpu] MoE mixed t4/t6 [1024x2048] B=8x8 ({} unique experts, {:.2} MB): {us:.1} us ({:.0} GB/s effective)",
			uniq_ids.len(),
			uniq_bytes as f64 / 1e6,
			uniq_bytes as f64 / (us * 1e3)
		);
	}

	#[test]
	#[ignore = "requires a ROCm GPU and the upstream vectors_v2 fixtures ($FITQ_VECTORS2_DIR)"]
	fn gpu_packed_code_matches_cpu_reference_for_all_fq_codes() {
		use crate::hip::{self, DevBuf};

		let vec_dir =
			crate::testsupport::require_fixture("FITQ_VECTORS2_DIR", "the upstream vectors_v2 directory");
		let n_dev = hip::init();
		if n_dev == 0 {
			return;
		}
		hip::set_device(if n_dev > 1 { 1 } else { 0 });
		let stream = hip::stream_create();
		let fq = Fitq::open(vec_dir.join("single")).expect("open vectors_v2/single");
		let b = 8usize;

		for (tname, rec) in &fq.tensors {
			let RecordKind::Packed { code, unit, rot_in, s_row, streams, sign_in, .. } = &rec.kind else {
				continue;
			};
			let (rows, cols) = (rec.shape[0], rec.shape[1]);
			if cols < 32 {
				continue; // WMMA kernel minimum width; host decode covers these.
			}
			let (w_rot, _) = fq.decode_f32(tname).unwrap();
			let mut x_host = vec![0.0f32; b * cols];
			for (i, v) in x_host.iter_mut().enumerate() {
				*v = ((i as f32 * 0.137).sin()) * 0.8 + ((i as f32 * 0.031).cos()) * 0.2;
			}
			let signs: Vec<u8> = match sign_in {
				Some(sn) => fq.decode_signs(sn).unwrap(),
				None => vec![0; cols],
			};
			let bsize = if *rot_in > 1 { *rot_in } else { cols };
			// x in the weight's rotated basis: sign, then FWHT, per segment.
			let mut x_rot = x_host.clone();
			if *rot_in > 1 {
				let scale = 1.0 / (*rot_in as f32).sqrt();
				for bi in 0..b {
					for seg in (0..cols).step_by(bsize) {
						for (i, v) in x_rot[bi * cols + seg..bi * cols + seg + bsize].iter_mut().enumerate() {
							*v *= scale;
							if signs[seg + i] != 0 {
								*v = -*v;
							}
						}
						let mut h = 1;
						while h < bsize {
							for pp in 0..bsize / 2 {
								let j = (pp / h) * (2 * h) + (pp % h);
								let (a, c) = (x_rot[bi * cols + seg + j], x_rot[bi * cols + seg + j + h]);
								x_rot[bi * cols + seg + j] = a + c;
								x_rot[bi * cols + seg + j + h] = a - c;
							}
							h <<= 1;
						}
					}
				}
			}
			let mut y_ref = vec![0.0f32; b * rows];
			for bi in 0..b {
				for r in 0..rows {
					let mut acc = 0.0f64;
					for c in 0..cols {
						acc += (w_rot[r * cols + c] as f64) * (x_rot[bi * cols + c] as f64);
					}
					y_ref[bi * rows + r] = acc as f32;
				}
			}

			// Per-32 A8 quant of the rotated input, mirroring k_fitq_had_quant.
			let mut xq_host = vec![0i8; 16 * cols];
			let mut xd_host = vec![0.0f32; 16 * (cols / 32)];
			let mut xtot_host = [0.0f32; 16];
			for bi in 0..b {
				for blk in (0..cols).step_by(32) {
					let amax =
						x_rot[bi * cols + blk..bi * cols + blk + 32].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
					let d = amax / 127.0;
					let cell = (blk / 32) * 16 + bi;
					xd_host[cell] = d;
					let mut qsum = 0.0f32;
					for (k, &v) in x_rot[bi * cols + blk..bi * cols + blk + 32].iter().enumerate() {
						let q = if d > 0.0 { (v / d).round_ties_even() } else { 0.0 };
						let qi = q.clamp(-127.0, 127.0) as i8;
						xq_host[cell * 32 + k] = qi;
						qsum += qi as f32;
					}
					xtot_host[bi] += d * qsum;
				}
			}
			let d_xq = DevBuf::<i8>::new(16 * cols);
			let d_xd = DevBuf::<f32>::new(16 * (cols / 32));
			let d_xtot = DevBuf::<f32>::new(16);
			let d_y = DevBuf::<f32>::new(b * rows);
			let st_b = fq.read_span(*streams).unwrap();
			let d_st = DevBuf::<u32>::new(st_b.len() / 4);
			let sr_b = fq.read_span(*s_row).unwrap();
			let d_sr = DevBuf::<f32>::new(sr_b.len() / 4);
			unsafe {
				hip::upload_raw(d_xq.ptr() as *mut u8, xq_host.as_ptr() as *const u8, xq_host.len(), stream);
				hip::upload_raw(
					d_xd.ptr() as *mut u8,
					xd_host.as_ptr() as *const u8,
					xd_host.len() * 4,
					stream,
				);
				hip::upload_raw(
					d_xtot.ptr() as *mut u8,
					xtot_host.as_ptr() as *const u8,
					xtot_host.len() * 4,
					stream,
				);
				hip::upload_raw(d_st.ptr() as *mut u8, st_b.as_ptr(), st_b.len(), stream);
				hip::upload_raw(d_sr.ptr() as *mut u8, sr_b.as_ptr(), sr_b.len(), stream);
				hip::fk_packed_code(
					stream,
					code.fq_id().expect("fq code id"),
					d_st.ptr(),
					d_sr.ptr(),
					*unit,
					d_xq.ptr(),
					d_xd.ptr(),
					d_xtot.ptr(),
					16,
					0,
					d_y.ptr(),
					rows as i64,
					cols as i32,
					b as i32,
					rows as i32,
				);
			}
			let mut y_gpu = vec![0.0f32; b * rows];
			unsafe {
				hip::download_raw(
					y_gpu.as_mut_ptr() as *mut u8,
					d_y.ptr() as *const u8,
					y_gpu.len() * 4,
					stream,
				);
			}
			hip::sync(stream);
			let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
			for (&a, &r) in y_gpu.iter().zip(&y_ref) {
				dot += (a as f64) * (r as f64);
				na += (a as f64) * (a as f64);
				nb += (r as f64) * (r as f64);
			}
			let cos = dot / (na.sqrt() * nb.sqrt());
			eprintln!("[fitq-gpu] {tname} {:?} [{rows}x{cols}]: cosine={cos:.7}", code.name);
			assert!(cos > 0.9999, "{tname} cosine {cos} < 0.9999");
		}
	}

	#[test]
	#[ignore = "requires a ROCm GPU and the upstream vectors_v2 fixtures ($FITQ_VECTORS2_DIR)"]
	fn gpu_moe_pairs_v2_matches_cpu_reference_for_mixed_codes() {
		use crate::hip::{self, DevBuf};

		let vec_dir =
			crate::testsupport::require_fixture("FITQ_VECTORS2_DIR", "the upstream vectors_v2 directory");
		let n_dev = hip::init();
		if n_dev == 0 {
			return;
		}
		hip::set_device(if n_dev > 1 { 1 } else { 0 });
		let stream = hip::stream_create();
		let fq = Fitq::open(vec_dir.join("e2e_256x512")).expect("open e2e_256x512");
		let names = [
			"model.language_model.layers.0.proj_fq0p5.weight",
			"model.language_model.layers.0.proj_fq6.weight",
		];
		let recs: Vec<_> = names.iter().map(|name| fq.get(name).unwrap().clone()).collect();
		let (rows, cols) = (256usize, 512usize);
		let (b, xs) = (2usize, 2usize);
		let signs = fq.decode_signs("L0.in.x").unwrap();
		let mut x_host = vec![0.0f32; b * cols];
		for (i, v) in x_host.iter_mut().enumerate() {
			*v = ((i as f32 * 0.137).sin()) * 0.8 + ((i as f32 * 0.031).cos()) * 0.2;
		}
		let mut x_rot = x_host.clone();
		for bi in 0..b {
			for seg in (0..cols).step_by(128) {
				for (i, v) in x_rot[bi * cols + seg..bi * cols + seg + 128].iter_mut().enumerate() {
					*v *= 1.0 / 128.0f32.sqrt();
					if signs[seg + i] != 0 {
						*v = -*v;
					}
				}
				for h in [1, 2, 4, 8, 16, 32, 64] {
					for pp in 0..64 {
						let j = (pp / h) * (2 * h) + (pp % h);
						let (a, c) = (x_rot[bi * cols + seg + j], x_rot[bi * cols + seg + j + h]);
						x_rot[bi * cols + seg + j] = a + c;
						x_rot[bi * cols + seg + j + h] = a - c;
					}
				}
			}
		}
		let mut xq_host = vec![0i8; (cols / 32) * xs * 32];
		let mut xd_host = vec![0.0f32; (cols / 32) * xs];
		let mut xtot_host = vec![0.0f32; b];
		for bi in 0..b {
			for blk in (0..cols).step_by(32) {
				let amax =
					x_rot[bi * cols + blk..bi * cols + blk + 32].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
				let d = amax / 127.0;
				let cell = (blk / 32) * xs + bi;
				xd_host[cell] = d;
				let mut qsum = 0.0f32;
				for (k, &v) in x_rot[bi * cols + blk..bi * cols + blk + 32].iter().enumerate() {
					let q = if d > 0.0 { (v / d).round_ties_even() } else { 0.0 };
					let qi = q.clamp(-127.0, 127.0) as i8;
					xq_host[cell * 32 + k] = qi;
					qsum += qi as f32;
				}
				xtot_host[bi] += d * qsum;
			}
		}

		let mut all_st = Vec::<u8>::new();
		let mut all_sr = Vec::<u8>::new();
		let mut word_offs = Vec::new();
		let mut fq_ids = Vec::new();
		let mut units = Vec::new();
		let mut weights = Vec::new();
		for (name, rec) in names.iter().zip(&recs) {
			let RecordKind::Packed { code, unit, rot_in, s_row, streams, .. } = &rec.kind else {
				panic!("{name}: expected packed");
			};
			assert_eq!(*rot_in, 128);
			word_offs.push((all_st.len() / 4) as i64);
			fq_ids.push(code.fq_id().expect("fq code id"));
			units.push(*unit);
			let prev = all_st.len();
			all_st.resize(prev + streams.len, 0);
			fq.read_span_into(*streams, &mut all_st[prev..]).unwrap();
			all_sr.extend_from_slice(&fq.read_span(*s_row).unwrap());
			weights.push(fq.decode_f32(name).unwrap().0);
		}
		let tok_idx = [0i32, 1, 0, 1];
		let exp_ids = [0i32, 1, 1, 0];
		let n_pairs = tok_idx.len();
		let d_st = DevBuf::<u32>::new(all_st.len() / 4);
		let d_sr = DevBuf::<f32>::new(all_sr.len() / 4);
		let d_wo = DevBuf::<i64>::new(word_offs.len());
		let d_fq = DevBuf::<i32>::new(fq_ids.len());
		let d_u = DevBuf::<f32>::new(units.len());
		let d_xq = DevBuf::<i8>::new(xq_host.len());
		let d_xd = DevBuf::<f32>::new(xd_host.len());
		let d_xtot = DevBuf::<f32>::new(xtot_host.len());
		let d_ti = DevBuf::<i32>::new(n_pairs);
		let d_ei = DevBuf::<i32>::new(n_pairs);
		let d_y = DevBuf::<f32>::new(n_pairs * rows);
		// SAFETY: source slices stay live until synchronization and every destination matches the launch shape.
		unsafe {
			hip::upload_raw(d_st.ptr() as *mut u8, all_st.as_ptr(), all_st.len(), stream);
			hip::upload_raw(d_sr.ptr() as *mut u8, all_sr.as_ptr(), all_sr.len(), stream);
			hip::upload_raw(
				d_wo.ptr() as *mut u8,
				word_offs.as_ptr() as *const u8,
				word_offs.len() * 8,
				stream,
			);
			hip::upload_raw(d_fq.ptr() as *mut u8, fq_ids.as_ptr() as *const u8, fq_ids.len() * 4, stream);
			hip::upload_raw(d_u.ptr() as *mut u8, units.as_ptr() as *const u8, units.len() * 4, stream);
			hip::upload_raw(d_xq.ptr() as *mut u8, xq_host.as_ptr() as *const u8, xq_host.len(), stream);
			hip::upload_raw(d_xd.ptr() as *mut u8, xd_host.as_ptr() as *const u8, xd_host.len() * 4, stream);
			hip::upload_raw(
				d_xtot.ptr() as *mut u8,
				xtot_host.as_ptr() as *const u8,
				xtot_host.len() * 4,
				stream,
			);
			hip::upload_raw(d_ti.ptr() as *mut u8, tok_idx.as_ptr() as *const u8, n_pairs * 4, stream);
			hip::upload_raw(d_ei.ptr() as *mut u8, exp_ids.as_ptr() as *const u8, n_pairs * 4, stream);
			hip::fk_moe_pairs_v2(
				stream,
				d_st.ptr(),
				d_wo.ptr(),
				d_fq.ptr(),
				d_sr.ptr(),
				d_u.ptr(),
				rows as i32,
				cols as i32,
				n_pairs as i32,
				d_ti.ptr(),
				d_ei.ptr(),
				d_xq.ptr(),
				d_xd.ptr(),
				d_xtot.ptr(),
				xs as i32,
				d_y.ptr(),
			);
		}
		let mut y_gpu = vec![0.0f32; n_pairs * rows];
		// SAFETY: `y_gpu` remains live and untouched until the stream is synchronized.
		unsafe {
			hip::download_raw(
				y_gpu.as_mut_ptr() as *mut u8,
				d_y.ptr() as *const u8,
				y_gpu.len() * 4,
				stream,
			);
		}
		hip::sync(stream);
		for p in 0..n_pairs {
			let e = exp_ids[p] as usize;
			let bi = tok_idx[p] as usize;
			let mut dot = 0.0f64;
			let mut na = 0.0f64;
			let mut nb = 0.0f64;
			for r in 0..rows {
				let mut acc = 0.0f64;
				for c in 0..cols {
					acc += (weights[e][r * cols + c] as f64) * (x_rot[bi * cols + c] as f64);
				}
				let expected = acc as f32;
				let actual = y_gpu[p * rows + r];
				dot += (actual as f64) * (expected as f64);
				na += (actual as f64) * (actual as f64);
				nb += (expected as f64) * (expected as f64);
			}
			let cos = dot / (na.sqrt() * nb.sqrt());
			assert!(cos > 0.9999, "pair {p} expert {e} cosine {cos} < 0.9999");
		}

		let RecordKind::Packed { code, s_row, streams, .. } = &recs[0].kind else {
			unreachable!();
		};
		let stream_bytes = fq.read_span(*streams).unwrap();
		let stream_words: Vec<u32> =
			stream_bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
		let ranges = [(0usize, 64usize), (128, 192)];
		let sliced_streams = crate::qwen::weights::packed_streams_row_slice_major(
			&stream_words,
			rows,
			cols,
			code.w,
			&ranges,
			"sliced gate_up",
		)
		.unwrap();
		let scale_bytes = fq.read_span(*s_row).unwrap();
		let scales: Vec<f32> =
			scale_bytes.as_chunks::<4>().0.iter().map(|w| f32::from_le_bytes(*w)).collect();
		let mut sliced_scales = Vec::new();
		for (r0, r1) in ranges {
			sliced_scales.extend_from_slice(&scales[r0..r1]);
		}
		let sub_rows = 128usize;
		let d_sliced_st = DevBuf::<u32>::new(sliced_streams.len());
		let d_sliced_sr = DevBuf::<f32>::new(sliced_scales.len());
		let d_sliced_y = DevBuf::<f32>::new(sub_rows);
		// SAFETY: sliced source vectors stay live until synchronization and the output row count is exact.
		unsafe {
			hip::upload_raw(
				d_sliced_st.ptr() as *mut u8,
				sliced_streams.as_ptr() as *const u8,
				sliced_streams.len() * 4,
				stream,
			);
			hip::upload_raw(
				d_sliced_sr.ptr() as *mut u8,
				sliced_scales.as_ptr() as *const u8,
				sliced_scales.len() * 4,
				stream,
			);
			hip::fk_moe_pairs_v2(
				stream,
				d_sliced_st.ptr(),
				d_wo.ptr(),
				d_fq.ptr(),
				d_sliced_sr.ptr(),
				d_u.ptr(),
				sub_rows as i32,
				cols as i32,
				1,
				d_ti.ptr(),
				d_ei.ptr(),
				d_xq.ptr(),
				d_xd.ptr(),
				d_xtot.ptr(),
				xs as i32,
				d_sliced_y.ptr(),
			);
		}
		let mut sliced_y = vec![0.0f32; sub_rows];
		// SAFETY: `sliced_y` remains live and untouched until synchronization.
		unsafe {
			hip::download_raw(
				sliced_y.as_mut_ptr() as *mut u8,
				d_sliced_y.ptr() as *const u8,
				sliced_y.len() * 4,
				stream,
			);
		}
		hip::sync(stream);
		let mut dot = 0.0f64;
		let mut na = 0.0f64;
		let mut nb = 0.0f64;
		let mut out_r = 0usize;
		for (r0, r1) in ranges {
			for r in r0..r1 {
				let mut acc = 0.0f64;
				for c in 0..cols {
					acc += (weights[0][r * cols + c] as f64) * (x_rot[c] as f64);
				}
				let expected = acc as f32;
				let actual = sliced_y[out_r];
				dot += (actual as f64) * (expected as f64);
				na += (actual as f64) * (actual as f64);
				nb += (expected as f64) * (expected as f64);
				out_r += 1;
			}
		}
		let cos = dot / (na.sqrt() * nb.sqrt());
		assert!(cos > 0.9999, "sliced gate_up cosine {cos} < 0.9999");

		let RecordKind::Packed {
			code: down_code,
			unit: down_unit,
			s_row: down_s_row,
			streams: down_streams,
			..
		} = &recs[1].kind
		else {
			unreachable!();
		};
		let down_bytes = fq.read_span(*down_streams).unwrap();
		let down_words: Vec<u32> =
			down_bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
		let col0 = 128usize;
		let sub_cols = 128usize;
		let sliced_down_streams = crate::qwen::weights::packed_streams_col_slice_major(
			&down_words,
			rows,
			cols,
			down_code.w,
			col0,
			col0 + sub_cols,
			"sliced down",
		)
		.unwrap();
		let sub_blocks = sub_cols / 32;
		let mut sub_xq = vec![0i8; sub_blocks * xs * 32];
		let mut sub_xd = vec![0.0f32; sub_blocks * xs];
		let mut sub_xtot = vec![0.0f32; b];
		for (bi, xtot) in sub_xtot.iter_mut().enumerate() {
			for blk in 0..sub_blocks {
				let src_cell = (col0 / 32 + blk) * xs + bi;
				let dst_cell = blk * xs + bi;
				sub_xd[dst_cell] = xd_host[src_cell];
				sub_xq[dst_cell * 32..dst_cell * 32 + 32]
					.copy_from_slice(&xq_host[src_cell * 32..src_cell * 32 + 32]);
				let qsum: f32 = sub_xq[dst_cell * 32..dst_cell * 32 + 32].iter().map(|&q| q as f32).sum();
				*xtot += sub_xd[dst_cell] * qsum;
			}
		}
		let down_scale_bytes = fq.read_span(*down_s_row).unwrap();
		let col_wo = [0i64];
		let col_fq = [down_code.fq_id().expect("fq code id")];
		let col_u = [*down_unit];
		let d_down_st = DevBuf::<u32>::new(sliced_down_streams.len());
		let d_down_sr = DevBuf::<f32>::new(down_scale_bytes.len() / 4);
		let d_down_wo = DevBuf::<i64>::new(1);
		let d_down_fq = DevBuf::<i32>::new(1);
		let d_down_u = DevBuf::<f32>::new(1);
		let d_down_xq = DevBuf::<i8>::new(sub_xq.len());
		let d_down_xd = DevBuf::<f32>::new(sub_xd.len());
		let d_down_xtot = DevBuf::<f32>::new(sub_xtot.len());
		let d_down_y = DevBuf::<f32>::new(rows);
		// SAFETY: down-source vectors stay live until synchronization and all output extents are explicit.
		unsafe {
			hip::upload_raw(
				d_down_st.ptr() as *mut u8,
				sliced_down_streams.as_ptr() as *const u8,
				sliced_down_streams.len() * 4,
				stream,
			);
			hip::upload_raw(
				d_down_sr.ptr() as *mut u8,
				down_scale_bytes.as_ptr(),
				down_scale_bytes.len(),
				stream,
			);
			hip::upload_raw(d_down_wo.ptr() as *mut u8, col_wo.as_ptr() as *const u8, 8, stream);
			hip::upload_raw(d_down_fq.ptr() as *mut u8, col_fq.as_ptr() as *const u8, 4, stream);
			hip::upload_raw(d_down_u.ptr() as *mut u8, col_u.as_ptr() as *const u8, 4, stream);
			hip::upload_raw(d_down_xq.ptr() as *mut u8, sub_xq.as_ptr() as *const u8, sub_xq.len(), stream);
			hip::upload_raw(
				d_down_xd.ptr() as *mut u8,
				sub_xd.as_ptr() as *const u8,
				sub_xd.len() * 4,
				stream,
			);
			hip::upload_raw(
				d_down_xtot.ptr() as *mut u8,
				sub_xtot.as_ptr() as *const u8,
				sub_xtot.len() * 4,
				stream,
			);
			hip::fk_moe_pairs_v2(
				stream,
				d_down_st.ptr(),
				d_down_wo.ptr(),
				d_down_fq.ptr(),
				d_down_sr.ptr(),
				d_down_u.ptr(),
				rows as i32,
				sub_cols as i32,
				1,
				d_ti.ptr(),
				d_ei.ptr(),
				d_down_xq.ptr(),
				d_down_xd.ptr(),
				d_down_xtot.ptr(),
				xs as i32,
				d_down_y.ptr(),
			);
		}
		let mut down_y = vec![0.0f32; rows];
		// SAFETY: `down_y` remains live and untouched until synchronization.
		unsafe {
			hip::download_raw(
				down_y.as_mut_ptr() as *mut u8,
				d_down_y.ptr() as *const u8,
				down_y.len() * 4,
				stream,
			);
		}
		hip::sync(stream);
		dot = 0.0;
		na = 0.0;
		nb = 0.0;
		for r in 0..rows {
			let mut acc = 0.0f64;
			for c in 0..sub_cols {
				acc += (weights[1][r * cols + col0 + c] as f64) * (x_rot[col0 + c] as f64);
			}
			let expected = acc as f32;
			let actual = down_y[r];
			dot += (actual as f64) * (expected as f64);
			na += (actual as f64) * (actual as f64);
			nb += (expected as f64) * (expected as f64);
		}
		let cos = dot / (na.sqrt() * nb.sqrt());
		assert!(cos > 0.9999, "sliced down cosine {cos} < 0.9999");
	}

	#[test]
	#[ignore = "requires ROCm GPU"]
	fn gpu_moe_v2_unrotated_epilogue_and_reduce() {
		use crate::hip::{self, DevBuf};

		let n_dev = hip::init();
		if n_dev == 0 {
			return;
		}
		hip::set_device(0);
		let s = hip::stream_create();
		let inter = 128usize;
		let gate: Vec<f32> = (0..inter).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
		let up: Vec<f32> = (0..inter).map(|i| ((i % 13) as f32 - 6.0) * 0.07).collect();
		let gu: Vec<f32> = gate.iter().chain(&up).copied().collect();
		let signs = vec![u32::MAX; 8];
		let exp = [0i32];
		let d_gu = DevBuf::from_slice(&gu, s);
		let d_signs = DevBuf::from_slice(&signs, s);
		let d_exp = DevBuf::from_slice(&exp, s);
		let d_xq = DevBuf::<i8>::new(inter);
		let d_xd = DevBuf::<f32>::new(inter / 32);
		let d_xtot = DevBuf::<f32>::new(1);
		// SAFETY: all inputs are live device buffers and the output buffers have the kernel's required sizes.
		unsafe {
			hip::fk_moe_swiglu_had_quant_v2(
				s,
				d_gu.ptr(),
				d_signs.ptr(),
				d_signs.ptr(),
				d_exp.ptr(),
				d_xq.ptr(),
				d_xd.ptr(),
				d_xtot.ptr(),
				1,
				1,
				inter as i32,
				1,
				1,
			);
		}
		let mut got_xq = vec![0i8; inter];
		let mut got_xd = vec![0.0f32; inter / 32];
		let mut got_xtot = [0.0f32; 1];
		// SAFETY: host destinations remain live and untouched until the stream is synchronized.
		unsafe {
			d_xq.download(&mut got_xq, s);
			d_xd.download(&mut got_xd, s);
			d_xtot.download(&mut got_xtot, s);
		}
		hip::sync(s);

		let mut expected_xq = vec![0i8; inter];
		let mut expected_xd = vec![0.0f32; inter / 32];
		let mut expected_xtot = 0.0f32;
		for blk in 0..inter / 32 {
			let mut values = [0.0f32; 32];
			let mut amax = 0.0f32;
			for (k, slot) in values.iter_mut().enumerate() {
				let i = blk * 32 + k;
				let g = gate[i];
				let v = g / (1.0 + (-g).exp()) * up[i];
				*slot = v;
				amax = amax.max(v.abs());
			}
			let d = amax / 127.0;
			expected_xd[blk] = d;
			let mut qsum = 0.0f32;
			for (k, &v) in values.iter().enumerate() {
				let q = if d > 0.0 { (v / d).round_ties_even() } else { 0.0 };
				let qi = q.clamp(-127.0, 127.0) as i8;
				expected_xq[blk * 32 + k] = qi;
				qsum += qi as f32;
			}
			expected_xtot += d * qsum;
		}
		assert_eq!(got_xq, expected_xq);
		for (got, expected) in got_xd.iter().zip(&expected_xd) {
			assert!((got - expected).abs() < 1e-6);
		}
		assert!((got_xtot[0] - expected_xtot).abs() < 1e-5);

		let hidden = 128usize;
		let down: Vec<f32> = (0..2 * hidden).map(|i| if i < hidden { 1.0 } else { 2.0 }).collect();
		let weights = [0.25f32, 0.5];
		let exp2 = [0i32, 1];
		let reduce_signs = vec![u32::MAX; 8];
		let d_down = DevBuf::from_slice(&down, s);
		let d_weights = DevBuf::from_slice(&weights, s);
		let d_exp2 = DevBuf::from_slice(&exp2, s);
		let d_reduce_signs = DevBuf::from_slice(&reduce_signs, s);
		let d_out = DevBuf::<f32>::zeroed(hidden, s);
		// SAFETY: both expert rows, weights, and sign tables are live; the output has one hidden row.
		unsafe {
			hip::fk_moe_down_unrot_reduce_v2(
				s,
				d_down.ptr(),
				d_reduce_signs.ptr(),
				d_exp2.ptr(),
				d_weights.ptr(),
				d_out.ptr(),
				hidden as i32,
				2,
				1,
				1,
			);
		}
		let mut out = vec![0.0f32; hidden];
		// SAFETY: the host output remains live and untouched until synchronization.
		unsafe { d_out.download(&mut out, s) };
		hip::sync(s);
		for v in out {
			assert!((v - 1.25).abs() < 1e-6);
		}

		let d_xq_legacy = DevBuf::<i8>::zeroed(inter, s);
		let d_xd_legacy = DevBuf::<f32>::zeroed(inter / 32, s);
		let d_xtot_legacy = DevBuf::<f32>::zeroed(1, s);
		let d_xq_v2 = DevBuf::<i8>::zeroed(inter, s);
		let d_xd_v2 = DevBuf::<f32>::zeroed(inter / 32, s);
		let d_xtot_v2 = DevBuf::<f32>::zeroed(1, s);
		// SAFETY: both launch pairs use the same live inputs and distinct, correctly sized outputs.
		unsafe {
			hip::fk_moe_swiglu_had_quant(
				s,
				d_gu.ptr(),
				d_signs.ptr(),
				d_signs.ptr(),
				d_exp.ptr(),
				d_xq_legacy.ptr(),
				d_xd_legacy.ptr(),
				d_xtot_legacy.ptr(),
				1,
				1,
				inter as i32,
				1,
			);
			hip::fk_moe_swiglu_had_quant_v2(
				s,
				d_gu.ptr(),
				d_signs.ptr(),
				d_signs.ptr(),
				d_exp.ptr(),
				d_xq_v2.ptr(),
				d_xd_v2.ptr(),
				d_xtot_v2.ptr(),
				1,
				1,
				inter as i32,
				1,
				128,
			);
		}
		let mut legacy_xq = vec![0i8; inter];
		let mut v2_xq = vec![0i8; inter];
		let mut legacy_xd = vec![0.0f32; inter / 32];
		let mut v2_xd = vec![0.0f32; inter / 32];
		let mut legacy_xtot = [0.0f32; 1];
		let mut v2_xtot = [0.0f32; 1];
		// SAFETY: all host destinations remain live and untouched until synchronization.
		unsafe {
			d_xq_legacy.download(&mut legacy_xq, s);
			d_xq_v2.download(&mut v2_xq, s);
			d_xd_legacy.download(&mut legacy_xd, s);
			d_xd_v2.download(&mut v2_xd, s);
			d_xtot_legacy.download(&mut legacy_xtot, s);
			d_xtot_v2.download(&mut v2_xtot, s);
		}
		hip::sync(s);
		assert_eq!(legacy_xq, v2_xq);
		assert_eq!(legacy_xd, v2_xd);
		assert_eq!(legacy_xtot, v2_xtot);

		let d_out_legacy = DevBuf::<f32>::zeroed(hidden, s);
		let d_out_v2 = DevBuf::<f32>::zeroed(hidden, s);
		// SAFETY: the reduce inputs are live and each output has one hidden row.
		unsafe {
			hip::fk_moe_down_unrot_reduce(
				s,
				d_down.ptr(),
				d_reduce_signs.ptr(),
				d_exp2.ptr(),
				d_weights.ptr(),
				d_out_legacy.ptr(),
				hidden as i32,
				2,
				1,
			);
			hip::fk_moe_down_unrot_reduce_v2(
				s,
				d_down.ptr(),
				d_reduce_signs.ptr(),
				d_exp2.ptr(),
				d_weights.ptr(),
				d_out_v2.ptr(),
				hidden as i32,
				2,
				1,
				128,
			);
		}
		let mut legacy_out = vec![0.0f32; hidden];
		let mut v2_out = vec![0.0f32; hidden];
		// SAFETY: both host outputs remain live and untouched until synchronization.
		unsafe {
			d_out_legacy.download(&mut legacy_out, s);
			d_out_v2.download(&mut v2_out, s);
		}
		hip::sync(s);
		assert_eq!(legacy_out, v2_out);
	}

	#[test]
	#[ignore = "requires a ROCm GPU and the upstream vectors_v2 fixtures ($FITQ_VECTORS2_DIR)"]
	fn gpu_debug_tile_matches_host_decode() {
		use crate::hip::{self, DevBuf};
		let vec_dir =
			crate::testsupport::require_fixture("FITQ_VECTORS2_DIR", "the upstream vectors_v2 directory");
		let n_dev = hip::init();
		if n_dev == 0 {
			return;
		}
		hip::set_device(if n_dev > 1 { 1 } else { 0 });
		let stream = hip::stream_create();
		let fq = Fitq::open(vec_dir.join("single")).expect("open vectors_v2/single");
		for (tname, rec) in &fq.tensors {
			let RecordKind::Packed { code, streams, .. } = &rec.kind else {
				continue;
			};
			let raw = fq.read_span(*streams).unwrap();
			let d_st = DevBuf::<u32>::new(raw.len() / 4);
			let d_out = DevBuf::<u8>::new(256);
			unsafe {
				hip::upload_raw(d_st.ptr() as *mut u8, raw.as_ptr(), raw.len(), stream);
				hip::fk_debug_tile(stream, d_st.ptr(), code.fq_id().unwrap(), d_out.ptr());
			}
			let mut gpu_q = vec![0u8; 256];
			unsafe {
				hip::download_raw(gpu_q.as_mut_ptr(), d_out.ptr() as *const u8, 256, stream);
			}
			hip::sync(stream);
			let mut words = vec![0u32; code.w];
			for (i, w) in words.iter_mut().enumerate() {
				*w = u32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
			}
			let mut host_q = [0u8; 256];
			codec::decode_ring_into(&words, 256, *code, &mut host_q);
			for i in 0..256 {
				assert_eq!(gpu_q[i], host_q[i], "{tname} tile byte {i}");
			}
			eprintln!("[fitq-gpu] debug tile {tname} {:?} matches host", code.name);
		}
	}

	fn write_minimal_fitq(path: &Path, header_json: &Value, payload: &[u8]) {
		let mut hdr = serde_json::to_vec(header_json).unwrap();
		let padded_hdr_len = (16 + hdr.len()).div_ceil(64) * 64 - 16;
		hdr.resize(padded_hdr_len, b' ');
		let mut buf = Vec::new();
		buf.extend_from_slice(FITQ_MAGIC);
		buf.extend_from_slice(&1u32.to_le_bytes());
		buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
		buf.extend_from_slice(&hdr);
		buf.extend_from_slice(payload);
		fs::write(path, buf).unwrap();
	}

	#[test]
	fn malformed_fitq_shapes_return_errors_not_panics() {
		let tmp = std::env::temp_dir().join(format!("fitq_bad_shapes_{}.fitq", std::process::id()));
		let hdr = serde_json::json!({
						"format": "FITQ",
						"version": 1,
						"meta": {},
						"tensors": {
										"bad_i64": {
														"kind": "exact",
														"dtype": "I64",
														"layer": -1,
														"role": "meta",
														"shape": [4],
														"parts": { "data": [0, 16] }
										},
										"trunc_table": {
														"kind": "int8row",
														"layer": -1,
														"role": "embed",
														"shape": [4, 8],
														"parts": { "scale": [0, 8], "u8": [64, 16] }
										},
										"overflow_table": {
														"kind": "int8row",
														"layer": -1,
														"role": "embed",
														"shape": [(u64::MAX / 4), 8],
														"parts": { "scale": [0, 8], "u8": [64, 16] }
										}
						}
		});
		write_minimal_fitq(&tmp, &hdr, &[0u8; 128]);
		let fq = Fitq::open(&tmp).unwrap();
		let _ = fs::remove_file(&tmp);

		assert!(fq.decode_i64("bad_i64").is_err());
		assert!(fq.decode_table_rows("trunc_table", &[0]).is_err());
		assert!(fq.decode_table_rows("overflow_table", &[0]).is_err());
		assert!(fq.decode_unrotated_f32("trunc_table").is_err());
		assert!(fq.decode_unrotated_f32("overflow_table").is_err());
	}
}

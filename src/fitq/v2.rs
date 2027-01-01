//! FITQ 2.0 container reader: `fitq_manifest.json` + sharded `safetensors`
//! (upstream `FORMAT.md` §1, §1.3, §7).
//!
//! Opens a v2 folder, validates the open-time refusals and manifest integrity
//! (`meta.signature` and `meta.weights_sha256`), and resolves every tensor part to a
//! `(shard, offset)` span in its shard's data region. Padding tensors
//! (`__fitq_pad_*`, `__fitq_shard_pad`) are never referenced by the manifest and are
//! ignored. Per-tensor `meta.tensor_sha256` verification is on demand via
//! [`super::Fitq::verify_tensor_sha256`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use serde_json::Value;

use super::codec::{self, CodeType};
use super::{Fitq, RecordKind, Span, TensorRec};

const MANIFEST: &str = "fitq_manifest.json";

struct StEntry {
	dtype: String,
	shape: Vec<usize>,
	start: u64,
	len: usize,
}

struct ShardHeader {
	data_offset: u64,
	entries: BTreeMap<String, StEntry>,
}

pub(super) fn open_v2(folder: &Path) -> Result<Fitq, String> {
	let manifest_path = folder.join(MANIFEST);
	let raw =
		std::fs::read(&manifest_path).map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
	let manifest: Value = serde_json::from_slice(&raw).map_err(|e| format!("{MANIFEST}: {e}"))?;
	let obj = manifest.as_object().ok_or_else(|| format!("{MANIFEST}: not a JSON object"))?;
	if obj.get("format").and_then(Value::as_str) != Some("FITQ") {
		return Err(format!("{MANIFEST}: format is not FITQ"));
	}
	if obj.get("version").and_then(Value::as_u64) != Some(2) {
		return Err(format!("{MANIFEST}: version is not 2"));
	}
	if obj.get("tile_order").and_then(Value::as_str) != Some("input_major") {
		return Err(format!("{MANIFEST}: tile_order is not input_major"));
	}
	let meta = obj.get("meta").cloned().ok_or_else(|| format!("{MANIFEST}: missing meta"))?;
	check_meta(&meta)?;

	let shard_descs = meta
		.get("shards")
		.and_then(Value::as_array)
		.filter(|a| !a.is_empty())
		.ok_or("meta.shards: missing or empty")?;
	let mut files = Vec::with_capacity(shard_descs.len());
	let mut data_offsets = Vec::with_capacity(shard_descs.len());
	let mut headers = Vec::with_capacity(shard_descs.len());
	for (i, desc) in shard_descs.iter().enumerate() {
		let file_name = desc
			.get("file")
			.and_then(Value::as_str)
			.filter(|f| !f.is_empty() && !f.contains('/') && !f.contains('\\'))
			.ok_or_else(|| format!("meta.shards[{i}]: bad file name"))?;
		let bytes = desc
			.get("bytes")
			.and_then(Value::as_u64)
			.ok_or_else(|| format!("meta.shards[{i}]: missing bytes"))?;
		let data_offset = desc
			.get("data_offset")
			.and_then(Value::as_u64)
			.ok_or_else(|| format!("meta.shards[{i}]: missing data_offset"))?;
		let sha = desc
			.get("sha256")
			.and_then(Value::as_str)
			.ok_or_else(|| format!("meta.shards[{i}]: missing sha256"))?;
		if !codec::is_lower_hex64(sha) {
			return Err(format!("meta.shards[{i}]: sha256 is not 64 lowercase hex digits"));
		}
		let path = folder.join(file_name);
		let file = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
		let file_len = file.metadata().map_err(|e| format!("stat {}: {e}", path.display()))?.len();
		if file_len != bytes {
			return Err(format!(
				"meta.shards[{i}]: {} is {file_len} bytes, descriptor says {bytes}",
				path.display()
			));
		}
		let header = parse_safetensors_header(&file, file_len)?;
		if header.data_offset != data_offset {
			return Err(format!(
				"meta.shards[{i}]: data_offset {data_offset} != parsed header boundary {}",
				header.data_offset
			));
		}
		files.push(file);
		data_offsets.push(data_offset);
		headers.push(header);
	}

	let raw_tensors = obj
		.get("tensors")
		.and_then(Value::as_object)
		.ok_or_else(|| format!("{MANIFEST}: missing tensors object"))?;
	let mut tensors = BTreeMap::new();
	for (name, v) in raw_tensors {
		let rec = parse_record_v2(name, v, &headers)?;
		tensors.insert(name.clone(), rec);
	}
	verify_integrity(&raw, &meta, obj)?;
	let tensor_sha =
		meta.get("tensor_sha256").and_then(Value::as_object).ok_or("meta.tensor_sha256: missing")?;
	if tensor_sha.len() != tensors.len() || tensor_sha.keys().any(|k| !tensors.contains_key(k)) {
		return Err("meta.tensor_sha256: keys do not match the tensor set".to_string());
	}

	let first_data_offset = data_offsets[0];
	Ok(Fitq {
		path: manifest_path,
		folder: folder.to_path_buf(),
		version: 2,
		files,
		data_offsets,
		file_len: shard_descs[0].get("bytes").and_then(Value::as_u64).unwrap_or(0),
		payload_offset: first_data_offset,
		meta,
		tensors,
	})
}

fn check_meta(meta: &Value) -> Result<(), String> {
	for forbidden in ["sizes", "stats"] {
		if meta.get(forbidden).is_some() {
			return Err(format!("meta.{forbidden}: forbidden in a FITQ 2.0 manifest"));
		}
	}
	if let Some(snapshot) = meta.get("snapshot")
		&& !matches!(snapshot.as_str(), Some("2.0") | Some("2.0-dev"))
	{
		return Err("meta.snapshot: expected \"2.0\" or \"2.0-dev\"".to_string());
	}
	let names = meta.get("names").and_then(Value::as_object).ok_or("meta.names: missing")?;
	let mut keys: Vec<&str> = names.keys().map(String::as_str).collect();
	keys.sort_unstable();
	if keys != ["embedding", "experts", "head", "layers"] {
		return Err("meta.names: must have exactly embedding, experts, head, layers".to_string());
	}
	for (k, v) in names {
		if v.as_str().is_none_or(str::is_empty) {
			return Err(format!("meta.names.{k}: must be a non-empty string"));
		}
	}
	match meta.get("partial") {
		None => return Err("meta.partial: required".to_string()),
		Some(Value::Null) => {}
		Some(_) => return Err("meta.partial: partial checkpoints are refused".to_string()),
	}
	if matches!(meta.get("trim"), Some(v) if !v.is_null()) {
		return Err("meta.trim: trimmed checkpoints are refused".to_string());
	}
	if let Some(a8) = meta.get("a8_block_size")
		&& a8.as_u64() != Some(128)
	{
		return Err("meta.a8_block_size: only block-128 A8 is supported".to_string());
	}
	if let Some(features) = meta.get("required_features") {
		let arr = features.as_array().ok_or("meta.required_features: must be an array")?;
		if !arr.is_empty() {
			return Err(format!(
				"meta.required_features: unsupported feature {:?}",
				arr[0].as_str().unwrap_or("<non-string>")
			));
		}
	}
	Ok(())
}

fn verify_integrity(
	raw: &[u8], meta: &Value, obj: &serde_json::Map<String, Value>,
) -> Result<(), String> {
	let tensor_sha =
		meta.get("tensor_sha256").and_then(Value::as_object).ok_or("meta.tensor_sha256: missing")?;
	let stored_weights = meta
		.get("weights_sha256")
		.and_then(Value::as_str)
		.filter(|s| codec::is_lower_hex64(s))
		.ok_or("meta.weights_sha256: missing or not 64 lowercase hex digits")?;
	let stored_sig = meta
		.get("signature")
		.and_then(Value::as_str)
		.filter(|s| codec::is_lower_hex64(s))
		.ok_or("meta.signature: missing or not 64 lowercase hex digits")?;

	let tensors = obj.get("tensors").and_then(Value::as_object).ok_or("missing tensors object")?;
	let mut logical: BTreeMap<String, Value> = BTreeMap::new();
	for (name, rec) in tensors {
		let Some(record) = rec.as_object() else {
			return Err(format!("tensor {name:?}: not an object"));
		};
		let mut ent: BTreeMap<String, Value> = BTreeMap::new();
		for (k, v) in record {
			if k == "parts" || k == "shard" {
				continue;
			}
			if k == "unit" {
				let f = v
					.as_f64()
					.filter(|f| f.is_finite() && *f > 0.0)
					.ok_or_else(|| format!("tensor {name:?}: bad unit {v}"))?;
				ent.insert(k.clone(), Value::String(format!("{:08x}", (f as f32).to_bits()).to_string()));
			} else {
				ent.insert(k.clone(), v.clone());
			}
		}
		logical.insert(name.clone(), Value::Object(ent.into_iter().collect()));
	}
	let mut preimage: BTreeMap<String, Value> = BTreeMap::new();
	preimage.insert("tensor_sha256".to_string(), Value::Object(tensor_sha.clone()));
	preimage.insert("tensors".to_string(), Value::Object(logical.into_iter().collect()));
	let preimage_json = canonical_json(&Value::Object(preimage.into_iter().collect()))?;
	let got_weights = codec::sha256_hex(preimage_json.as_bytes());
	if got_weights != stored_weights {
		return Err(format!("meta.weights_sha256: {stored_weights} != computed {got_weights}"));
	}

	let text = std::str::from_utf8(raw).map_err(|_| "manifest is not UTF-8".to_string())?;
	let (start, end) = signature_value_span(text)?;
	if &text[start..end] != stored_sig {
		return Err("meta.signature: stored value does not match the manifest text".to_string());
	}
	let mut zeroed = raw.to_vec();
	for b in &mut zeroed[start..end] {
		*b = b'0';
	}
	let got_sig = codec::sha256_hex(&zeroed);
	if got_sig != stored_sig {
		return Err(format!("meta.signature: {stored_sig} != computed {got_sig}"));
	}
	Ok(())
}

/// Byte span of the hex digits inside `meta.signature` in the manifest text.
///
/// Other `"signature"` keys can sit earlier in the file (a nested
/// `meta.hout.signature` object in the 3.50 bpw pack), so the span is the one
/// string value that holds 64 lowercase hex digits.
fn signature_value_span(text: &str) -> Result<(usize, usize), String> {
	let key_len = "\"signature\"".len();
	let mut found: Option<(usize, usize)> = None;
	let mut from = 0usize;
	while let Some(rel) = text[from..].find("\"signature\"") {
		let key = from + rel;
		from = key + key_len;
		let Some(colon) = text[from..].find(':').map(|i| from + i) else { continue };
		let after = text[colon + 1..].trim_start();
		if !after.starts_with('"') {
			continue;
		}
		let open = text.len() - after.len();
		let Some(close_rel) = after[1..].find('"').map(|i| open + 1 + i) else { continue };
		if !codec::is_lower_hex64(&text[open + 1..close_rel]) {
			continue;
		}
		if found.is_some() {
			return Err("meta.signature: more than one 64-hex signature string".to_string());
		}
		found = Some((open + 1, close_rel));
	}
	found.ok_or_else(|| "meta.signature: value is not 64 hex digits".to_string())
}

fn canonical_json(v: &Value) -> Result<String, String> {
	let mut out = String::new();
	write_canonical(v, &mut out)?;
	Ok(out)
}

fn write_canonical(v: &Value, out: &mut String) -> Result<(), String> {
	match v {
		Value::Null => out.push_str("null"),
		Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
		Value::Number(n) => {
			if let Some(i) = n.as_i64() {
				out.push_str(&i.to_string());
			} else if let Some(u) = n.as_u64() {
				out.push_str(&u.to_string());
			} else {
				return Err(format!("canonical JSON: non-integer number {n}"));
			}
		}
		Value::String(s) => write_canonical_string(s, out),
		Value::Array(items) => {
			out.push('[');
			for (i, item) in items.iter().enumerate() {
				if i > 0 {
					out.push(',');
				}
				write_canonical(item, out)?;
			}
			out.push(']');
		}
		Value::Object(map) => {
			let mut keys: Vec<&String> = map.keys().collect();
			keys.sort();
			out.push('{');
			for (i, k) in keys.iter().enumerate() {
				if i > 0 {
					out.push(',');
				}
				write_canonical_string(k, out);
				out.push(':');
				write_canonical(&map[*k], out)?;
			}
			out.push('}');
		}
	}
	Ok(())
}

fn write_canonical_string(s: &str, out: &mut String) {
	out.push('"');
	for ch in s.chars() {
		match ch {
			'"' => out.push_str("\\\""),
			'\\' => out.push_str("\\\\"),
			'\n' => out.push_str("\\n"),
			'\r' => out.push_str("\\r"),
			'\t' => out.push_str("\\t"),
			'\u{08}' => out.push_str("\\b"),
			'\u{0c}' => out.push_str("\\f"),
			c if (c as u32) < 0x20 => {
				out.push_str(&format!("\\u{:04x}", c as u32));
			}
			c if (c as u32) < 0x80 => out.push(c),
			c if (c as u32) <= 0xffff => {
				out.push_str(&format!("\\u{:04x}", c as u32));
			}
			c => {
				let v = c as u32 - 0x10000;
				out.push_str(&format!("\\u{:04x}\\u{:04x}", 0xd800 + (v >> 10), 0xdc00 + (v & 0x3ff)));
			}
		}
	}
	out.push('"');
}

fn parse_safetensors_header(file: &File, file_len: u64) -> Result<ShardHeader, String> {
	if file_len < 8 {
		return Err("safetensors shard shorter than 8 bytes".to_string());
	}
	let mut len_buf = [0u8; 8];
	file.read_exact_at(&mut len_buf, 0).map_err(|e| format!("read safetensors header length: {e}"))?;
	let header_len = u64::from_le_bytes(len_buf);
	let data_offset = 8u64.checked_add(header_len).ok_or("safetensors header length overflow")?;
	if data_offset > file_len {
		return Err("safetensors header runs past end of file".to_string());
	}
	let mut raw = vec![0u8; header_len as usize];
	file.read_exact_at(&mut raw, 8).map_err(|e| format!("read safetensors header: {e}"))?;
	let header: Value =
		serde_json::from_slice(&raw).map_err(|e| format!("safetensors header JSON: {e}"))?;
	let obj = header.as_object().ok_or("safetensors header is not a JSON object")?;
	let mut entries = BTreeMap::new();
	for (name, v) in obj {
		if name == "__metadata__" {
			continue;
		}
		let o = v.as_object().ok_or_else(|| format!("safetensors entry {name:?}: not an object"))?;
		let dtype = o
			.get("dtype")
			.and_then(Value::as_str)
			.ok_or_else(|| format!("safetensors entry {name:?}: missing dtype"))?
			.to_string();
		let shape: Vec<usize> = o
			.get("shape")
			.and_then(Value::as_array)
			.ok_or_else(|| format!("safetensors entry {name:?}: missing shape"))?
			.iter()
			.map(|x| x.as_u64().map(|n| n as usize))
			.collect::<Option<_>>()
			.ok_or_else(|| format!("safetensors entry {name:?}: bad shape"))?;
		let offs = o
			.get("data_offsets")
			.and_then(Value::as_array)
			.filter(|a| a.len() == 2)
			.ok_or_else(|| format!("safetensors entry {name:?}: bad data_offsets"))?;
		let start =
			offs[0].as_u64().ok_or_else(|| format!("safetensors entry {name:?}: bad data offset"))?;
		let end = offs[1].as_u64().ok_or_else(|| format!("safetensors entry {name:?}: bad data end"))?;
		if end < start || end > file_len - data_offset {
			return Err(format!("safetensors entry {name:?}: data range [{start}, {end}] out of bounds"));
		}
		entries.insert(name.clone(), StEntry { dtype, shape, start, len: (end - start) as usize });
	}
	Ok(ShardHeader { data_offset, entries })
}

fn part_span(
	headers: &[ShardHeader], shard: usize, parts: &serde_json::Map<String, Value>, logical: &str,
	expected_name: &str, dtype: &str, shape: &[usize],
) -> Result<Span, String> {
	let st_name =
		parts.get(logical).and_then(Value::as_str).ok_or_else(|| format!("missing part {logical:?}"))?;
	if st_name != expected_name {
		return Err(format!("part {logical:?}: safetensors name {st_name:?} != {expected_name:?}"));
	}
	let entry = headers[shard]
		.entries
		.get(st_name)
		.ok_or_else(|| format!("part {logical:?}: {st_name:?} not in shard {shard}"))?;
	if entry.dtype != dtype || entry.shape.as_slice() != shape {
		return Err(format!(
			"part {logical:?}: header is {} {:?}, expected {dtype} {shape:?}",
			entry.dtype, entry.shape
		));
	}
	let itemsize =
		dtype_itemsize(dtype).ok_or_else(|| format!("part {logical:?}: unknown dtype {dtype}"))?;
	let expected_len = shape
		.iter()
		.copied()
		.try_fold(itemsize, usize::checked_mul)
		.ok_or_else(|| format!("part {logical:?}: byte size overflows"))?;
	if entry.len != expected_len {
		return Err(format!("part {logical:?}: {} bytes, expected {expected_len}", entry.len));
	}
	Ok(Span { shard, offset: entry.start, len: entry.len })
}

fn dtype_itemsize(dtype: &str) -> Option<usize> {
	Some(match dtype {
		"BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
		"U16" | "I16" | "F16" | "BF16" => 2,
		"U32" | "I32" | "F32" => 4,
		"U64" | "I64" | "F64" => 8,
		_ => return None,
	})
}

fn parse_record_v2(name: &str, v: &Value, headers: &[ShardHeader]) -> Result<TensorRec, String> {
	let super::RecordMeta { obj: o, kind, layer, role, shape, parts } =
		super::parse_record_meta(name, v)?;
	if shape.is_empty() {
		return Err(format!("tensor {name:?}: missing shape"));
	}
	let shard = o
		.get("shard")
		.and_then(Value::as_u64)
		.filter(|s| *s < headers.len() as u64)
		.map(|s| s as usize)
		.ok_or_else(|| format!("tensor {name:?}: shard index out of range"))?;

	let kind_rec = match kind {
		"packed" => {
			let code_s = super::req_str(name, o, "code")?;
			let code = CodeType::from_str_v2(code_s)
				.ok_or_else(|| format!("tensor {name:?}: illegal code {code_s:?} in container v2"))?;
			let unit = parse_unit(name, o)?;
			let rot_in = rot_of(o, "rot_in")?;
			let rot_out = rot_of(o, "rot_out")?;
			let (n, k) = matrix_shape(name, &shape)?;
			check_rot(name, rot_in, k, "rot_in")?;
			check_rot(name, rot_out, n, "rot_out")?;
			let sign_in = sign_in_of(name, o, rot_in)?;
			if o.get("tile_order").and_then(Value::as_str) != Some("input_major") {
				return Err(format!("tensor {name:?}: tile_order is not input_major"));
			}
			if o.get("effort").and_then(Value::as_str).is_none() {
				return Err(format!("tensor {name:?}: missing effort"));
			}
			let mut expected: BTreeSet<&str> = BTreeSet::from(["s_row", "streams"]);
			if rot_out > 1 {
				expected.insert("out_signs");
			}
			check_part_set(name, parts, &expected)?;
			RecordKind::Packed {
				code,
				unit,
				rot_in,
				rot_out,
				sign_in,
				s_row: part_span(headers, shard, parts, "s_row", &format!("{name}.s_row"), "F32", &[n])?,
				streams: part_span(
					headers,
					shard,
					parts,
					"streams",
					&format!("{name}.streams"),
					"U32",
					&[k / 16, n / 16, code.w],
				)?,
				out_signs: if rot_out > 1 {
					Some(part_span(
						headers,
						shard,
						parts,
						"out_signs",
						&format!("{name}.out_signs"),
						"U32",
						&[n.div_ceil(32)],
					)?)
				} else {
					None
				},
			}
		}
		"plain8" => {
			let rot_in = rot_of(o, "rot_in")?;
			let rot_out = rot_of(o, "rot_out")?;
			let (n, k) = matrix_shape(name, &shape)?;
			check_rot(name, rot_in, k, "rot_in")?;
			check_rot(name, rot_out, n, "rot_out")?;
			let sign_in = sign_in_of(name, o, rot_in)?;
			let mut expected: BTreeSet<&str> = BTreeSet::from(["s_row", "u8"]);
			if rot_out > 1 {
				expected.insert("out_signs");
			}
			check_part_set(name, parts, &expected)?;
			RecordKind::Plain8 {
				rot_in,
				rot_out,
				sign_in,
				s_row: part_span(headers, shard, parts, "s_row", &format!("{name}.s_row"), "F32", &[n])?,
				u8_part: part_span(headers, shard, parts, "u8", &format!("{name}.q"), "U8", &[n, k])?,
				out_signs: if rot_out > 1 {
					Some(part_span(
						headers,
						shard,
						parts,
						"out_signs",
						&format!("{name}.out_signs"),
						"U32",
						&[n.div_ceil(32)],
					)?)
				} else {
					None
				},
			}
		}
		"int8row" => {
			let (r, d) = table_shape(name, &shape)?;
			check_part_set(name, parts, &BTreeSet::from(["scale", "u8"]))?;
			RecordKind::Int8Row {
				scale: part_span(headers, shard, parts, "scale", &format!("{name}.scales"), "F16", &[r])?,
				u8_part: part_span(headers, shard, parts, "u8", &format!("{name}.q"), "U8", &[r, d])?,
			}
		}
		"packedrow" => {
			let code_s = super::req_str(name, o, "code")?;
			let code = CodeType::from_str_v2(code_s)
				.ok_or_else(|| format!("tensor {name:?}: illegal code {code_s:?} in container v2"))?;
			let unit = parse_unit(name, o)?;
			if o.get("effort").and_then(Value::as_str).is_none() {
				return Err(format!("tensor {name:?}: missing effort"));
			}
			let (r, d) = table_shape(name, &shape)?;
			if !d.is_multiple_of(32) || (code.v == 16 && !d.is_multiple_of(64)) {
				return Err(format!("tensor {name:?}: packedrow width {d} not a multiple of 32 (64 for V=16)"));
			}
			let words = packedrow_words(name, code, d)?;
			check_part_set(name, parts, &BTreeSet::from(["scale", "streams"]))?;
			RecordKind::PackedRow {
				code,
				unit,
				scale: part_span(headers, shard, parts, "scale", &format!("{name}.scales"), "F16", &[r])?,
				streams: part_span(
					headers,
					shard,
					parts,
					"streams",
					&format!("{name}.streams"),
					"U32",
					&[r, words],
				)?,
			}
		}
		"exact" => {
			let dtype = super::req_str(name, o, "dtype")?;
			if dtype_itemsize(dtype).is_none() {
				return Err(format!("tensor {name:?}: unknown exact dtype {dtype:?}"));
			}
			check_part_set(name, parts, &BTreeSet::from(["data"]))?;
			RecordKind::Exact {
				dtype: dtype.to_string(),
				data: part_span(headers, shard, parts, "data", name, dtype, &shape)?,
			}
		}
		"signs" => {
			let n =
				o.get("n").and_then(Value::as_u64).ok_or_else(|| format!("tensor {name:?}: missing n"))?
					as usize;
			let block = o
				.get("block")
				.and_then(Value::as_u64)
				.ok_or_else(|| format!("tensor {name:?}: missing block"))? as usize;
			if shape.as_slice() != [n] || n == 0 || !block.is_power_of_two() || !n.is_multiple_of(block) {
				return Err(format!("tensor {name:?}: signs n={n} block={block} shape {shape:?}"));
			}
			check_part_set(name, parts, &BTreeSet::from(["bits"]))?;
			RecordKind::Signs {
				n,
				block,
				bits: part_span(
					headers,
					shard,
					parts,
					"bits",
					&format!("{name}.signs"),
					"U32",
					&[n.div_ceil(32)],
				)?,
			}
		}
		other => return Err(format!("tensor {name:?}: unsupported kind {other:?}")),
	};

	Ok(TensorRec { name: name.to_string(), layer, role, shape, kind: kind_rec })
}

fn rot_of(o: &serde_json::Map<String, Value>, key: &str) -> Result<usize, String> {
	o.get(key).and_then(Value::as_u64).map(|n| n as usize).ok_or_else(|| format!("missing {key}"))
}

fn matrix_shape(name: &str, shape: &[usize]) -> Result<(usize, usize), String> {
	let &[n, k] = shape else {
		return Err(format!("tensor {name:?}: shape {shape:?} is not 2-D"));
	};
	if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
		return Err(format!("tensor {name:?}: shape {shape:?} needs multiples of 16"));
	}
	Ok((n, k))
}

fn table_shape(name: &str, shape: &[usize]) -> Result<(usize, usize), String> {
	let &[r, d] = shape else {
		return Err(format!("tensor {name:?}: shape {shape:?} is not 2-D"));
	};
	if r == 0 || d == 0 {
		return Err(format!("tensor {name:?}: shape {shape:?} has a zero dimension"));
	}
	Ok((r, d))
}

fn check_rot(name: &str, rot: usize, dim: usize, key: &str) -> Result<(), String> {
	if rot < 1 || !rot.is_power_of_two() || !dim.is_multiple_of(rot) {
		return Err(format!("tensor {name:?}: {key} {rot} does not divide {dim}"));
	}
	Ok(())
}

fn sign_in_of(
	name: &str, o: &serde_json::Map<String, Value>, rot_in: usize,
) -> Result<Option<String>, String> {
	match o.get("sign_in") {
		Some(Value::String(s)) if !s.is_empty() => {
			if rot_in <= 1 {
				return Err(format!("tensor {name:?}: sign_in set with rot_in {rot_in}"));
			}
			Ok(Some(s.clone()))
		}
		Some(Value::Null) | None => {
			if rot_in > 1 {
				return Err(format!("tensor {name:?}: missing sign_in for rot_in {rot_in}"));
			}
			Ok(None)
		}
		Some(_) => Err(format!("tensor {name:?}: sign_in is not a string")),
	}
}

fn parse_unit(name: &str, o: &serde_json::Map<String, Value>) -> Result<f32, String> {
	// serde_json's float parse is not correctly rounded, so exactness against
	// the parsed f64 would false-refuse valid manifests; the f32 conversion
	// below is what decoders use.
	o.get("unit")
		.and_then(Value::as_f64)
		.filter(|f| f.is_finite() && *f > 0.0)
		.map(|f| f as f32)
		.ok_or_else(|| format!("tensor {name:?}: missing or non-positive unit"))
}

fn check_part_set(
	name: &str, parts: &serde_json::Map<String, Value>, expected: &BTreeSet<&str>,
) -> Result<(), String> {
	let have: BTreeSet<&str> = parts.keys().map(String::as_str).collect();
	if have != *expected {
		return Err(format!("tensor {name:?}: parts {have:?} != expected {expected:?}"));
	}
	Ok(())
}

fn packedrow_words(name: &str, code: CodeType, d: usize) -> Result<usize, String> {
	let (nfull, r) = (d / 256, d % 256);
	let mut words = nfull * code.w;
	if r > 0 {
		let n_steps = r / code.v;
		if !r.is_multiple_of(code.v) || !n_steps.is_multiple_of(4) || n_steps * code.ks_c < code.l {
			return Err(format!(
				"tensor {name:?}: packedrow tail {r} violates the ring rules for {:?}",
				code.name
			));
		}
		let (wc, wf) = codec::ring_word_counts(n_steps, code);
		words += wc + wf;
	}
	Ok(words)
}

#[cfg(test)]
pub(crate) mod tests {
	use super::*;
	use std::io::Write;
	use std::path::PathBuf;

	fn write_shard(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
		let mut header = String::from("{");
		let mut offset = 0u64;
		for (i, (name, dtype, shape, data)) in entries.iter().enumerate() {
			if i > 0 {
				header.push(',');
			}
			let end = offset + data.len() as u64;
			let shape_json = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
			header.push_str(&format!(
				"\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_json}],\"data_offsets\":[{offset},{end}]}}"
			));
			offset = end;
		}
		header.push('}');
		let mut buf = Vec::new();
		buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
		buf.extend_from_slice(header.as_bytes());
		for (_, _, _, data) in entries {
			buf.extend_from_slice(data);
		}
		std::fs::write(path, buf).unwrap();
	}

	fn manifest_with(meta: Value, tensors: Value) -> Value {
		serde_json::json!({
			"format": "FITQ",
			"version": 2,
			"tile_order": "input_major",
			"meta": meta,
			"tensors": tensors,
		})
	}

	fn base_meta() -> Value {
		serde_json::json!({
			"names": {"embedding": "e", "experts": "x", "head": "h", "layers": "l."},
			"partial": null,
			"a8_block_size": 128,
			"shards": [{"file": "model.safetensors", "bytes": 0, "data_offset": 0, "sha256": "00"}],
			"tensor_sha256": {},
			"weights_sha256": "00",
			"signature": "00",
		})
	}

	fn exact_tensor(name: &str, dtype: &str) -> Value {
		serde_json::json!({
			"kind": "exact", "layer": -1, "role": "norm", "shape": [4],
			"dtype": dtype, "shard": 0, "parts": {"data": name}
		})
	}

	/// Writes a one-shard folder whose `meta.shards` descriptor is filled in from
	/// the actual file; signature/weights are left as placeholders so tests that
	/// expect a refusal for an earlier check see that check, not integrity.
	fn write_folder(
		dir: &Path, meta: Value, tensors: Value, entries: &[(&str, &str, &[usize], &[u8])],
	) {
		let shard_path = dir.join("model.safetensors");
		write_shard(&shard_path, entries);
		let bytes = std::fs::metadata(&shard_path).unwrap().len();
		let mut hdr_len = [0u8; 8];
		std::fs::File::open(&shard_path).unwrap().read_exact_at(&mut hdr_len, 0).unwrap();
		let data_offset = 8 + u64::from_le_bytes(hdr_len);
		let mut m = meta;
		m["shards"] = serde_json::json!([{
			"file": "model.safetensors", "bytes": bytes, "data_offset": data_offset,
			"sha256": "0".repeat(64),
		}]);
		let manifest = manifest_with(m, tensors);
		let mut f = std::fs::File::create(dir.join(MANIFEST)).unwrap();
		f.write_all(serde_json::to_string(&manifest).unwrap().as_bytes()).unwrap();
	}

	fn tmp(name: &str) -> PathBuf {
		let dir = std::env::temp_dir().join(format!("fitq_v2_{name}_{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&dir);
		std::fs::create_dir_all(&dir).unwrap();
		dir
	}

	#[test]
	fn refuses_partial_and_bad_a8_and_required_features() {
		let data = [0u8; 4];
		let entries: Vec<(&str, &str, &[usize], &[u8])> = vec![("t", "U8", &[4], &data[..])];
		let tensors = serde_json::json!({"t": exact_tensor("t", "U8")});

		let mut meta = base_meta();
		meta["partial"] = serde_json::json!({"layers": [0]});
		let dir = tmp("partial");
		write_folder(&dir, meta, tensors.clone(), &entries);
		assert!(
			Fitq::open(&dir).err().expect("open should fail").contains("partial"),
			"partial not refused"
		);

		let mut meta = base_meta();
		meta["a8_block_size"] = serde_json::json!(64);
		let dir = tmp("a8");
		write_folder(&dir, meta, tensors.clone(), &entries);
		assert!(
			Fitq::open(&dir).err().expect("open should fail").contains("a8_block_size"),
			"a8 64 not refused"
		);

		let mut meta = base_meta();
		meta["a8_block_size"] = Value::Null;
		let dir = tmp("a8null");
		write_folder(&dir, meta, tensors.clone(), &entries);
		assert!(
			Fitq::open(&dir).err().expect("open should fail").contains("a8_block_size"),
			"a8 null not refused"
		);

		let mut meta = base_meta();
		meta["required_features"] = serde_json::json!(["fp8_kv"]);
		let dir = tmp("feat");
		write_folder(&dir, meta, tensors, &entries);
		assert!(
			Fitq::open(&dir).err().expect("open should fail").contains("required_features"),
			"feature not refused"
		);
	}

	#[test]
	fn opens_upstream_vectors_v2_single_and_sharded() {
		let Some(vec_dir) = crate::testsupport::fixture_dir("FITQ_VECTORS2_DIR") else {
			eprintln!("skipping: set $FITQ_VECTORS2_DIR to the upstream vectors_v2 directory");
			return;
		};
		let exp: Value = serde_json::from_slice(&std::fs::read(vec_dir.join("EXPECTED.json")).unwrap())
			.expect("parse EXPECTED.json");
		for (label, fval) in exp["files"].as_object().unwrap() {
			let fq = Fitq::open(vec_dir.join(label)).unwrap_or_else(|e| panic!("open {label}: {e}"));
			assert_eq!(fq.version, 2, "{label} version");
			assert_eq!(fq.tensors.len(), fval["tensors"].as_object().unwrap().len(), "{label} tensor count");
			assert_eq!(
				fq.meta["weights_sha256"].as_str().unwrap(),
				fval["weights_sha256"].as_str().unwrap(),
				"{label} weights_sha256"
			);
			for (tname, texp) in fval["tensors"].as_object().unwrap() {
				let rec = fq.get(tname).unwrap();
				fq.verify_tensor_sha256(tname).unwrap_or_else(|e| panic!("{label}:{tname} tensor_sha256: {e}"));
				match &rec.kind {
					RecordKind::Signs { .. } => {
						let s = fq.decode_signs(tname).unwrap();
						assert_eq!(
							codec::sha256_hex(&s),
							texp["neg_sha256"].as_str().unwrap(),
							"{label}:{tname} signs"
						);
					}
					RecordKind::Exact { data, .. } => {
						let raw = fq.read_span(*data).unwrap();
						assert_eq!(
							codec::sha256_hex(&raw),
							texp["raw_sha256"].as_str().unwrap(),
							"{label}:{tname} exact"
						);
					}
					RecordKind::Int8Row { .. } => {
						let vals = fq.decode_unrotated_f32(tname).unwrap();
						let mut bytes = Vec::with_capacity(vals.len() * 4);
						for v in &vals {
							bytes.extend_from_slice(&v.to_le_bytes());
						}
						assert_eq!(
							codec::sha256_hex(&bytes),
							texp["values_f32_sha256"].as_str().unwrap(),
							"{label}:{tname} int8row"
						);
					}
					RecordKind::Packed { .. } | RecordKind::Plain8 { .. } => {
						let (rot, orig) = fq.decode_f32(tname).unwrap();
						let f32_bytes = |v: &[f32]| -> Vec<u8> {
							let mut b = Vec::with_capacity(v.len() * 4);
							for x in v {
								b.extend_from_slice(&x.to_le_bytes());
							}
							b
						};
						assert_eq!(
							codec::sha256_hex(&f32_bytes(&rot)),
							texp["rotated_f32_sha256"].as_str().unwrap(),
							"{label}:{tname} rotated"
						);
						assert_eq!(
							codec::sha256_hex(&f32_bytes(&orig)),
							texp["orig_f32_sha256"].as_str().unwrap(),
							"{label}:{tname} orig"
						);
						assert_eq!(fq.decode_unrotated_f32(tname).unwrap(), orig, "{label}:{tname} unrotated");
					}
					RecordKind::PackedRow { .. } => {
						let vals = fq.decode_unrotated_f32(tname).unwrap();
						let mut bytes = Vec::with_capacity(vals.len() * 4);
						for v in &vals {
							bytes.extend_from_slice(&v.to_le_bytes());
						}
						assert_eq!(
							codec::sha256_hex(&bytes),
							texp["values_f32_sha256"].as_str().unwrap(),
							"{label}:{tname} packedrow"
						);
					}
				}
			}
		}
	}

	#[test]
	fn signature_span_ignores_a_nested_signature_object() {
		let sig = "a".repeat(64);
		let text = format!(
			"{{\"meta\":{{\"hout\":{{\"signature\":{{\"builder\":\"fitq.budget.fisher_hout\"}}}}}},\"signature\":\"{sig}\"}}}}"
		);
		let (start, end) = signature_value_span(&text).unwrap();
		assert_eq!(&text[start..end], sig);

		let two = format!("{text}\"signature\":\"{sig}\"");
		assert!(signature_value_span(&two).unwrap_err().contains("more than one"));
	}

	#[test]
	fn opens_manifest_with_a_nested_signature_before_meta_signature() {
		let dir = tmp("nested_sig");
		let mut parts = BTreeMap::new();
		let raw = vec![0u8; 256];
		parts.insert("n".to_string(), ("BF16".to_string(), vec![4, 32], raw));
		let mut tensors = serde_json::Map::new();
		tensors.insert(
			"n".to_string(),
			serde_json::json!({
				"kind": "exact", "layer": -1, "role": "norm", "shape": [4, 32],
				"dtype": "BF16", "shard": 0, "parts": {"data": "n"}
			}),
		);
		write_valid_v2_folder(&dir, &serde_json::Map::new(), tensors, &parts);

		let path = dir.join(MANIFEST);
		let text = std::fs::read_to_string(&path).unwrap();
		let (start, end) = signature_value_span(&text).unwrap();
		let key = text[..start].rfind("\"signature\"").unwrap();
		let mut spliced = String::new();
		spliced.push_str(&text[..key]);
		spliced.push_str("\"hout\":{\"signature\":{\"builder\":\"fitq.budget.fisher_hout\"}},");
		spliced.push_str(&text[key..start]);
		spliced.push_str(&"0".repeat(64));
		spliced.push_str(&text[end..]);
		let (s2, e2) = signature_value_span(&spliced).unwrap();
		let sig = codec::sha256_hex(spliced.as_bytes());
		spliced.replace_range(s2..e2, &sig);
		std::fs::write(&path, spliced).unwrap();
		Fitq::open(&dir).expect("nested signature object must not shadow meta.signature");
	}

	#[test]
	fn refuses_legacy_code_in_v2_record() {
		let tensors = serde_json::json!({"t": {
			"kind": "packedrow", "layer": -1, "role": "table", "shape": [1, 32],
			"code": "t4", "effort": "1x", "unit": 0.12, "shard": 0,
			"parts": {"scale": "t.scales", "streams": "t.streams"}
		}});
		let dir = tmp("legacy_code");
		write_folder(&dir, base_meta(), tensors, &[]);
		let err = Fitq::open(&dir).err().expect("open should fail");
		assert!(err.contains("illegal code"), "legacy code not refused: {err}");
	}

	/// Build a spec-valid, integrity-checked single-shard FITQ 2.0 folder for tests across modules.
	/// `parts` maps safetensors entry name -> `(dtype, shape, raw_bytes)`.
	pub(crate) fn write_valid_v2_folder(
		dir: &Path, extra_meta: &serde_json::Map<String, Value>, tensors: serde_json::Map<String, Value>,
		parts: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
	) {
		std::fs::create_dir_all(dir).unwrap();
		// Lay out every entry on a 256-byte boundary inside the data section, with a 256-byte
		// header and 16 KiB total shard size per FORMAT.md §7.
		let mut st_entries: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
		let mut data_off: usize = 0;
		let mut pad_idx: usize = 0;
		for (name, (dtype, shape, raw)) in parts {
			let rem = data_off % 256;
			if rem != 0 {
				let need = 256 - rem;
				st_entries.push((format!("__fitq_pad_{pad_idx}"), "U8".into(), vec![need], vec![0u8; need]));
				pad_idx += 1;
				data_off += need;
			}
			st_entries.push((name.clone(), dtype.clone(), shape.clone(), raw.clone()));
			data_off += raw.len();
		}

		let build_header = |entries: &[(String, String, Vec<usize>, Vec<u8>)]| -> String {
			let mut h = String::from(
				"{\"__metadata__\":{\"format\":\"fitq\",\"manifest\":\"fitq_manifest.json\",\"tile_order\":\"input_major\",\"version\":\"2.0\"}",
			);
			let mut off: u64 = 0;
			for (name, dtype, shape, data) in entries {
				let end = off + data.len() as u64;
				let shape_json = shape.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
				h.push_str(&format!(
					",\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_json}],\"data_offsets\":[{off},{end}]}}"
				));
				off = end;
			}
			h.push('}');
			let total = 8 + h.len();
			let pad = (256 - total % 256) % 256;
			for _ in 0..pad {
				h.push(' ');
			}
			h
		};

		let mut header = build_header(&st_entries);
		let mut data_offset = 8 + header.len();
		let total_no_tail = data_offset + data_off;
		let tail_rem = total_no_tail % 16384;
		if tail_rem != 0 {
			let mut tail_need = 16384 - tail_rem;
			st_entries.push(("__fitq_shard_pad".into(), "U8".into(), vec![tail_need], vec![0u8; tail_need]));
			header = build_header(&st_entries);
			data_offset = 8 + header.len();
			let new_total = data_offset + data_off + tail_need;
			if !new_total.is_multiple_of(16384) {
				let extra = 16384 - (new_total % 16384);
				tail_need += extra;
				let last = st_entries.last_mut().unwrap();
				last.2 = vec![tail_need];
				last.3 = vec![0u8; tail_need];
				header = build_header(&st_entries);
				data_offset = 8 + header.len();
				assert!((data_offset + data_off + tail_need).is_multiple_of(16384));
			}
		}

		let mut shard_bytes = Vec::with_capacity(data_offset + data_off);
		shard_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
		shard_bytes.extend_from_slice(header.as_bytes());
		for (_, _, _, raw) in &st_entries {
			shard_bytes.extend_from_slice(raw);
		}
		let shard_path = dir.join("model.safetensors");
		std::fs::write(&shard_path, &shard_bytes).unwrap();
		let shard_sha = codec::sha256_hex(&shard_bytes);

		// Compute per-tensor sha256 over parts concatenated in sorted part-name order.
		let mut tensor_sha = serde_json::Map::new();
		let mut logical = BTreeMap::new();
		for (tname, rec) in &tensors {
			let obj = rec.as_object().unwrap();
			let pmap = obj.get("parts").and_then(Value::as_object).unwrap();
			let mut sorted_keys: Vec<&String> = pmap.keys().collect();
			sorted_keys.sort();
			let mut cat = Vec::new();
			for k in sorted_keys {
				let st_name = pmap[k].as_str().unwrap();
				cat.extend_from_slice(&parts[st_name].2);
			}
			tensor_sha.insert(tname.clone(), Value::String(codec::sha256_hex(&cat)));

			let mut ent = BTreeMap::new();
			for (k, v) in obj {
				if k == "parts" || k == "shard" {
					continue;
				}
				if k == "unit" {
					let f = v.as_f64().unwrap() as f32;
					ent.insert(k.clone(), Value::String(format!("{:08x}", f.to_bits())));
				} else {
					ent.insert(k.clone(), v.clone());
				}
			}
			logical.insert(tname.clone(), Value::Object(ent.into_iter().collect()));
		}
		let mut preimage = BTreeMap::new();
		preimage.insert("tensor_sha256".into(), Value::Object(tensor_sha.clone()));
		preimage.insert("tensors".into(), Value::Object(logical.into_iter().collect()));
		let weights_sha = codec::sha256_hex(
			canonical_json(&Value::Object(preimage.into_iter().collect())).unwrap().as_bytes(),
		);

		let mut meta = serde_json::Map::new();
		meta.insert(
			"names".into(),
			serde_json::json!({"embedding": "model.embed_tokens.weight", "experts": "mlp.experts", "head": "lm_head.weight", "layers": "model.layers."}),
		);
		meta.insert("partial".into(), Value::Null);
		meta.insert("a8_block_size".into(), serde_json::json!(128));
		meta.insert(
			"shards".into(),
			serde_json::json!([{
				"file": "model.safetensors",
				"bytes": shard_bytes.len(),
				"data_offset": data_offset,
				"sha256": shard_sha,
			}]),
		);
		meta.insert("tensor_sha256".into(), Value::Object(tensor_sha));
		meta.insert("weights_sha256".into(), Value::String(weights_sha));
		meta.insert("signature".into(), Value::String("0".repeat(64)));
		for (k, v) in extra_meta {
			meta.insert(k.clone(), v.clone());
		}

		let manifest = manifest_with(Value::Object(meta), Value::Object(tensors));
		let mut text = serde_json::to_string(&manifest).unwrap();
		let (start, end) = signature_value_span(&text).unwrap();
		let sig = codec::sha256_hex(text.as_bytes());
		text.replace_range(start..end, &sig);
		std::fs::write(dir.join(MANIFEST), text.as_bytes()).unwrap();
	}

	#[test]
	fn decodes_upstream_vectors_v2_e2e_256x512_against_expected_json() {
		let Some(vec_dir) = std::env::var_os("FITQ_VECTORS2_DIR").map(PathBuf::from) else {
			eprintln!("skipping: set $FITQ_VECTORS2_DIR to the upstream vectors_v2 directory");
			return;
		};
		let e2e_dir = vec_dir.join("e2e_256x512");
		let exp: Value =
			serde_json::from_slice(&std::fs::read(e2e_dir.join("e2e_expected.json")).unwrap()).unwrap();
		assert_eq!(exp["format"].as_str(), Some("fitq-e2e-golden/1"));

		let fq = Fitq::open(&e2e_dir).expect("open vectors_v2/e2e_256x512");
		assert_eq!(fq.meta["weights_sha256"].as_str(), exp["weights_sha256"].as_str());

		let npz_path = e2e_dir.join(exp["reference_npz"].as_str().unwrap());
		assert_eq!(
			codec::sha256_hex(&std::fs::read(&npz_path).unwrap()),
			exp["reference_npz_sha256"].as_str().unwrap()
		);

		let n = exp["shape"][0].as_u64().unwrap() as usize;
		let k = exp["shape"][1].as_u64().unwrap() as usize;
		let m = exp["batch"].as_u64().unwrap() as usize;
		let rot_in = exp["rot_in"].as_u64().unwrap() as usize;
		let rot_out = exp["rot_out"].as_u64().unwrap() as usize;
		let a8_b = exp["a8_block_size"].as_u64().unwrap() as usize;
		let n_blk = k / a8_b;

		// Read raw little-endian f32 `X` from the compressed .npz without adding a zip crate.
		let py = std::process::Command::new("python3")
			.args([
				"-c",
				"import sys, zipfile, io, struct; z=zipfile.ZipFile(sys.argv[1]); b=z.read('X.npy'); \
				 maj=b[6]; hl=struct.unpack('<H', b[8:10])[0] if maj==1 else struct.unpack('<I', b[8:12])[0]; \
				 off=(10 if maj==1 else 12)+hl; sys.stdout.buffer.write(b[off:])",
			])
			.arg(&npz_path)
			.output()
			.expect("run python3 to read X.npy");
		assert!(py.status.success(), "python3 failed: {}", String::from_utf8_lossy(&py.stderr));
		assert_eq!(py.stdout.len(), m * k * 4);
		let x: Vec<f32> = py.stdout.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();

		let fwht_f64 = |vals: &mut [f64], b: usize| {
			let inv = 1.0 / (b as f64).sqrt();
			for seg in vals.chunks_exact_mut(b) {
				let mut h = 1usize;
				while h < b {
					for base in (0..b).step_by(h * 2) {
						for j in 0..h {
							let a = seg[base + j];
							let c = seg[base + j + h];
							seg[base + j] = a + c;
							seg[base + j + h] = a - c;
						}
					}
					h <<= 1;
				}
				for v in seg.iter_mut() {
					*v *= inv;
				}
			}
		};

		let sig_in = fq.decode_signs(exp["sign_in"].as_str().unwrap()).unwrap();
		let mut x_rot = vec![0.0f32; m * k];
		for mi in 0..m {
			let mut row: Vec<f64> =
				(0..k).map(|ki| x[mi * k + ki] as f64 * if sig_in[ki] != 0 { -1.0 } else { 1.0 }).collect();
			fwht_f64(&mut row, rot_in);
			for ki in 0..k {
				x_rot[mi * k + ki] = row[ki] as f32;
			}
		}

		// Normative block-128 A8 quantization (FORMAT.md §4).
		let mut x_q = vec![0i8; m * k];
		let mut x_scale = vec![0.0f32; m * n_blk];
		let mut x_block_sum = vec![0i32; m * n_blk];
		for mi in 0..m {
			for bj in 0..n_blk {
				let base = mi * k + bj * a8_b;
				let mut amax = 1e-8f32;
				for i in 0..a8_b {
					amax = amax.max(x_rot[base + i].abs());
				}
				let s_inv = 127.0f32 / amax;
				let mut bsum = 0i32;
				for i in 0..a8_b {
					let q = (x_rot[base + i] * s_inv).round_ties_even().clamp(-127.0, 127.0) as i8;
					x_q[base + i] = q;
					bsum += q as i32;
				}
				x_scale[mi * n_blk + bj] = amax / 127.0f32;
				x_block_sum[mi * n_blk + bj] = bsum;
			}
		}

		let codes = exp["codes"].as_object().unwrap();
		assert_eq!(codes.len(), 15);
		for (code_name, cexp) in codes {
			let tname = cexp["tensor"].as_str().unwrap();
			fq.verify_tensor_sha256(tname).unwrap();
			let rec = fq.get(tname).unwrap();
			let RecordKind::Packed { code, unit, s_row, streams, out_signs, .. } = &rec.kind else {
				panic!("{tname}: expected packed");
			};
			let raw_st = fq.read_span(*streams).unwrap();
			let words: Vec<u32> = raw_st.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
			let mut q_u8 = vec![0u8; n * k];
			let n_tr = n / 16;
			let n_tc = k / 16;
			let mut tile = [0u8; 256];
			for tc in 0..n_tc {
				for tr in 0..n_tr {
					let off = (tc * n_tr + tr) * code.w;
					codec::decode_ring_into(&words[off..off + code.w], 256, *code, &mut tile);
					for r in 0..16 {
						q_u8[(tr * 16 + r) * k + tc * 16..(tr * 16 + r) * k + tc * 16 + 16]
							.copy_from_slice(&tile[r * 16..r * 16 + 16]);
					}
				}
			}

			let mut dot_u8 = vec![0i32; m * n * n_blk];
			for mi in 0..m {
				for ni in 0..n {
					for bj in 0..n_blk {
						let mut acc = 0i32;
						for i in 0..a8_b {
							acc += x_q[mi * k + bj * a8_b + i] as i32 * q_u8[ni * k + bj * a8_b + i] as i32;
						}
						dot_u8[(mi * n + ni) * n_blk + bj] = acc;
						if cexp["signed_i8_xor"].as_bool().unwrap() {
							let mut acc_s8 = 0i32;
							for i in 0..a8_b {
								let qs = (q_u8[ni * k + bj * a8_b + i] ^ 0x80) as i8 as i32;
								acc_s8 += x_q[mi * k + bj * a8_b + i] as i32 * qs;
							}
							assert_eq!(acc_s8, acc - 128 * x_block_sum[mi * n_blk + bj], "{code_name} s8 xor");
						}
					}
				}
			}
			let dot_bytes: Vec<u8> = dot_u8.iter().flat_map(|v| v.to_le_bytes()).collect();
			assert_eq!(
				codec::sha256_hex(&dot_bytes),
				cexp["dot_u8_sha256"].as_str().unwrap(),
				"{code_name}: dot_u8_sha256"
			);

			let sr_raw = fq.read_span(*s_row).unwrap();
			let sr: Vec<f32> = sr_raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
			let os_raw = fq.read_span(out_signs.unwrap()).unwrap();
			let os_words: Vec<u32> =
				os_raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
			let s_out: Vec<f64> =
				(0..n).map(|i| if (os_words[i >> 5] >> (i & 31)) & 1 != 0 { -1.0 } else { 1.0 }).collect();

			let mut y_a8 = vec![0.0f32; m * n];
			for mi in 0..m {
				let weighted_sum_a: f64 = (0..n_blk)
					.map(|bj| x_block_sum[mi * n_blk + bj] as f64 * x_scale[mi * n_blk + bj] as f64)
					.sum();
				let mut y_rot = vec![0.0f64; n];
				for ni in 0..n {
					let weighted_acc: f64 = (0..n_blk)
						.map(|bj| dot_u8[(mi * n + ni) * n_blk + bj] as f64 * x_scale[mi * n_blk + bj] as f64)
						.sum();
					let yr = (sr[ni] as f64
						* (*unit as f64)
						* (weighted_acc - (code.centre() as f64) * weighted_sum_a)) as f32;
					y_rot[ni] = yr as f64;
				}
				fwht_f64(&mut y_rot, rot_out);
				for ni in 0..n {
					y_a8[mi * n + ni] = (y_rot[ni] * s_out[ni]) as f32;
				}
			}
			let y_a8_bytes: Vec<u8> = y_a8.iter().flat_map(|v| v.to_le_bytes()).collect();
			assert_eq!(
				codec::sha256_hex(&y_a8_bytes),
				cexp["y_a8_sha256"].as_str().unwrap(),
				"{code_name}: y_a8_sha256"
			);

			let (_, w_orig) = fq.decode_f32(tname).unwrap();
			let mut y_fp32 = vec![0.0f32; m * n];
			for mi in 0..m {
				for ni in 0..n {
					let mut acc = 0.0f64;
					for ki in 0..k {
						acc += x[mi * k + ki] as f64 * w_orig[ni * k + ki] as f64;
					}
					y_fp32[mi * n + ni] = acc as f32;
				}
			}
			let y_fp32_bytes: Vec<u8> = y_fp32.iter().flat_map(|v| v.to_le_bytes()).collect();
			assert_eq!(
				codec::sha256_hex(&y_fp32_bytes),
				cexp["y_fp32_sha256"].as_str().unwrap(),
				"{code_name}: y_fp32_sha256"
			);
		}
	}
}

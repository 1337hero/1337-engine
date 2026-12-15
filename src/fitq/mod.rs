//! FITQ v1 container reader (`FORMAT.md` §§3–5).
//!
//! Opens either a `.fitq` file or a model directory holding a single `*.fitq` plus
//! companion config/tokenizer files. Tensor parts are read via `pread` on demand so
//! multi-tens-of-gigabyte checkpoints stream straight to GPU without pinning page cache.

pub mod codec;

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

pub struct Fitq {
    pub path: PathBuf,
    pub folder: PathBuf,
    file: File,
    pub file_len: u64,
    pub payload_offset: u64,
    pub meta: Value,
    pub tensors: BTreeMap<String, TensorRec>,
}

impl Fitq {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let (folder, file_path) = if p.is_dir() {
            let mut fitqs: Vec<PathBuf> = fs::read_dir(p)
                .map_err(|e| format!("read_dir {}: {e}", p.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|ep| {
                    ep.is_file() && ep.extension().and_then(|s| s.to_str()) == Some("fitq")
                })
                .collect();
            fitqs.sort();
            match fitqs.len() {
                1 => (p.to_path_buf(), fitqs.remove(0)),
                0 => return Err(format!("no .fitq file in {}", p.display())),
                _ => return Err(format!("multiple .fitq files in {}", p.display())),
            }
        } else {
            let folder = p
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (folder, p.to_path_buf())
        };

        let file =
            File::open(&file_path).map_err(|e| format!("open {}: {e}", file_path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", file_path.display()))?
            .len();
        if file_len < 64 {
            return Err(format!(
                "{}: file shorter than 64 bytes",
                file_path.display()
            ));
        }
        let mut pre = [0u8; 16];
        file.read_exact_at(&mut pre, 0)
            .map_err(|e| format!("read prefix: {e}"))?;
        if &pre[..4] != FITQ_MAGIC {
            return Err(format!("bad FITQ magic {:?}", &pre[..4]));
        }
        let cver = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]);
        if cver != 1 {
            return Err(format!("unsupported FITQ container version {cver}"));
        }
        let h_len = u64::from_le_bytes(pre[8..16].try_into().unwrap());
        let payload_offset = 16u64
            .checked_add(h_len)
            .ok_or_else(|| "header length overflow".to_string())?;
        if payload_offset % 64 != 0 || payload_offset > file_len {
            return Err(format!(
                "invalid header boundary {payload_offset} (file_len={file_len})"
            ));
        }

        let mut raw_hdr = vec![0u8; h_len as usize];
        file.read_exact_at(&mut raw_hdr, 16)
            .map_err(|e| format!("read header: {e}"))?;
        let trimmed_len = raw_hdr
            .iter()
            .rposition(|&b| b != b' ')
            .map_or(0, |i| i + 1);
        if (16 + trimmed_len).div_ceil(64) * 64 != payload_offset as usize {
            return Err("non-minimal header space padding".to_string());
        }
        let hdr: Value = serde_json::from_slice(&raw_hdr[..trimmed_len])
            .map_err(|e| format!("header JSON: {e}"))?;
        let obj = hdr.as_object().ok_or("header is not a JSON object")?;
        if obj.get("format").and_then(Value::as_str) != Some("FITQ")
            || obj.get("version").and_then(Value::as_u64) != Some(1)
        {
            return Err("unexpected FITQ format/version in header".to_string());
        }
        let meta = obj.get("meta").cloned().ok_or("missing meta")?;
        let raw_tensors = obj
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or("missing tensors object")?;

        let payload_len = file_len - payload_offset;
        let mut tensors = BTreeMap::new();
        for (name, v) in raw_tensors {
            let rec = parse_record(name, v, payload_len)?;
            tensors.insert(name.clone(), rec);
        }

        Ok(Self {
            path: file_path,
            folder,
            file,
            file_len,
            payload_offset,
            meta,
            tensors,
        })
    }

    pub fn get(&self, name: &str) -> Result<&TensorRec, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing FITQ tensor {name:?}"))
    }

    pub fn read_span(&self, span: Span) -> io::Result<Vec<u8>> {
        let mut buf = vec![0u8; span.len];
        self.read_span_into(span, &mut buf)?;
        Ok(buf)
    }

    pub fn read_span_into(&self, span: Span, dst: &mut [u8]) -> io::Result<()> {
        assert_eq!(dst.len(), span.len);
        self.file
            .read_exact_at(dst, self.payload_offset + span.offset)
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

    /// An exact `I64` tensor as shipped.
    pub fn decode_i64(&self, name: &str) -> Result<Vec<i64>, String> {
        let rec = self.get(name)?;
        let RecordKind::Exact { dtype, data } = &rec.kind else {
            return Err(format!("{name}: expected exact"));
        };
        if dtype != "I64" {
            return Err(format!("{name}: expected I64, got {dtype}"));
        }
        let raw = self.read_span(*data).map_err(|e| format!("{name}: {e}"))?;
        if !raw.len().is_multiple_of(8) {
            return Err(format!(
                "{name}: byte length {} not a multiple of 8",
                raw.len()
            ));
        }
        Ok(raw
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().expect("8-byte chunk")))
            .collect())
    }

    /// Reference CPU decode of selected rows of an `int8row` / `packedrow` table, equal to
    /// indexing the fully decoded table. Reads only the selected rows; repeats are allowed.
    pub fn decode_table_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<f32>, String> {
        let rec = self.get(name)?;
        let &[n_rows, d] = rec.shape.as_slice() else {
            return Err(format!("{name}: table shape {:?} is not 2-D", rec.shape));
        };
        if let Some(&bad) = rows.iter().find(|&&r| r >= n_rows) {
            return Err(format!("{name}: row {bad} out of range [0, {n_rows})"));
        }
        let row_span = |part: Span, r: usize, len: usize| -> Result<Span, String> {
            let start = r * len;
            if start + len > part.len {
                return Err(format!(
                    "{name}: row {r} runs past its {}-byte part",
                    part.len
                ));
            }
            Ok(Span {
                offset: part.offset + start as u64,
                len,
            })
        };
        let row_scale = |scale: Span, r: usize| -> Result<f32, String> {
            let raw = self
                .read_span(row_span(scale, r, 2)?)
                .map_err(|e| format!("{name}: {e}"))?;
            Ok(codec::f16_bits_to_f32(u16::from_le_bytes([raw[0], raw[1]])))
        };
        let mut out = Vec::with_capacity(rows.len() * d);
        match &rec.kind {
            RecordKind::Int8Row { scale, u8_part } => {
                for &r in rows {
                    let s = row_scale(*scale, r)?;
                    let q = self
                        .read_span(row_span(*u8_part, r, d)?)
                        .map_err(|e| format!("{name}: {e}"))?;
                    out.extend(q.iter().map(|&v| s * (v as f32 - 128.0)));
                }
            }
            RecordKind::PackedRow {
                code,
                unit,
                scale,
                streams,
            } => {
                let row_bytes = 4 * code.row_words(d);
                let centre = code.centre();
                for &r in rows {
                    let s = row_scale(*scale, r)?;
                    let raw = self
                        .read_span(row_span(*streams, r, row_bytes)?)
                        .map_err(|e| format!("{name}: {e}"))?;
                    let q = codec::decode_packed_rows_q(&raw, 1, d, *code);
                    out.extend(q.iter().map(|&v| ((v as f32 - centre) * *unit) * s));
                }
            }
            _ => return Err(format!("{name:?} is not an int8row / packedrow table")),
        }
        Ok(out)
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
                let v: Vec<f32> = codec::unpack_signs(&raw, *n)
                    .into_iter()
                    .map(|s| if s != 0 { -1.0 } else { 1.0 })
                    .collect();
                Ok((v.clone(), v))
            }
            RecordKind::Int8Row { scale, u8_part } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let sc =
                    codec::f16_slice_to_f32(&self.read_span(*scale).map_err(|e| e.to_string())?);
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
            RecordKind::PackedRow {
                code,
                unit,
                scale,
                streams,
            } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let sc =
                    codec::f16_slice_to_f32(&self.read_span(*scale).map_err(|e| e.to_string())?);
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
            RecordKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
                s_row,
                u8_part,
                out_signs,
            } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let sr =
                    codec::f16_slice_to_f32(&self.read_span(*s_row).map_err(|e| e.to_string())?);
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
                    Some(sp) => Some(codec::unpack_signs(
                        &self.read_span(*sp).map_err(|e| e.to_string())?,
                        rows,
                    )),
                    None => None,
                };
                let orig = codec::unrotate_matrix(
                    &rot,
                    rows,
                    cols,
                    si.as_deref(),
                    *rot_in,
                    so.as_deref(),
                    *rot_out,
                );
                Ok((rot, orig))
            }
            RecordKind::Packed {
                code,
                unit,
                rot_in,
                rot_out,
                sign_in,
                s_row,
                streams,
                out_signs,
            } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let sr =
                    codec::f16_slice_to_f32(&self.read_span(*s_row).map_err(|e| e.to_string())?);
                let raw = self.read_span(*streams).map_err(|e| e.to_string())?;
                let q = codec::decode_packed_matrix_q(&raw, rows, cols, *code);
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
                    Some(sp) => Some(codec::unpack_signs(
                        &self.read_span(*sp).map_err(|e| e.to_string())?,
                        rows,
                    )),
                    None => None,
                };
                let orig = codec::unrotate_matrix(
                    &rot,
                    rows,
                    cols,
                    si.as_deref(),
                    *rot_in,
                    so.as_deref(),
                    *rot_out,
                );
                Ok((rot, orig))
            }
        }
    }
}

fn parse_span(
    parts: &serde_json::Map<String, Value>,
    key: &str,
    payload_len: u64,
) -> Result<Span, String> {
    let arr = parts
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing part {key:?}"))?;
    if arr.len() != 2 {
        return Err(format!("part {key:?} must be [offset, nbytes]"));
    }
    let offset = arr[0]
        .as_u64()
        .ok_or_else(|| format!("bad offset in {key:?}"))?;
    let len_u64 = arr[1]
        .as_u64()
        .ok_or_else(|| format!("bad len in {key:?}"))?;
    if offset % 64 != 0 || offset.checked_add(len_u64).is_none_or(|e| e > payload_len) {
        return Err(format!(
            "part {key:?} span [{offset}, {len_u64}] out of bounds"
        ));
    }
    Ok(Span {
        offset,
        len: len_u64 as usize,
    })
}

fn parse_record(name: &str, v: &Value, payload_len: u64) -> Result<TensorRec, String> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("tensor {name:?}: not an object"))?;
    let kind_str = o
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("tensor {name:?}: missing kind"))?;
    let layer = o
        .get("layer")
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("tensor {name:?}: missing layer"))?;
    let role = o
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("tensor {name:?}: missing role"))?
        .to_string();
    let shape: Vec<usize> = o
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| format!("tensor {name:?}: missing shape"))?
        .iter()
        .map(|x| x.as_u64().map(|n| n as usize))
        .collect::<Option<_>>()
        .ok_or_else(|| format!("tensor {name:?}: bad shape"))?;
    let parts = o
        .get("parts")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("tensor {name:?}: missing parts"))?;

    let kind = match kind_str {
        "packed" => {
            let code_s = o
                .get("code")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tensor {name:?}: missing code"))?;
            let code = CodeType::from_str(code_s)
                .ok_or_else(|| format!("tensor {name:?}: unknown code {code_s:?}"))?;
            let unit = o
                .get("unit")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("tensor {name:?}: missing unit"))?
                as f32;
            let rot_in = o.get("rot_in").and_then(Value::as_u64).unwrap_or(1) as usize;
            let rot_out = o.get("rot_out").and_then(Value::as_u64).unwrap_or(1) as usize;
            let sign_in = o.get("sign_in").and_then(Value::as_str).map(String::from);
            let out_signs = if rot_out > 1 {
                Some(parse_span(parts, "out_signs", payload_len)?)
            } else {
                None
            };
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
            let out_signs = if rot_out > 1 {
                Some(parse_span(parts, "out_signs", payload_len)?)
            } else {
                None
            };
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
            let code_s = o
                .get("code")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tensor {name:?}: missing code"))?;
            let code = CodeType::from_str(code_s)
                .ok_or_else(|| format!("tensor {name:?}: unknown code {code_s:?}"))?;
            let unit = o
                .get("unit")
                .and_then(Value::as_f64)
                .ok_or_else(|| format!("tensor {name:?}: missing unit"))?
                as f32;
            RecordKind::PackedRow {
                code,
                unit,
                scale: parse_span(parts, "scale", payload_len)?,
                streams: parse_span(parts, "streams", payload_len)?,
            }
        }
        "exact" => RecordKind::Exact {
            dtype: o
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tensor {name:?}: missing dtype"))?
                .to_string(),
            data: parse_span(parts, "data", payload_len)?,
        },
        "signs" => RecordKind::Signs {
            n: o.get("n").and_then(Value::as_u64).unwrap_or(0) as usize,
            block: o.get("block").and_then(Value::as_u64).unwrap_or(1) as usize,
            bits: parse_span(parts, "bits", payload_len)?,
        },
        other => return Err(format!("tensor {name:?}: unsupported kind {other:?}")),
    };

    Ok(TensorRec {
        name: name.to_string(),
        layer,
        role,
        shape,
        kind,
    })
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
        for (r, (gr, er)) in got
            .chunks_exact(cols)
            .zip(exp_bytes.chunks_exact(cols * 4))
            .enumerate()
        {
            let mut max_d = 0.0f64;
            let mut max_m = 0.0f64;
            for (&g, eb) in gr.iter().zip(er.chunks_exact(4)) {
                let e = f32::from_le_bytes([eb[0], eb[1], eb[2], eb[3]]) as f64;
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
        let vec_dir = Path::new("/home/mikekey/Experiments/fitq/vectors");
        let exp_path = vec_dir.join("EXPECTED.json");
        if !exp_path.exists() {
            return;
        }
        let exp: Value =
            serde_json::from_slice(&fs::read(&exp_path).unwrap()).expect("parse EXPECTED.json");
        let files = exp["files"].as_object().unwrap();
        let mut checked = 0usize;
        for (fname, fval) in files {
            let fq =
                Fitq::open(vec_dir.join(fname)).unwrap_or_else(|e| panic!("open {fname}: {e}"));
            assert_eq!(fq.file_len, fval["bytes"].as_u64().unwrap());
            for (tname, texp) in fval["tensors"].as_object().unwrap() {
                let rec = fq.get(tname).unwrap();
                match &rec.kind {
                    RecordKind::Packed { .. } | RecordKind::Plain8 { .. } => {
                        let (rot, orig) = fq.decode_f32(tname).unwrap();
                        assert_eq!(
                            sha256_hex(&f32_bytes(&rot)),
                            texp["rotated_f32_sha256"].as_str().unwrap(),
                            "{fname}:{tname} rotated sha256"
                        );
                        if sha256_hex(&f32_bytes(&orig))
                            != texp["orig_f32_sha256"].as_str().unwrap()
                        {
                            let exp_b = b64_decode(texp["orig_f32_b64"].as_str().unwrap());
                            let cols = *rec.shape.last().unwrap();
                            assert_rowwise_ok(&orig, &exp_b, cols, &format!("{fname}:{tname}"));
                        }
                    }
                    RecordKind::Int8Row { .. } | RecordKind::PackedRow { .. } => {
                        let (vals, _) = fq.decode_f32(tname).unwrap();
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
        let trunk = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        if trunk.exists() {
            let fq = Fitq::open(trunk).expect("open trunk folder");
            assert_eq!(fq.tensors.len(), 32357);
        }
        let draft = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-DFlash2-FITQ-t6");
        if draft.exists() {
            let fq = Fitq::open(draft).expect("open drafter folder");
            assert_eq!(fq.tensors.len(), 117);
        }
    }

    #[test]
    fn gpu_fitq_kernels_match_cpu_reference_and_bench() {
        use crate::hip::{self, DevBuf};
        use std::time::Instant;

        let trunk = Path::new("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ");
        if !trunk.exists() {
            return;
        }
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
                hip::upload_raw(
                    d_x.ptr() as *mut u8,
                    x_host.as_ptr() as *const u8,
                    x_host.len() * 4,
                    stream,
                );
            }

            match &rec.kind {
                RecordKind::Plain8 {
                    rot_in,
                    rot_out,
                    sign_in,
                    s_row,
                    u8_part,
                    out_signs,
                } => {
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
                        hip::upload_raw(
                            d_sin.ptr() as *mut u8,
                            sbytes.as_ptr(),
                            sbytes.len(),
                            stream,
                        );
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
                        hip::fk_had_out128(
                            stream,
                            d_y.ptr(),
                            d_os.ptr(),
                            rows as i32,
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
                RecordKind::Packed {
                    code,
                    unit,
                    rot_in,
                    rot_out,
                    sign_in,
                    s_row,
                    streams,
                    out_signs,
                } => {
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
                        hip::upload_raw(
                            d_sin.ptr() as *mut u8,
                            sbytes.as_ptr(),
                            sbytes.len(),
                            stream,
                        );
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
                        hip::fk_had_out128(
                            stream,
                            d_y.ptr(),
                            d_os.ptr(),
                            rows as i32,
                            b as i32,
                            rows as i32,
                        );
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
            if let RecordKind::Packed {
                code,
                unit,
                s_row,
                streams,
                ..
            } = &rec.kind
            {
                word_offs[e] = (all_st.len() / 4) as i64;
                is_t6_vec[e] = u8::from(code.name == codec::CodeName::T6);
                exp_bytes[e] = streams.len + s_row.len;
                units[e] = *unit;
                let prev = all_st.len();
                all_st.resize(prev + streams.len, 0);
                fq.read_span_into(*streams, &mut all_st[prev..]).unwrap();
                fq.read_span_into(*s_row, &mut all_sr[e * rows * 2..(e + 1) * rows * 2])
                    .unwrap();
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
            hip::upload_raw(
                d_wo.ptr() as *mut u8,
                word_offs.as_ptr() as *const u8,
                256 * 8,
                stream,
            );
            hip::upload_raw(d_t6.ptr(), is_t6_vec.as_ptr(), 256, stream);
            hip::upload_raw(d_sr.ptr() as *mut u8, all_sr.as_ptr(), all_sr.len(), stream);
            hip::upload_raw(
                d_u.ptr() as *mut u8,
                units.as_ptr() as *const u8,
                256 * 4,
                stream,
            );
            hip::upload_raw(
                d_ti.ptr() as *mut u8,
                tok_idx.as_ptr() as *const u8,
                n_pairs * 4,
                stream,
            );
            hip::upload_raw(
                d_ei.ptr() as *mut u8,
                exp_ids.as_ptr() as *const u8,
                n_pairs * 4,
                stream,
            );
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
}

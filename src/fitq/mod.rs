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
                .filter(|ep| ep.is_file() && ep.extension().and_then(|s| s.to_str()) == Some("fitq"))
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

        let file = File::open(&file_path).map_err(|e| format!("open {}: {e}", file_path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", file_path.display()))?
            .len();
        if file_len < 64 {
            return Err(format!("{}: file shorter than 64 bytes", file_path.display()));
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
            RecordKind::PackedRow {
                code,
                unit,
                scale,
                streams,
            } => {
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
            RecordKind::Plain8 {
                rot_in,
                rot_out,
                sign_in,
                s_row,
                u8_part,
                out_signs,
            } => {
                let (rows, cols) = (rec.shape[0], rec.shape[1]);
                let sr = codec::f16_slice_to_f32(&self.read_span(*s_row).map_err(|e| e.to_string())?);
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
                let sr = codec::f16_slice_to_f32(&self.read_span(*s_row).map_err(|e| e.to_string())?);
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

fn parse_span(parts: &serde_json::Map<String, Value>, key: &str, payload_len: u64) -> Result<Span, String> {
    let arr = parts
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing part {key:?}"))?;
    if arr.len() != 2 {
        return Err(format!("part {key:?} must be [offset, nbytes]"));
    }
    let offset = arr[0].as_u64().ok_or_else(|| format!("bad offset in {key:?}"))?;
    let len_u64 = arr[1].as_u64().ok_or_else(|| format!("bad len in {key:?}"))?;
    if offset % 64 != 0 || offset.checked_add(len_u64).is_none_or(|e| e > payload_len) {
        return Err(format!("part {key:?} span [{offset}, {len_u64}] out of bounds"));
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
                .ok_or_else(|| format!("tensor {name:?}: missing unit"))? as f32;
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
                .ok_or_else(|| format!("tensor {name:?}: missing unit"))? as f32;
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
            let fq = Fitq::open(vec_dir.join(fname)).unwrap_or_else(|e| panic!("open {fname}: {e}"));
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
}

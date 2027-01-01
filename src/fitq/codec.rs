//! FITQ v1 codec and reference unrotation (`FORMAT.md` §§5–7).
//!
//! GPU inference consumes `{streams, u8, s_row, sign_in, out_signs}` directly in the rotated
//! basis; this module provides container-level validation, exact/table decoding, and CPU
//! reference decoding verified against the official `fitq-golden/1` conformance vectors.

pub(crate) fn bf16_bits_to_f32(bits: u16) -> f32 {
	f32::from_bits((bits as u32) << 16)
}

pub(crate) fn f32_to_bf16_bits(v: f32) -> u16 {
	(v.to_bits() >> 16) as u16
}

fn round_shift(v: u32, shift: u32) -> u32 {
	let q = v >> shift;
	let rem = v & ((1 << shift) - 1);
	let half = 1 << (shift - 1);
	if rem > half || (rem == half && q & 1 == 1) { q + 1 } else { q }
}

/// Convert IEEE 754 binary32 to binary16 using round-to-nearest-even.
pub(crate) fn f32_to_f16_rne_bits(x: f32) -> u16 {
	let b = x.to_bits();
	let sign = ((b >> 16) & 0x8000) as u16;
	let exp = ((b >> 23) & 0xff) as i32;
	let man = b & 0x7f_ffff;
	if exp == 0xff {
		let nan = if man != 0 { 0x200 } else { 0 };
		return sign | 0x7c00 | nan;
	}
	let e = exp - 127 + 15;
	if e >= 0x1f {
		return sign | 0x7c00;
	}
	if e <= 0 {
		if e < -10 {
			return sign;
		}
		let full = man | 0x80_0000;
		return sign | round_shift(full, (14 - e) as u32) as u16;
	}
	let bits = ((e as u32) << 10) + round_shift(man, 13);
	sign | bits.min(0x7c00) as u16
}

pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
	let sign = ((bits & 0x8000) as u32) << 16;
	let exp = ((bits >> 10) & 0x1f) as u32;
	let frac = (bits & 0x03ff) as u32;
	let f_bits = if exp == 0 {
		if frac == 0 {
			sign
		} else {
			let mut m = frac;
			let mut e = 127 - 14;
			while (m & 0x0400) == 0 {
				m <<= 1;
				e -= 1;
			}
			sign | (e << 23) | ((m & 0x03ff) << 13)
		}
	} else if exp == 0x1f {
		sign | 0x7f80_0000 | (frac << 13)
	} else {
		sign | ((exp + (127 - 15)) << 23) | (frac << 13)
	};
	f32::from_bits(f_bits)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeName {
	T2,
	T2p5,
	T3,
	T3p5,
	T4,
	T5,
	T6,
	Fq0p5,
	Fq0p75,
	Fq1,
	Fq1p25,
	Fq1p5,
	Fq1p75,
	Fq2,
	Fq2p5,
	Fq3,
	Fq3p5,
	Fq4,
	Fq4p5,
	Fq5,
	Fq5p5,
	Fq6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseFamily {
	Syav,
	V16Lin,
	V16Tern,
	U4,
	Q2,
	Q3,
	Q4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeType {
	pub name: CodeName,
	pub v: usize,
	pub l: usize,
	pub ks: usize,
	pub w: usize,
	pub c256: u32,
	pub ks_c: usize,
	pub f_bits: usize,
	pub family: CoarseFamily,
	pub sc: u32,
	pub delta: u32,
}

impl CodeType {
	pub fn from_str(s: &str) -> Option<Self> {
		Some(match s {
			"t2" => Self::sya(CodeName::T2, 8, 16),
			"t2p5" => Self::sya(CodeName::T2p5, 10, 20),
			"t3" => Self::sya(CodeName::T3, 12, 24),
			"t3p5" => Self::split(CodeName::T3p5, 24, 14, 28, 5376, 6, 2, true, 1, 4),
			"t4" => Self::split(CodeName::T4, 32, 16, 32, 7296, 8, 2, false, 1, 4),
			"t5" => Self::split(CodeName::T5, 32, 20, 40, 29312, 8, 3, false, 4, 7),
			"t6" => Self::split(CodeName::T6, 32, 24, 48, 28800, 8, 4, false, 4, 3),
			_ => return None,
		})
	}

	/// FITQ 2.0 ladder (`FORMAT.md` §2): `(V, L, kS_c, f_bits, sc, delta, W, centre*256)`.
	/// `ks` is the total `kS_c + V * f_bits`.
	#[allow(clippy::too_many_arguments)]
	const fn fq(
		name: CodeName, v: usize, l: usize, ks_c: usize, f_bits: usize, family: CoarseFamily, sc: u32,
		delta: u32, w: usize, c256: u32,
	) -> Self {
		Self { name, v, l, ks: ks_c + v * f_bits, w, c256, ks_c, f_bits, family, sc, delta }
	}

	pub fn from_str_v2(s: &str) -> Option<Self> {
		Some(match s {
			"fq0p5" => Self::fq(CodeName::Fq0p5, 16, 32, 8, 0, CoarseFamily::V16Lin, 1, 0, 4, 384),
			"fq0p75" => Self::fq(CodeName::Fq0p75, 16, 32, 12, 0, CoarseFamily::V16Tern, 1, 0, 6, 256),
			"fq1" => Self::fq(CodeName::Fq1, 8, 32, 8, 0, CoarseFamily::U4, 1, 0, 8, 1920),
			"fq1p25" => Self::fq(CodeName::Fq1p25, 8, 32, 10, 0, CoarseFamily::Q2, 1, 0, 10, 3840),
			"fq1p5" => Self::fq(CodeName::Fq1p5, 8, 32, 12, 0, CoarseFamily::Q2, 1, 0, 12, 3840),
			"fq1p75" => Self::fq(CodeName::Fq1p75, 4, 32, 7, 0, CoarseFamily::Q2, 1, 0, 14, 3840),
			"fq2" => Self::fq(CodeName::Fq2, 4, 32, 8, 0, CoarseFamily::Q3, 1, 0, 16, 5760),
			"fq2p5" => Self::fq(CodeName::Fq2p5, 4, 32, 10, 0, CoarseFamily::Q3, 1, 0, 20, 5760),
			"fq3" => Self::fq(CodeName::Fq3, 4, 32, 8, 1, CoarseFamily::Q2, 1, 8, 24, 4864),
			"fq3p5" => Self::fq(CodeName::Fq3p5, 4, 24, 6, 2, CoarseFamily::Q2, 1, 4, 28, 5376),
			"fq4" => Self::fq(CodeName::Fq4, 4, 32, 8, 2, CoarseFamily::Q3, 1, 4, 32, 7296),
			"fq4p5" => Self::fq(CodeName::Fq4p5, 4, 32, 10, 2, CoarseFamily::Q3, 1, 4, 36, 7296),
			"fq5" => Self::fq(CodeName::Fq5, 4, 32, 8, 3, CoarseFamily::Q3, 4, 7, 40, 29312),
			"fq5p5" => Self::fq(CodeName::Fq5p5, 4, 24, 6, 4, CoarseFamily::Q3, 3, 4, 44, 24960),
			"fq6" => Self::fq(CodeName::Fq6, 4, 32, 8, 4, CoarseFamily::Q4, 3, 4, 48, 30720),
			_ => return None,
		})
	}

	const fn sya(name: CodeName, ks: usize, w: usize) -> Self {
		Self {
			name,
			v: 4,
			l: 32,
			ks,
			w,
			c256: 32347,
			ks_c: ks,
			f_bits: 0,
			family: CoarseFamily::Syav,
			sc: 0,
			delta: 0,
		}
	}

	#[allow(clippy::too_many_arguments)]
	const fn split(
		name: CodeName, l: usize, ks: usize, w: usize, c256: u32, ks_c: usize, f_bits: usize,
		is_q2: bool, sc: u32, delta: u32,
	) -> Self {
		Self {
			name,
			v: 4,
			l,
			ks,
			w,
			c256,
			ks_c,
			f_bits,
			family: if is_q2 { CoarseFamily::Q2 } else { CoarseFamily::Q3 },
			sc,
			delta,
		}
	}

	/// Device decoder id (`kernels/fitq.cpp` `fq_code` table) for `fq` codes.
	pub fn fq_id(self) -> Option<i32> {
		Some(match self.name {
			CodeName::Fq0p5 => 0,
			CodeName::Fq0p75 => 1,
			CodeName::Fq1 => 2,
			CodeName::Fq1p25 => 3,
			CodeName::Fq1p5 => 4,
			CodeName::Fq1p75 => 5,
			CodeName::Fq2 => 6,
			CodeName::Fq2p5 => 7,
			CodeName::Fq3 => 8,
			CodeName::Fq3p5 => 9,
			CodeName::Fq4 => 10,
			CodeName::Fq4p5 => 11,
			CodeName::Fq5 => 12,
			CodeName::Fq5p5 => 13,
			CodeName::Fq6 => 14,
			_ => return None,
		})
	}

	pub fn centre(self) -> f32 {
		self.c256 as f32 / 256.0
	}

	pub fn is_split(self) -> bool {
		self.f_bits > 0
	}

	pub fn row_words(self, d: usize) -> usize {
		let (nfull, r) = (d / 256, d % 256);
		if r == 0 {
			return nfull * self.w;
		}
		let (wc, wf) = ring_word_counts(r / self.v, self);
		nfull * self.w + wc + wf
	}
}

/// `(coarse, fine)` word counts for a ring of `ns` steps (`FORMAT.md` §3).
pub fn ring_word_counts(ns: usize, ct: CodeType) -> (usize, usize) {
	let wc = (ns * ct.ks_c).div_ceil(32);
	let wf = match ct.f_bits {
		0 => 0,
		1 => ns.div_ceil(8),
		2 => ns / 4,
		3 => (3 * ns).div_ceil(8),
		4 => ns / 2,
		_ => unreachable!("f_bits {}", ct.f_bits),
	};
	(wc, wf)
}

const SYA_K: [u32; 4] = [0x229C_08B7, 0x1721_C301, 0x1CBE_79B1, 0xEF93_FDED];
const FITQ_K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const FITQ_K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

#[inline]
fn extract_bits(words: &[u32], pos: usize, len: usize) -> u32 {
	if len == 0 {
		return 0;
	}
	let j = pos / 32;
	let off = pos % 32;
	let hi = words[j] as u64;
	let lo = words.get(j + 1).copied().unwrap_or(0) as u64;
	let comb = (hi << 32) | lo;
	let mask = if len == 32 { u64::MAX >> 32 } else { (1u64 << len) - 1 };
	((comb >> (64 - off - len)) & mask) as u32
}

#[inline]
fn extract_window(words: &[u32], b_bits: usize, ks: usize, l: usize, t: usize) -> u32 {
	let s0 = ((t + 1) * ks + b_bits - l) % b_bits;
	if s0 + l <= b_bits {
		extract_bits(words, s0, l)
	} else {
		let n1 = b_bits - s0;
		let n2 = l - n1;
		let hi = extract_bits(words, s0, n1);
		let lo = words[0] >> (32 - n2);
		(hi << n2) | lo
	}
}

#[inline]
fn extract_fine(wf: &[u32], f_bits: usize, t: usize) -> u32 {
	match f_bits {
		1 => (wf[t >> 3] >> (t & 7)) & 0x0101_0101,
		2 => (wf[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
		4 => (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
		3 => {
			let (g, s) = (t >> 3, t & 7);
			match s {
				0 => wf[3 * g] & 0x0707_0707,
				1 => (wf[3 * g] >> 3) & 0x0707_0707,
				2 => wf[3 * g + 1] & 0x0707_0707,
				3 => (wf[3 * g + 1] >> 3) & 0x0707_0707,
				4 => wf[3 * g + 2] & 0x0707_0707,
				5 => (wf[3 * g + 2] >> 3) & 0x0707_0707,
				6 => ((wf[3 * g] >> 6) & 0x0303_0303) | ((wf[3 * g + 1] >> 4) & 0x0404_0404),
				_ => ((wf[3 * g + 1] >> 7) & 0x0101_0101) | ((wf[3 * g + 2] >> 5) & 0x0606_0606),
			}
		}
		_ => unreachable!(),
	}
}

pub fn decode_ring_into(words: &[u32], nvals: usize, ct: CodeType, out: &mut [u8]) {
	debug_assert_eq!(out.len(), nvals);
	debug_assert_eq!(nvals % ct.v, 0);
	let ns = nvals / ct.v;
	let (w_c, _) = ring_word_counts(ns, ct);
	let wc = &words[..w_c];
	let wf = &words[w_c..];
	let b_bits = ns * ct.ks_c;
	for t in 0..ns {
		let state = extract_window(wc, b_bits, ct.ks_c, ct.l, t);
		let base = t * ct.v;
		if ct.family == CoarseFamily::Syav {
			let r1 = state.wrapping_mul(SYA_K[t & 3]);
			let r = (r1 & 0x8787_8787).wrapping_mul(0x11).wrapping_add(r1);
			out[base..base + 4].copy_from_slice(&r.to_le_bytes());
			continue;
		}
		let a = state.wrapping_mul(FITQ_K0[t & 3]);
		let b = state.wrapping_mul(FITQ_K1[t & 3]);
		let f = if ct.is_split() { extract_fine(wf, ct.f_bits, t) } else { 0 };
		for qi in 0..ct.v / 4 {
			let cw = match ct.family {
				CoarseFamily::V16Lin => (a >> (2 * qi)) & 0x0303_0303,
				CoarseFamily::V16Tern => {
					let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
					(s >> (2 * qi)) & 0x0303_0303
				}
				CoarseFamily::U4 => {
					if qi == 0 {
						a & 0x0F0F_0F0F
					} else {
						(a >> 4) & 0x0F0F_0F0F
					}
				}
				CoarseFamily::Q2 => {
					let x = if qi == 0 { a } else { b };
					x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
				}
				CoarseFamily::Q3 => nibble_sum(a).wrapping_add(b & 0x0F0F_0F0F),
				CoarseFamily::Q4 => nibble_sum(a).wrapping_add(nibble_sum(b)),
				CoarseFamily::Syav => unreachable!(),
			};
			for e in 0..4 {
				let cv = (cw >> (8 * e)) & 0xFF;
				let q = if ct.is_split() {
					let fv = (f >> (8 * e)) & 0xFF;
					ct.sc.wrapping_mul(cv).wrapping_add(ct.delta.wrapping_mul(fv))
				} else {
					cv
				};
				out[base + 4 * qi + e] = q as u8;
			}
		}
	}
}

#[inline]
fn nibble_sum(x: u32) -> u32 {
	x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
}

pub fn decode_packed_matrix_q(streams: &[u8], rows: usize, cols: usize, ct: CodeType) -> Vec<u8> {
	let mut out = vec![0u8; rows * cols];
	let mut tile_q = [0u8; 256];
	let mut words = vec![0u32; ct.w];
	let nt_r = rows / 16;
	let nt_c = cols / 16;
	for tr in 0..nt_r {
		for tc in 0..nt_c {
			let off = (tr * nt_c + tc) * ct.w * 4;
			for (i, w) in words.iter_mut().enumerate() {
				let b = &streams[off + i * 4..off + i * 4 + 4];
				*w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
			}
			decode_ring_into(&words, 256, ct, &mut tile_q);
			for r in 0..16 {
				let dst = (tr * 16 + r) * cols + tc * 16;
				out[dst..dst + 16].copy_from_slice(&tile_q[r * 16..r * 16 + 16]);
			}
		}
	}
	out
}

/// `packed` decode for container v2: tiles stored input-major `[K/16, N/16, W]`.
pub fn decode_packed_matrix_q_input_major(
	streams: &[u8], rows: usize, cols: usize, ct: CodeType,
) -> Vec<u8> {
	let mut out = vec![0u8; rows * cols];
	let mut tile_q = [0u8; 256];
	let mut words = vec![0u32; ct.w];
	let nt_r = rows / 16;
	let nt_c = cols / 16;
	for tc in 0..nt_c {
		for tr in 0..nt_r {
			let off = (tc * nt_r + tr) * ct.w * 4;
			for (i, w) in words.iter_mut().enumerate() {
				let b = &streams[off + i * 4..off + i * 4 + 4];
				*w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
			}
			decode_ring_into(&words, 256, ct, &mut tile_q);
			for r in 0..16 {
				let dst = (tr * 16 + r) * cols + tc * 16;
				out[dst..dst + 16].copy_from_slice(&tile_q[r * 16..r * 16 + 16]);
			}
		}
	}
	out
}

pub fn decode_packed_rows_q(streams: &[u8], rows: usize, d: usize, ct: CodeType) -> Vec<u8> {
	let rw = ct.row_words(d);
	let (nfull, rem) = (d / 256, d % 256);
	let mut out = vec![0u8; rows * d];
	let mut words = vec![0u32; rw];
	for r in 0..rows {
		let base = r * rw * 4;
		for (i, w) in words.iter_mut().enumerate() {
			let b = &streams[base + i * 4..base + i * 4 + 4];
			*w = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
		}
		let row_out = &mut out[r * d..(r + 1) * d];
		for p in 0..nfull {
			decode_ring_into(
				&words[p * ct.w..(p + 1) * ct.w],
				256,
				ct,
				&mut row_out[p * 256..(p + 1) * 256],
			);
		}
		if rem > 0 {
			decode_ring_into(&words[nfull * ct.w..], rem, ct, &mut row_out[nfull * 256..]);
		}
	}
	out
}

pub fn unpack_signs(raw: &[u8], n: usize) -> Vec<u8> {
	let mut out = vec![0u8; n];
	for (i, dst) in out.iter_mut().enumerate() {
		let byte = raw[i / 8];
		*dst = (byte >> (i % 8)) & 1;
	}
	out
}

pub fn f16_slice_to_f32(raw: &[u8]) -> Vec<f32> {
	raw.as_chunks::<2>().0.iter().map(|&b| f16_bits_to_f32(u16::from_le_bytes(b))).collect()
}

pub fn exact_to_f32(dtype: &str, raw: &[u8]) -> Result<Vec<f32>, String> {
	Ok(match dtype {
		"F32" => raw.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b)).collect(),
		"F16" => f16_slice_to_f32(raw),
		"BF16" => {
			raw.as_chunks::<2>().0.iter().map(|&b| bf16_bits_to_f32(u16::from_le_bytes(b))).collect()
		}
		"F64" => raw.as_chunks::<8>().0.iter().map(|&b| f64::from_le_bytes(b) as f32).collect(),
		"BOOL" | "U8" => raw.iter().map(|&x| x as f32).collect(),
		"I8" => raw.iter().map(|&x| (x as i8) as f32).collect(),
		"U16" => raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b) as f32).collect(),
		"I16" => raw.as_chunks::<2>().0.iter().map(|&b| i16::from_le_bytes(b) as f32).collect(),
		"U32" => raw.as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b) as f32).collect(),
		"I32" => raw.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b) as f32).collect(),
		"U64" => raw.as_chunks::<8>().0.iter().map(|&b| u64::from_le_bytes(b) as f32).collect(),
		"I64" => raw.as_chunks::<8>().0.iter().map(|&b| i64::from_le_bytes(b) as f32).collect(),
		"F8_E4M3" => raw.iter().map(|&v| f8_to_f32(v, 4, 3, 7, true)).collect(),
		"F8_E5M2" => raw.iter().map(|&v| f8_to_f32(v, 5, 2, 15, false)).collect(),
		other => return Err(format!("unsupported exact dtype {other:?}")),
	})
}

fn f8_to_f32(v: u8, ebits: u32, mbits: u32, bias: i32, e4m3: bool) -> f32 {
	let s = if (v & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
	let e = ((v >> mbits) & ((1 << ebits) - 1)) as i32;
	let m = (v & ((1 << mbits) - 1)) as u32;
	if e4m3 && e == 15 && m == 7 {
		f32::NAN
	} else if !e4m3 && e == 31 {
		if m == 0 { s * f32::INFINITY } else { f32::NAN }
	} else if e == 0 {
		s * (m as f32) * 2.0f32.powi(1 - bias - mbits as i32)
	} else {
		s * (1.0 + (m as f32) / ((1u32 << mbits) as f32)) * 2.0f32.powi(e - bias)
	}
}

pub fn fwht_in_place_f64(row: &mut [f64], b: usize) {
	if b <= 1 {
		return;
	}
	let root = (b as f64).sqrt();
	for blk in row.chunks_exact_mut(b) {
		let mut h = 1;
		while h < b {
			for i in (0..b).step_by(2 * h) {
				for j in i..i + h {
					let (a, c) = (blk[j], blk[j + h]);
					blk[j] = a + c;
					blk[j + h] = a - c;
				}
			}
			h *= 2;
		}
		for x in blk.iter_mut() {
			*x /= root;
		}
	}
}

/// §7.2 / §7.4 reference unrotation in fp64, rounded once to fp32.
pub fn unrotate_matrix(
	rot: &[f32], rows: usize, cols: usize, sig_in: Option<&[u8]>, b_in: usize, sig_out: Option<&[u8]>,
	b_out: usize,
) -> Vec<f32> {
	let mut x: Vec<f64> = rot.iter().map(|&v| v as f64).collect();
	if b_in > 1 {
		let signs = sig_in.expect("sign_in required when rot_in > 1");
		for r in 0..rows {
			let row = &mut x[r * cols..(r + 1) * cols];
			fwht_in_place_f64(row, b_in);
			for (v, &s) in row.iter_mut().zip(signs) {
				if s != 0 {
					*v = -*v;
				}
			}
		}
	}
	if b_out > 1 {
		let signs = sig_out.expect("out_signs required when rot_out > 1");
		let mut col_buf = vec![0.0f64; rows];
		for c in 0..cols {
			for r in 0..rows {
				col_buf[r] = x[r * cols + c];
			}
			fwht_in_place_f64(&mut col_buf, b_out);
			for r in 0..rows {
				x[r * cols + c] = if signs[r] != 0 { -col_buf[r] } else { col_buf[r] };
			}
		}
	}
	x.into_iter().map(|v| v as f32).collect()
}

pub fn unrotate_in_place(
	data: &mut [f32], rows: usize, cols: usize, sig_in: Option<&[u8]>, b_in: usize,
	sig_out: Option<&[u8]>, b_out: usize,
) {
	if b_in <= 1 && b_out <= 1 {
		return;
	}
	if b_out <= 1 {
		let signs = sig_in.expect("sign_in required when rot_in > 1");
		let mut row_buf = vec![0.0f64; cols];
		for r in 0..rows {
			let row = &mut data[r * cols..(r + 1) * cols];
			for (dst, &src) in row_buf.iter_mut().zip(row.iter()) {
				*dst = f64::from(src);
			}
			fwht_in_place_f64(&mut row_buf, b_in);
			for ((dst, &val), &s) in row.iter_mut().zip(&row_buf).zip(signs) {
				*dst = (if s != 0 { -val } else { val }) as f32;
			}
		}
		return;
	}
	let orig = unrotate_matrix(data, rows, cols, sig_in, b_in, sig_out, b_out);
	data.copy_from_slice(&orig);
}

pub(crate) struct Sha256 {
	h: [u32; 8],
	buf: [u8; 64],
	buf_len: usize,
	total: u64,
}

impl Sha256 {
	pub(crate) fn new() -> Self {
		Self {
			h: [
				0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
			],
			buf: [0; 64],
			buf_len: 0,
			total: 0,
		}
	}

	pub(crate) fn update(&mut self, mut data: &[u8]) {
		self.total = self.total.wrapping_add(data.len() as u64);
		if self.buf_len > 0 {
			let take = (64 - self.buf_len).min(data.len());
			self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
			self.buf_len += take;
			data = &data[take..];
			if self.buf_len == 64 {
				let block = self.buf;
				Self::compress(&mut self.h, &block);
				self.buf_len = 0;
			}
			if data.is_empty() {
				return;
			}
		}
		while data.len() >= 64 {
			Self::compress(&mut self.h, &data[..64]);
			data = &data[64..];
		}
		self.buf[..data.len()].copy_from_slice(data);
		self.buf_len = data.len();
	}

	pub(crate) fn finish(mut self) -> String {
		let bit_len = self.total.wrapping_mul(8);
		self.update(&[0x80]);
		while self.buf_len != 56 {
			self.update(&[0]);
		}
		let mut len_bytes = [0u8; 8];
		len_bytes.copy_from_slice(&bit_len.to_be_bytes());
		// Feed the length directly: update() would count it in `total`, but `total`
		// is no longer read after this point.
		for chunk in len_bytes.chunks(64 - self.buf_len) {
			self.buf[self.buf_len..self.buf_len + chunk.len()].copy_from_slice(chunk);
			self.buf_len += chunk.len();
			if self.buf_len == 64 {
				let block = self.buf;
				Self::compress(&mut self.h, &block);
				self.buf_len = 0;
			}
		}
		let mut out = String::with_capacity(64);
		for word in self.h {
			use std::fmt::Write;
			let _ = write!(&mut out, "{word:08x}");
		}
		out
	}

	fn compress(h: &mut [u32; 8], chunk: &[u8]) {
		debug_assert_eq!(chunk.len(), 64);
		const K: [u32; 64] = [
			0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
			0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
			0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
			0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
			0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
			0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
			0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
			0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
		];
		let mut w = [0u32; 64];
		for (dst, &word) in w[..16].iter_mut().zip(chunk[..64].as_chunks::<4>().0) {
			*dst = u32::from_be_bytes(word);
		}
		for i in 16..64 {
			let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
			let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
			w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
		}
		let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
		for i in 0..64 {
			let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
			let ch = (e & f) ^ ((!e) & g);
			let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
			let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
			let maj = (a & b) ^ (a & c) ^ (b & c);
			let temp2 = s0.wrapping_add(maj);
			hh = g;
			g = f;
			f = e;
			e = d.wrapping_add(temp1);
			d = c;
			c = b;
			b = a;
			a = temp1.wrapping_add(temp2);
		}
		for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
			*dst = dst.wrapping_add(add);
		}
	}
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
	let mut h = Sha256::new();
	h.update(data);
	h.finish()
}

pub(crate) fn is_hex64(s: &str) -> bool {
	s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub(crate) fn is_lower_hex64(s: &str) -> bool {
	s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(test)]
mod sha256_tests {
	use super::*;

	#[test]
	fn sha256_streaming_matches_known_digests() {
		assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
		assert_eq!(
			sha256_hex(b"abc"),
			"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
		);
		let data = vec![b'a'; 100_000];
		assert_eq!(sha256_hex(&data), "6d1cf22d7cc09b085dfc25ee1a1f3ae0265804c607bc2074ad253bcc82fd81ee");
		// chunked updates must agree with one-shot
		let mut h = Sha256::new();
		for chunk in data.chunks(7) {
			h.update(chunk);
		}
		assert_eq!(h.finish(), sha256_hex(&data));
	}
}

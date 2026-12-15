//! fp32 CPU building blocks for the reference oracle: a row-major matrix, a threaded
//! `x · Wᵀ`, normalisation, activations and fp16 rounding.

use std::sync::{Mutex, PoisonError};
use std::thread;

/// Row-major `rows x cols` fp32 matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(format!(
                "matrix {rows}x{cols} needs {} values, got {}",
                rows.saturating_mul(cols),
                data.len()
            ));
        }
        Ok(Self { rows, cols, data })
    }

    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn row_mut(&mut self, r: usize) -> &mut [f32] {
        &mut self.data[r * self.cols..(r + 1) * self.cols]
    }

    pub fn last_row(&self) -> &[f32] {
        self.row(self.rows - 1)
    }

    /// Rows `start..self.rows` as a new matrix.
    pub fn tail_rows(&self, start: usize) -> Mat {
        Mat {
            rows: self.rows - start,
            cols: self.cols,
            data: self.data[start * self.cols..].to_vec(),
        }
    }
}

fn threads() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get())
}

/// Calls `f(index, chunk)` for every `chunk_len`-sized chunk of `data`, on all cores.
pub fn par_chunks_mut<T: Send>(
    data: &mut [T],
    chunk_len: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let work = Mutex::new(data.chunks_mut(chunk_len).enumerate());
    thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| {
                loop {
                    let next = work.lock().unwrap_or_else(PoisonError::into_inner).next();
                    let Some((i, chunk)) = next else { break };
                    f(i, chunk);
                }
            });
        }
    });
}

/// `(0..n).map(f)` evaluated on all cores, results in index order.
pub fn par_map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let mut slots: Vec<Option<R>> = (0..n).map(|_| None).collect();
    par_chunks_mut(&mut slots, 1, |i, slot| slot[0] = Some(f(i)));
    slots
        .into_iter()
        .map(|r| r.expect("par_chunks_mut visits every slot"))
        .collect()
}

const LANES: usize = 8;
const W_ROWS_PER_TASK: usize = 32;

/// `out[r][c] = x[r] · w[c]` for an `R x C` tile, with `LANES`-wide partial sums.
fn dot_tile<const R: usize, const C: usize>(x: [&[f32]; R], w: [&[f32]; C]) -> [[f32; C]; R] {
    let k = x[0].len();
    let body = k - k % LANES;
    let mut acc = [[[0.0f32; LANES]; C]; R];
    for i in (0..body).step_by(LANES) {
        let xs: [&[f32; LANES]; R] =
            std::array::from_fn(|r| x[r][i..i + LANES].try_into().expect("LANES-wide chunk"));
        let ws: [&[f32; LANES]; C] =
            std::array::from_fn(|c| w[c][i..i + LANES].try_into().expect("LANES-wide chunk"));
        for r in 0..R {
            for c in 0..C {
                for l in 0..LANES {
                    acc[r][c][l] += xs[r][l] * ws[c][l];
                }
            }
        }
    }
    std::array::from_fn(|r| {
        std::array::from_fn(|c| {
            let tail: f32 = (body..k).map(|i| x[r][i] * w[c][i]).sum();
            acc[r][c].iter().sum::<f32>() + tail
        })
    })
}

/// Fills `out_t` (`n_rows x x.rows`, transposed) with `x · w[n0..n0 + n_rows]ᵀ`.
fn linear_block_t(x: &Mat, w: &Mat, n0: usize, out_t: &mut [f32]) {
    let t_len = x.rows;
    let n_rows = out_t.len() / t_len;
    let mut t = 0;
    while t < t_len {
        let tr = if t + 4 <= t_len { 4 } else { 1 };
        let mut n = 0;
        while n < n_rows {
            let nc = if n + 4 <= n_rows { 4 } else { 1 };
            let wr = |c: usize| w.row(n0 + n + c);
            let xr = |r: usize| x.row(t + r);
            match (tr, nc) {
                (4, 4) => {
                    let o = dot_tile([xr(0), xr(1), xr(2), xr(3)], [wr(0), wr(1), wr(2), wr(3)]);
                    for (r, row) in o.iter().enumerate() {
                        for (c, v) in row.iter().enumerate() {
                            out_t[(n + c) * t_len + t + r] = *v;
                        }
                    }
                }
                (4, _) => {
                    let o = dot_tile([xr(0), xr(1), xr(2), xr(3)], [wr(0)]);
                    for (r, row) in o.iter().enumerate() {
                        out_t[n * t_len + t + r] = row[0];
                    }
                }
                (_, 4) => {
                    let o = dot_tile([xr(0)], [wr(0), wr(1), wr(2), wr(3)]);
                    for (c, v) in o[0].iter().enumerate() {
                        out_t[(n + c) * t_len + t] = *v;
                    }
                }
                _ => out_t[n * t_len + t] = dot_tile([xr(0)], [wr(0)])[0][0],
            }
            n += nc;
        }
        t += tr;
    }
}

fn transpose(t_major: &[f32], rows: usize, cols: usize) -> Mat {
    let mut out = Mat::zeros(rows, cols);
    for c in 0..cols {
        for r in 0..rows {
            out.data[r * cols + c] = t_major[c * rows + r];
        }
    }
    out
}

fn check_linear(x: &Mat, w: &Mat) {
    assert_eq!(
        x.cols, w.cols,
        "linear: input width {} != weight width {}",
        x.cols, w.cols
    );
}

/// `x · wᵀ` (PyTorch `F.linear` without bias), spread over all cores.
pub fn linear(x: &Mat, w: &Mat) -> Mat {
    check_linear(x, w);
    if x.rows == 0 {
        return Mat::zeros(0, w.rows);
    }
    let mut out_t = vec![0.0f32; w.rows * x.rows];
    par_chunks_mut(&mut out_t, W_ROWS_PER_TASK * x.rows, |i, chunk| {
        linear_block_t(x, w, i * W_ROWS_PER_TASK, chunk);
    });
    transpose(&out_t, x.rows, w.rows)
}

/// `x · wᵀ` on the calling thread, for callers that already run in parallel.
pub fn linear_serial(x: &Mat, w: &Mat) -> Mat {
    check_linear(x, w);
    if x.rows == 0 {
        return Mat::zeros(0, w.rows);
    }
    let mut out_t = vec![0.0f32; w.rows * x.rows];
    linear_block_t(x, w, 0, &mut out_t);
    transpose(&out_t, x.rows, w.rows)
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_tile([a], [b])[0][0]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormScale {
    /// `x̂ · (1 + w)`: Qwen4's zero-centred RMSNorm.
    OnePlus,
    /// `x̂ · w`.
    Plain,
}

pub const EPS: f32 = 1e-6;

/// RMSNorm over consecutive `group`-sized pieces of every `w.len()`-long row of `x`.
pub fn rms_norm(x: &mut [f32], w: &[f32], group: usize, scale: NormScale) {
    assert!(
        group > 0 && w.len().is_multiple_of(group) && x.len().is_multiple_of(w.len()),
        "rms_norm: {} values, weight {}, group {group}",
        x.len(),
        w.len()
    );
    for row in x.chunks_exact_mut(w.len()) {
        for g in row.chunks_exact_mut(group) {
            let var = g.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let inv = 1.0 / (var + EPS).sqrt();
            g.iter_mut().for_each(|v| *v *= inv);
        }
        for (v, &wv) in row.iter_mut().zip(w) {
            *v *= match scale {
                NormScale::OnePlus => 1.0 + wv,
                NormScale::Plain => wv,
            };
        }
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// PyTorch `F.softplus` with its default `threshold = 20`.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// PyTorch `torch.sign`: zero stays zero.
pub fn sign(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

pub fn softmax_in_place(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v = (*v - max).exp());
    let sum: f32 = x.iter().sum();
    x.iter_mut().for_each(|v| *v /= sum);
}

/// Indices of `values` sorted by descending value; ties keep ascending index order.
pub fn argsort_desc(values: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    idx
}

fn round_shift(v: u32, shift: u32) -> u32 {
    let q = v >> shift;
    let rem = v & ((1 << shift) - 1);
    let half = 1 << (shift - 1);
    if rem > half || (rem == half && q & 1 == 1) {
        q + 1
    } else {
        q
    }
}

/// IEEE binary16 bits of `x`, rounded to nearest even (NumPy `astype(np.float16)`).
pub fn f32_to_f16_bits(x: f32) -> u16 {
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

/// Standard normal samples from a fixed seed (splitmix64 + Box-Muller).
pub struct Gaussian {
    state: u64,
    spare: Option<f32>,
}

impl Gaussian {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn sample(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let r = (-2.0 * self.unit_open().ln()).sqrt();
        let theta = std::f64::consts::TAU * self.unit_open();
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_linear(x: &Mat, w: &Mat) -> Mat {
        let mut out = Mat::zeros(x.rows, w.rows);
        for t in 0..x.rows {
            for n in 0..w.rows {
                out.data[t * w.rows + n] = x.row(t).iter().zip(w.row(n)).map(|(a, b)| a * b).sum();
            }
        }
        out
    }

    fn pseudo(rows: usize, cols: usize, seed: u64) -> Mat {
        let mut g = Gaussian::new(seed);
        Mat::from_vec(rows, cols, (0..rows * cols).map(|_| g.sample()).collect()).unwrap()
    }

    #[test]
    fn linear_matches_naive_on_ragged_tiles() {
        for (t, n, k) in [(1, 1, 1), (7, 5, 13), (4, 70, 16), (9, 33, 37)] {
            let (x, w) = (pseudo(t, k, 1), pseudo(n, k, 2));
            let want = naive_linear(&x, &w);
            for got in [linear(&x, &w), linear_serial(&x, &w)] {
                assert_eq!((got.rows, got.cols), (t, n));
                for (a, b) in got.data.iter().zip(&want.data) {
                    assert!(
                        (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
                        "{a} vs {b} at {t}x{n}x{k}"
                    );
                }
            }
        }
    }

    #[test]
    fn f16_rounding_matches_ieee_round_to_nearest_even() {
        let cases: [(f32, u16); 12] = [
            (0.0, 0x0000),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (65504.0, 0x7bff),
            (65520.0, 0x7c00),
            (1e9, 0x7c00),
            (f32::NEG_INFINITY, 0xfc00),
            (1.0 + 2f32.powi(-11), 0x3c00),
            (1.0 + 3.0 * 2f32.powi(-11), 0x3c02),
            (2f32.powi(-24), 0x0001),
            (2f32.powi(-25), 0x0000),
        ];
        for (x, bits) in cases {
            assert_eq!(f32_to_f16_bits(x), bits, "{x:e}");
        }
        assert_eq!(f32_to_f16_bits(3.0 * 2f32.powi(-25)), 0x0002);
        assert_eq!(
            f32_to_f16_bits(2f32.powi(-14) * (1.0 - 2f32.powi(-12))),
            0x0400
        );
        assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7e00, 0x7e00);
    }

    #[test]
    fn torch_sign_keeps_zero() {
        assert_eq!(
            [sign(-0.5), sign(0.0), sign(-0.0), sign(3.0)],
            [-1.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn argsort_desc_breaks_ties_by_index() {
        assert_eq!(argsort_desc(&[0.0, 2.0, 0.0, 2.0, 1.0]), [1, 3, 4, 0, 2]);
    }
}

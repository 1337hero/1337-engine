use std::collections::BTreeMap;

use crate::fitq::Fitq;
use crate::qwen4::weights::load_ple_hash_meta;
use crate::qwen4::{
    EOS_ID, GDN_D, GDN_HK, GDN_HV, HC_DIM, HC_RANK, HC_STREAMS, HIDDEN, IDX_BUDGET, IDX_DIM,
    IDX_HEADS, MOE_INTER, N_EXPERTS, N_LAYERS, PLE_HEADS, PLE_LAYER, PLE_SHARD_ROWS, QSA_D,
    QSA_HKV, QSA_HQ, TOP_K, is_qsa_layer,
};

use super::math::{
    Gaussian, Mat, NormScale, argsort_desc, dot, linear, linear_serial, par_chunks_mut, par_map,
    rms_norm, sigmoid, sign_zero_preserving, silu, softmax_in_place, softplus,
};

pub const IDX_GROUP: usize = 4;
pub const IDX_BUDGET_GROUPS: usize = IDX_BUDGET / IDX_GROUP;

const ROPE_DIM: usize = 64;
const ROPE_THETA: f32 = 10_000_000.0;
const PLE_DIM: usize = HIDDEN / PLE_HEADS;
const PLE_CONV_DILATION: usize = 3;
const CONV_TAPS: usize = 4;
const PERTURB_AFTER_LAYER: usize = 3;
const PERTURB_SEED: u64 = 1234;

const MODEL: &str = "model.language_model.";

pub enum Tap<'a> {
    Indexer { layer: usize, sel: &'a Selection },
    QsaAttnOut { layer: usize, out: &'a Mat },
    AfterAttn { layer: usize, hidden: &'a Mat },
    LayerDone { layer: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct Perturb {
    pub rel_rms: f32,
}

pub struct Selection {
    pub groups: Vec<Vec<u32>>,
    pub kc: Mat,
}

impl Selection {
    pub fn token_row(&self, t: usize) -> Vec<i32> {
        topk_token_row(&self.groups[t], t, IDX_GROUP, IDX_BUDGET)
    }
}

fn to_token_i32(idx: usize) -> i32 {
    i32::try_from(idx).expect("token index exceeds i32::MAX")
}

pub fn topk_token_row(groups: &[u32], t: usize, group: usize, budget: usize) -> Vec<i32> {
    let mut row = Vec::with_capacity(budget + group - 1);
    for &g in groups {
        let base = (g as usize)
            .checked_mul(group)
            .expect("group base token index overflows");
        row.extend((0..group).map(|o| to_token_i32(base + o)));
    }
    row.resize(budget, -1);
    let tail_start = (t + 1) / group * group;
    row.extend(
        (tail_start..tail_start + group - 1).map(|i| if i <= t { to_token_i32(i) } else { -1 }),
    );
    row
}

pub fn select_groups(scores: &[f32], budget_groups: usize) -> Vec<u32> {
    let mut order = argsort_desc(scores);
    order.truncate(budget_groups);
    order
        .into_iter()
        .map(|g| u32::try_from(g).expect("group index exceeds u32::MAX"))
        .collect()
}

pub fn ngram_rows(
    ids: &[u32],
    eos: i64,
    mult: [i64; 3],
    sizes: &[i64; PLE_HEADS],
    offs: &[i64; PLE_HEADS],
) -> Result<Vec<usize>, String> {
    if let Some(s) = sizes.iter().find(|&&s| s <= 0) {
        return Err(format!("PLE head vocab size {s} must be positive"));
    }
    let hist: Vec<i64> = [eos, eos]
        .into_iter()
        .chain(ids.iter().map(|&i| i64::from(i)))
        .collect();
    let mut prev_eos: isize = -1;
    let mut shifted = Vec::with_capacity(hist.len());
    for (i, &tok) in hist.iter().enumerate() {
        let in_seg = i as isize - (prev_eos + 1);
        let back = |n: usize| {
            if in_seg >= n as isize && i >= n {
                hist[i - n]
            } else {
                eos
            }
        };
        shifted.push([tok, back(1), back(2)]);
        if tok == eos {
            prev_eos = i as isize;
        }
    }
    let m = mult.map(i128::from);
    let mut rows = Vec::with_capacity(ids.len() * PLE_HEADS);
    for s in &shifted[2..] {
        let mix2 = (i128::from(s[0]) * m[0]) ^ (i128::from(s[1]) * m[1]);
        let mix3 = mix2 ^ (i128::from(s[2]) * m[2]);
        for h in 0..PLE_HEADS {
            let mix = if h < PLE_HEADS / 2 { mix2 } else { mix3 };
            let row = mix.rem_euclid(i128::from(sizes[h])) + i128::from(offs[h]);
            rows.push(usize::try_from(row).map_err(|_| format!("PLE row {row} out of range"))?);
        }
    }
    Ok(rows)
}

fn weight(fq: &Fitq, name: &str) -> Result<Mat, String> {
    let rows = fq.get(name)?.shape.first().copied().unwrap_or(1);
    let data = fq.decode_unrotated_f32(name)?;
    if rows == 0 || !data.len().is_multiple_of(rows) {
        return Err(format!(
            "{name}: {} values do not split into {rows} rows",
            data.len()
        ));
    }
    let cols = data.len() / rows;
    Mat::from_vec(rows, cols, data).map_err(|e| format!("{name}: {e}"))
}

fn vector(fq: &Fitq, name: &str, len: usize) -> Result<Vec<f32>, String> {
    let v = fq.decode_unrotated_f32(name)?;
    if v.len() != len {
        return Err(format!("{name}: expected {len} values, got {}", v.len()));
    }
    Ok(v)
}

fn expect_shape(name: &str, m: &Mat, rows: usize, cols: usize) -> Result<(), String> {
    if (m.rows, m.cols) != (rows, cols) {
        return Err(format!(
            "{name}: expected {rows}x{cols}, got {}x{}",
            m.rows, m.cols
        ));
    }
    Ok(())
}

fn load(fq: &Fitq, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
    let m = weight(fq, name)?;
    expect_shape(name, &m, rows, cols)?;
    Ok(m)
}

struct Rope {
    cos: Mat,
    sin: Mat,
}

impl Rope {
    fn new(len: usize) -> Self {
        let half = ROPE_DIM / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f32 / ROPE_DIM as f32))
            .collect();
        let (mut cos, mut sin) = (Mat::zeros(len, ROPE_DIM), Mat::zeros(len, ROPE_DIM));
        for p in 0..len {
            for (i, f) in inv_freq.iter().enumerate() {
                let angle = p as f32 * f;
                for j in [i, i + half] {
                    cos.row_mut(p)[j] = angle.cos();
                    sin.row_mut(p)[j] = angle.sin();
                }
            }
        }
        Self { cos, sin }
    }

    fn apply(&self, pos: usize, head: &mut [f32]) {
        let (cos, sin) = (self.cos.row(pos), self.sin.row(pos));
        let half = ROPE_DIM / 2;
        for i in 0..half {
            let (x1, x2) = (head[i], head[i + half]);
            head[i] = x1 * cos[i] - x2 * sin[i];
            head[i + half] = x2 * cos[i + half] + x1 * sin[i + half];
        }
    }
}

fn hc_mix(fq: &Fitq, prefix: &str, hidden: &Mat) -> Result<(Mat, Mat), String> {
    let norm_w = vector(fq, &format!("{prefix}hc_norm.weight"), HC_DIM)?;
    let w_down = load(
        fq,
        &format!("{prefix}input_mix_weight_down.weight"),
        HC_RANK,
        HC_DIM,
    )?;
    let w_up = load(
        fq,
        &format!("{prefix}input_mix_weight_up.weight"),
        HC_DIM,
        HC_RANK,
    )?;

    let mut normed = hidden.clone();
    rms_norm(&mut normed.data, &norm_w, HIDDEN, NormScale::ZeroCentered);

    let inv_streams = 1.0 / HC_STREAMS as f32;
    let mut lora = linear(&normed, &w_down);
    lora.data
        .iter_mut()
        .for_each(|v| *v = silu(*v * inv_streams));
    let mut mix_w = linear(&lora, &w_up);
    mix_w.data.iter_mut().for_each(|v| *v = sigmoid(*v));

    let mut mixed = Mat::zeros(hidden.rows, HIDDEN);
    for t in 0..hidden.rows {
        let (w, n) = (mix_w.row(t), normed.row(t));
        for (d, out) in mixed.row_mut(t).iter_mut().enumerate() {
            let sum: f32 = (0..HC_STREAMS)
                .map(|s| w[s * HIDDEN + d] * n[s * HIDDEN + d])
                .sum();
            *out = sum * inv_streams;
        }
    }
    Ok((mixed, normed))
}

fn hc_gains(fq: &Fitq, prefix: &str, normed: &Mat) -> Result<Mat, String> {
    let w_inj = load(
        fq,
        &format!("{prefix}block_inject_weight.weight"),
        HC_STREAMS,
        HC_DIM,
    )?;
    let inv_streams = 1.0 / HC_STREAMS as f32;
    let mut gains = linear(normed, &w_inj);
    gains
        .data
        .iter_mut()
        .for_each(|v| *v = 2.0 * sigmoid(*v * inv_streams));
    Ok(gains)
}

fn hc_inject(hidden: &mut Mat, sub_out: &Mat, gains: &Mat) {
    for t in 0..hidden.rows {
        let (out, g) = (sub_out.row(t), gains.row(t));
        for (s, stream) in hidden.row_mut(t).chunks_exact_mut(HIDDEN).enumerate() {
            stream.iter_mut().zip(out).for_each(|(h, o)| *h += o * g[s]);
        }
    }
}

fn causal_conv_silu(x: &Mat, w: &Mat, dilation: usize) -> Mat {
    let mut out = Mat::zeros(x.rows, x.cols);
    for k in 0..CONV_TAPS {
        let shift = (CONV_TAPS - 1 - k) * dilation;
        for t in shift..x.rows {
            let src = x.row(t - shift);
            for (c, o) in out.row_mut(t).iter_mut().enumerate() {
                *o += src[c] * w.row(c)[k];
            }
        }
    }
    out.data.iter_mut().for_each(|v| *v = silu(*v));
    out
}

fn ple_embeddings(fq: &Fitq, ids: &[u32]) -> Result<Mat, String> {
    let meta = load_ple_hash_meta(fq)?;
    let rows = ngram_rows(ids, EOS_ID, meta.mult, &meta.sizes, &meta.offs)?;
    let mut by_shard: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (slot, &row) in rows.iter().enumerate() {
        by_shard
            .entry(row / PLE_SHARD_ROWS)
            .or_default()
            .push((slot, row % PLE_SHARD_ROWS));
    }
    let mut emb = Mat::zeros(ids.len(), HIDDEN);
    for (shard, slots) in by_shard {
        let name = format!(
            "{MODEL}layers.{PLE_LAYER}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        );
        let local: Vec<usize> = slots.iter().map(|&(_, r)| r).collect();
        let vals = fq.decode_table_rows(&name, &local)?;
        let shard_mat =
            Mat::from_vec(slots.len(), PLE_DIM, vals).map_err(|e| format!("{name}: {e}"))?;
        for (i, &(slot, _)) in slots.iter().enumerate() {
            emb.data[slot * PLE_DIM..(slot + 1) * PLE_DIM].copy_from_slice(shard_mat.row(i));
        }
    }
    Ok(emb)
}

fn ple(fq: &Fitq, hidden: &Mat, ids: &[u32]) -> Result<Mat, String> {
    let p = format!("{MODEL}layers.{PLE_LAYER}.ple.");
    let emb = ple_embeddings(fq, ids)?;
    let w_key = load(fq, &format!("{p}key_proj.weight"), HC_DIM, HIDDEN)?;
    let w_val = load(fq, &format!("{p}value_proj.weight"), HIDDEN, HIDDEN)?;
    let n_key = vector(fq, &format!("{p}norm_key.weight"), HC_DIM)?;
    let n_qry = vector(fq, &format!("{p}norm_query.weight"), HC_DIM)?;
    let n_conv = vector(fq, &format!("{p}norm_conv.weight"), HC_DIM)?;
    let conv_w = load(fq, &format!("{p}conv1d.weight"), HC_DIM, CONV_TAPS)?;

    let mut key = linear(&emb, &w_key);
    rms_norm(&mut key.data, &n_key, HIDDEN, NormScale::ZeroCentered);
    let val = linear(&emb, &w_val);
    let mut qry = hidden.clone();
    rms_norm(&mut qry.data, &n_qry, HIDDEN, NormScale::ZeroCentered);

    let inv_sqrt = 1.0 / (HIDDEN as f32).sqrt();
    let mut gated = Mat::zeros(hidden.rows, HC_DIM);
    for t in 0..hidden.rows {
        for s in 0..HC_STREAMS {
            let span = s * HIDDEN..(s + 1) * HIDDEN;
            let g = dot(&key.row(t)[span.clone()], &qry.row(t)[span.clone()]) * inv_sqrt;
            let g = g.abs().max(1e-6).sqrt() * sign_zero_preserving(g);
            let gate = sigmoid(g);
            gated.row_mut(t)[span]
                .iter_mut()
                .zip(val.row(t))
                .for_each(|(o, v)| *o = gate * v);
        }
    }
    let mut gv_norm = gated.clone();
    rms_norm(&mut gv_norm.data, &n_conv, HIDDEN, NormScale::ZeroCentered);
    let conv = causal_conv_silu(&gv_norm, &conv_w, PLE_CONV_DILATION);
    gated
        .data
        .iter_mut()
        .zip(&conv.data)
        .for_each(|(g, c)| *g += c);
    Ok(gated)
}

fn delta_rule_head(q: &Mat, k: &Mat, v: &Mat, decay: &[f32], beta: &[f32]) -> Mat {
    let d = GDN_D;
    let mut state = vec![0.0f32; d * d];
    let mut out = Mat::zeros(q.rows, d);
    let mut kv_mem = vec![0.0f32; d];
    for t in 0..q.rows {
        let (qt, kt, vt) = (q.row(t), k.row(t), v.row(t));
        state.iter_mut().for_each(|s| *s *= decay[t]);
        kv_mem.fill(0.0);
        for (i, row) in state.chunks_exact(d).enumerate() {
            row.iter()
                .zip(&mut kv_mem)
                .for_each(|(s, m)| *m += s * kt[i]);
        }
        let delta: Vec<f32> = vt
            .iter()
            .zip(&kv_mem)
            .map(|(v, m)| (v - m) * beta[t])
            .collect();
        for (i, row) in state.chunks_exact_mut(d).enumerate() {
            row.iter_mut()
                .zip(&delta)
                .for_each(|(s, dj)| *s += kt[i] * dj);
        }
        let o = out.row_mut(t);
        for (i, row) in state.chunks_exact(d).enumerate() {
            row.iter()
                .zip(o.iter_mut())
                .for_each(|(s, oj)| *oj += s * qt[i]);
        }
    }
    out
}

fn gdn(fq: &Fitq, layer: usize, x: &Mat) -> Result<Mat, String> {
    let p = format!("{MODEL}layers.{layer}.linear_attn.");
    let (qk_dim, v_dim) = (GDN_HK * GDN_D, GDN_HV * GDN_D);
    let conv_dim = 2 * qk_dim + v_dim;
    let w_qkv = load(fq, &format!("{p}in_proj_qkv.weight"), conv_dim, HIDDEN)?;
    let w_z = load(fq, &format!("{p}in_proj_z.weight"), v_dim, HIDDEN)?;
    let w_a = load(fq, &format!("{p}in_proj_a.weight"), GDN_HV, HIDDEN)?;
    let w_b = load(fq, &format!("{p}in_proj_b.weight"), GDN_HV, HIDDEN)?;
    let conv_w = load(fq, &format!("{p}conv1d.weight"), conv_dim, CONV_TAPS)?;
    let a_log = vector(fq, &format!("{p}A_log"), GDN_HV)?;
    let dt_bias = vector(fq, &format!("{p}dt_bias"), GDN_HV)?;
    let norm_w = vector(fq, &format!("{p}norm.weight"), GDN_D)?;
    let w_out = load(fq, &format!("{p}out_proj.weight"), HIDDEN, v_dim)?;

    let t_len = x.rows;
    let conv = causal_conv_silu(&linear(x, &w_qkv), &conv_w, 1);
    let z = linear(x, &w_z);
    let a = linear(x, &w_a);
    let b = linear(x, &w_b);

    let rep = GDN_HV / GDN_HK;
    let head_slice = |off: usize, h: usize, scale: Option<f32>| -> Mat {
        let mut m = Mat::zeros(t_len, GDN_D);
        for t in 0..t_len {
            let src = &conv.row(t)[off + h * GDN_D..off + (h + 1) * GDN_D];
            let dst = m.row_mut(t);
            dst.copy_from_slice(src);
            if let Some(s) = scale {
                let inv = 1.0 / (dst.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                dst.iter_mut().for_each(|v| *v *= inv * s);
            }
        }
        m
    };
    let q_scale = 1.0 / (GDN_D as f32).sqrt();
    let heads = par_map(GDN_HV, |h| {
        let q = head_slice(0, h / rep, Some(q_scale));
        let k = head_slice(qk_dim, h / rep, Some(1.0));
        let v = head_slice(2 * qk_dim, h, None);
        let beta: Vec<f32> = (0..t_len).map(|t| sigmoid(b.row(t)[h])).collect();
        let decay: Vec<f32> = (0..t_len)
            .map(|t| (-a_log[h].exp() * softplus(a.row(t)[h] + dt_bias[h])).exp())
            .collect();
        delta_rule_head(&q, &k, &v, &decay, &beta)
    });

    let mut core = Mat::zeros(t_len, v_dim);
    for (h, head) in heads.iter().enumerate() {
        for t in 0..t_len {
            core.row_mut(t)[h * GDN_D..(h + 1) * GDN_D].copy_from_slice(head.row(t));
        }
    }
    rms_norm(&mut core.data, &norm_w, GDN_D, NormScale::Plain);
    core.data
        .iter_mut()
        .zip(&z.data)
        .for_each(|(c, z)| *c *= sigmoid(*z));
    Ok(linear(&core, &w_out))
}

fn rms_norm_heads(m: &mut Mat, w: &[f32]) {
    rms_norm(&mut m.data, w, w.len(), NormScale::ZeroCentered);
}

fn rope_heads(m: &mut Mat, rope: &Rope, head_dim: usize) {
    for t in 0..m.rows {
        for head in m.row_mut(t).chunks_exact_mut(head_dim) {
            rope.apply(t, head);
        }
    }
}

fn indexer(fq: &Fitq, layer: usize, x: &Mat, rope: &Rope) -> Result<Selection, String> {
    let p = format!("{MODEL}layers.{layer}.self_attn.indexer.");
    let q_dim = IDX_HEADS * IDX_DIM;
    let w_qk = load(
        fq,
        &format!("{p}index_qk_proj.weight"),
        q_dim + IDX_DIM,
        HIDDEN,
    )?;
    let q_ln = vector(fq, &format!("{p}q_layernorm.weight"), IDX_DIM)?;
    let k_ln = vector(fq, &format!("{p}k_layernorm.weight"), IDX_DIM)?;

    let t_len = x.rows;
    let qk = linear(x, &w_qk);
    let mut q = Mat::zeros(t_len, q_dim);
    for t in 0..t_len {
        q.row_mut(t).copy_from_slice(&qk.row(t)[..q_dim]);
    }
    rms_norm_heads(&mut q, &q_ln);
    rope_heads(&mut q, rope, IDX_DIM);

    let n_groups = t_len.div_ceil(IDX_GROUP);
    let mut kc = Mat::zeros(n_groups, IDX_DIM);
    for g in 0..n_groups {
        let row = kc.row_mut(g);
        for t in g * IDX_GROUP..((g + 1) * IDX_GROUP).min(t_len) {
            row.iter_mut()
                .zip(&qk.row(t)[q_dim..])
                .for_each(|(o, k)| *o += k);
        }
        row.iter_mut().for_each(|v| *v /= IDX_GROUP as f32);
        rms_norm(row, &k_ln, IDX_DIM, NormScale::ZeroCentered);
        rope.apply(g * IDX_GROUP, row);
    }

    let inv_sqrt = 1.0 / (IDX_DIM as f32).sqrt();
    let groups = par_map(t_len, |t| {
        let complete = (t + 1) / IDX_GROUP;
        let scores: Vec<f32> = (0..complete)
            .map(|g| {
                let k = kc.row(g);
                let relu_sum: f32 = q
                    .row(t)
                    .chunks_exact(IDX_DIM)
                    .map(|qh| dot(qh, k).max(0.0))
                    .sum();
                relu_sum * inv_sqrt
            })
            .collect();
        select_groups(&scores, IDX_BUDGET_GROUPS)
    });
    Ok(Selection { groups, kc })
}

fn qsa(
    fq: &Fitq,
    layer: usize,
    x: &Mat,
    rope: &Rope,
    tap: &mut dyn FnMut(Tap<'_>),
) -> Result<Mat, String> {
    let p = format!("{MODEL}layers.{layer}.self_attn.");
    let (q_dim, kv_dim) = (QSA_HQ * QSA_D, QSA_HKV * QSA_D);
    let w_q = load(fq, &format!("{p}q_proj.weight"), 2 * q_dim, HIDDEN)?;
    let w_k = load(fq, &format!("{p}k_proj.weight"), kv_dim, HIDDEN)?;
    let w_v = load(fq, &format!("{p}v_proj.weight"), kv_dim, HIDDEN)?;
    let w_o = load(fq, &format!("{p}o_proj.weight"), HIDDEN, q_dim)?;
    let q_nw = vector(fq, &format!("{p}q_norm.weight"), QSA_D)?;
    let k_nw = vector(fq, &format!("{p}k_norm.weight"), QSA_D)?;

    let t_len = x.rows;
    let qg = linear(x, &w_q);
    let mut q = Mat::zeros(t_len, q_dim);
    for t in 0..t_len {
        for (h, pair) in qg.row(t).chunks_exact(2 * QSA_D).enumerate() {
            q.row_mut(t)[h * QSA_D..(h + 1) * QSA_D].copy_from_slice(&pair[..QSA_D]);
        }
    }
    let mut k = linear(x, &w_k);
    let v = linear(x, &w_v);
    rms_norm_heads(&mut q, &q_nw);
    rms_norm_heads(&mut k, &k_nw);
    rope_heads(&mut q, rope, QSA_D);
    rope_heads(&mut k, rope, QSA_D);

    let sel = indexer(fq, layer, x, rope)?;
    tap(Tap::Indexer { layer, sel: &sel });

    let scale = 1.0 / (QSA_D as f32).sqrt();
    let gqa = QSA_HQ / QSA_HKV;
    let rows_per_chunk = 16usize;
    let mut attn = Mat::zeros(t_len, q_dim);
    par_chunks_mut(
        &mut attn.data,
        rows_per_chunk * q_dim,
        |chunk_idx, chunk| {
            let max_kv = IDX_BUDGET + IDX_GROUP - 1;
            let mut kv = Vec::with_capacity(max_kv);
            let mut probs = Vec::with_capacity(max_kv);
            let t0 = chunk_idx * rows_per_chunk;
            for (off, out) in chunk.chunks_exact_mut(q_dim).enumerate() {
                let t = t0 + off;
                kv.clear();
                kv.extend(
                    sel.token_row(t)
                        .into_iter()
                        .filter_map(|i| usize::try_from(i).ok()),
                );
                probs.resize(kv.len(), 0.0);
                let qg_row = qg.row(t);
                for h in 0..QSA_HQ {
                    let span = (h / gqa) * QSA_D..(h / gqa + 1) * QSA_D;
                    let qh = &q.row(t)[h * QSA_D..(h + 1) * QSA_D];
                    for (p, &s) in probs.iter_mut().zip(&kv) {
                        *p = dot(qh, &k.row(s)[span.clone()]) * scale;
                    }
                    softmax_in_place(&mut probs);
                    let oh = &mut out[h * QSA_D..(h + 1) * QSA_D];
                    for (p, &s) in probs.iter().zip(&kv) {
                        oh.iter_mut()
                            .zip(&v.row(s)[span.clone()])
                            .for_each(|(o, v)| *o += p * v);
                    }
                    let gate_h = &qg_row[h * 2 * QSA_D + QSA_D..(h + 1) * 2 * QSA_D];
                    oh.iter_mut()
                        .zip(gate_h)
                        .for_each(|(o, g)| *o *= sigmoid(*g));
                }
            }
        },
    );
    let out = linear(&attn, &w_o);
    tap(Tap::QsaAttnOut { layer, out: &out });
    Ok(out)
}

fn expert_ffn(fq: &Fitq, p: &str, e: usize, x: &Mat) -> Result<Mat, String> {
    let w_gu = load(
        fq,
        &format!("{p}experts.{e}.gate_up"),
        2 * MOE_INTER,
        HIDDEN,
    )?;
    let w_dn = load(fq, &format!("{p}experts.{e}.down"), HIDDEN, MOE_INTER)?;
    let gu = linear_serial(x, &w_gu);
    let mut act = Mat::zeros(x.rows, MOE_INTER);
    for t in 0..x.rows {
        let (g, u) = gu.row(t).split_at(MOE_INTER);
        act.row_mut(t)
            .iter_mut()
            .zip(g.iter().zip(u))
            .for_each(|(a, (g, u))| *a = silu(*g) * u);
    }
    Ok(linear_serial(&act, &w_dn))
}

fn moe(fq: &Fitq, layer: usize, x: &Mat) -> Result<Mat, String> {
    let p = format!("{MODEL}layers.{layer}.mlp.");
    let w_router = load(fq, &format!("{p}gate.weight"), N_EXPERTS, HIDDEN)?;
    let mut probs = linear(x, &w_router);
    let mut routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); N_EXPERTS];
    for t in 0..x.rows {
        let row = probs.row_mut(t);
        softmax_in_place(row);
        let top: Vec<usize> = argsort_desc(row).into_iter().take(TOP_K).collect();
        let total: f32 = top.iter().map(|&e| row[e]).sum();
        for &e in &top {
            routes[e].push((t, row[e] / total));
        }
    }

    let active: Vec<usize> = (0..N_EXPERTS).filter(|&e| !routes[e].is_empty()).collect();
    let outputs = par_map(active.len(), |i| {
        let e = active[i];
        let mut xe = Mat::zeros(routes[e].len(), HIDDEN);
        for (r, &(t, _)) in routes[e].iter().enumerate() {
            xe.row_mut(r).copy_from_slice(x.row(t));
        }
        expert_ffn(fq, &p, e, &xe)
    });
    let mut out = Mat::zeros(x.rows, HIDDEN);
    for (&e, ye) in active.iter().zip(outputs) {
        let ye = ye?;
        for (r, &(t, w)) in routes[e].iter().enumerate() {
            out.row_mut(t)
                .iter_mut()
                .zip(ye.row(r))
                .for_each(|(o, y)| *o += y * w);
        }
    }

    let w_sg = load(
        fq,
        &format!("{p}shared_expert.gate_proj.weight"),
        MOE_INTER,
        HIDDEN,
    )?;
    let w_su = load(
        fq,
        &format!("{p}shared_expert.up_proj.weight"),
        MOE_INTER,
        HIDDEN,
    )?;
    let w_sd = load(
        fq,
        &format!("{p}shared_expert.down_proj.weight"),
        HIDDEN,
        MOE_INTER,
    )?;
    let w_sgate = load(fq, &format!("{p}shared_expert_gate.weight"), 1, HIDDEN)?;
    let mut act = linear(x, &w_sg);
    let up = linear(x, &w_su);
    act.data
        .iter_mut()
        .zip(&up.data)
        .for_each(|(a, u)| *a = silu(*a) * u);
    let shared = linear(&act, &w_sd);
    let gate = linear(x, &w_sgate);
    for t in 0..x.rows {
        let g = sigmoid(gate.row(t)[0]);
        out.row_mut(t)
            .iter_mut()
            .zip(shared.row(t))
            .for_each(|(o, s)| *o += g * s);
    }
    Ok(out)
}

fn perturb(hidden: &mut Mat, p: Perturb) {
    let mut noise = Gaussian::new(PERTURB_SEED);
    for t in 0..hidden.rows {
        let row = hidden.row_mut(t);
        let rms = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32).sqrt();
        row.iter_mut()
            .for_each(|v| *v += p.rel_rms * rms * noise.sample());
    }
}

pub fn forward(
    fq: &Fitq,
    ids: &[u32],
    perturbation: Option<Perturb>,
    tap: &mut dyn FnMut(Tap<'_>),
) -> Result<Mat, String> {
    let t_len = ids.len();
    let rope = Rope::new(t_len);
    let rows: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    let embed = Mat::from_vec(
        t_len,
        HIDDEN,
        fq.decode_table_rows(&format!("{MODEL}embed_tokens.weight"), &rows)?,
    )?;
    let mut hidden = Mat::zeros(t_len, HC_DIM);
    for t in 0..t_len {
        for stream in hidden.row_mut(t).chunks_exact_mut(HIDDEN) {
            stream.copy_from_slice(embed.row(t));
        }
    }

    for layer in 0..N_LAYERS {
        let lp = format!("{MODEL}layers.{layer}.");
        if layer == PLE_LAYER {
            let ple_out = ple(fq, &hidden, ids)?;
            hidden
                .data
                .iter_mut()
                .zip(&ple_out.data)
                .for_each(|(h, p)| *h += p);
        }

        let ahc = format!("{lp}attn_hyper_connection.");
        let (mixed, normed) = hc_mix(fq, &ahc, &hidden)?;
        let gains = hc_gains(fq, &ahc, &normed)?;
        drop(normed);
        let attn_out = if is_qsa_layer(layer) {
            qsa(fq, layer, &mixed, &rope, tap)?
        } else {
            gdn(fq, layer, &mixed)?
        };
        hc_inject(&mut hidden, &attn_out, &gains);
        if let Some(p) = perturbation.filter(|_| layer == PERTURB_AFTER_LAYER) {
            perturb(&mut hidden, p);
        }
        tap(Tap::AfterAttn {
            layer,
            hidden: &hidden,
        });

        let mhc = format!("{lp}mlp_hyper_connection.");
        let (mixed, normed) = hc_mix(fq, &mhc, &hidden)?;
        let gains = hc_gains(fq, &mhc, &normed)?;
        drop(normed);
        let mlp_out = moe(fq, layer, &mixed)?;
        hc_inject(&mut hidden, &mlp_out, &gains);
        tap(Tap::LayerDone { layer });
    }

    let (final_mix, _) = hc_mix(fq, &format!("{MODEL}hyper_connection_mixer."), &hidden)?;
    Ok(final_mix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::PleHasher;

    #[test]
    fn ngram_rows_match_engine_hasher_across_eos_resets() {
        let eos = 9;
        let mult = [1_000_003, 7_919, 104_729];
        let sizes: [i64; PLE_HEADS] = std::array::from_fn(|h| 1_000 + 37 * h as i64);
        let offs: [i64; PLE_HEADS] = std::array::from_fn(|h| 5_000 * h as i64);
        let ids = [3, 1, 4, 9, 1, 5, 9, 9, 2, 6, 5, 3];
        let ours = ngram_rows(&ids, eos, mult, &sizes, &offs).unwrap();
        let engine = PleHasher::new(mult, sizes, offs, eos).hash_tokens(&ids, false);
        let engine: Vec<usize> = engine.into_iter().map(|r| r as usize).collect();
        assert_eq!(ours, engine);
    }

    #[test]
    fn topk_row_pads_budget_and_masks_unfinished_tail() {
        let single_tail_slot = topk_token_row(&[2, 0], 6, 2, 4);
        assert_eq!(single_tail_slot, [4, 5, 0, 1, 6]);
        let empty_tail_at_group_boundary = topk_token_row(&[1], 5, 2, 4);
        assert_eq!(empty_tail_at_group_boundary, [2, 3, -1, -1, -1]);
        let partial_tail_masks_future_slots = topk_token_row(&[], 9, 4, 4);
        assert_eq!(partial_tail_masks_future_slots, [-1, -1, -1, -1, 8, 9, -1]);
    }

    #[test]
    fn select_groups_keeps_budget_best_first() {
        assert_eq!(select_groups(&[0.5, 2.0, 0.0, 2.0, 1.0], 3), [1, 3, 4]);
        assert_eq!(select_groups(&[0.5, 0.25], 8), [0, 1]);
    }

    #[test]
    fn ple_embeddings_rejects_wrong_shard_width_without_panicking() {
        let tmp = std::env::temp_dir().join(format!("ple_bad_width_{}.fitq", std::process::id()));
        let mut payload = vec![0u8; 512];
        for i in 0..PLE_HEADS {
            payload[64 + i * 8..64 + (i + 1) * 8].copy_from_slice(&1i64.to_le_bytes());
        }
        let p = format!("{MODEL}layers.{PLE_LAYER}.ple.ple_embedding.");
        let hdr = serde_json::json!({
            "format": "FITQ",
            "version": 1,
            "meta": {},
            "tensors": {
                format!("{p}layer_multipliers"): {
                    "kind": "exact", "dtype": "I64", "layer": 1, "role": "meta",
                    "shape": [3], "parts": { "data": [0, 24] }
                },
                format!("{p}ngram_heads_vocab_sizes"): {
                    "kind": "exact", "dtype": "I64", "layer": 1, "role": "meta",
                    "shape": [PLE_HEADS], "parts": { "data": [64, 128] }
                },
                format!("{p}ngram_heads_offsets"): {
                    "kind": "exact", "dtype": "I64", "layer": 1, "role": "meta",
                    "shape": [PLE_HEADS], "parts": { "data": [192, 128] }
                },
                format!("{p}ngram_embedding.shard_0.weight"): {
                    "kind": "int8row", "layer": 1, "role": "embed",
                    "shape": [2, 16], "parts": { "scale": [320, 4], "u8": [384, 32] }
                }
            }
        });
        let mut hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let padded = (16 + hdr_bytes.len()).div_ceil(64) * 64 - 16;
        hdr_bytes.resize(padded, b' ');
        let mut file = Vec::new();
        file.extend_from_slice(crate::fitq::FITQ_MAGIC);
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&hdr_bytes);
        file.extend_from_slice(&payload);
        std::fs::write(&tmp, file).unwrap();
        let fq = Fitq::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert!(ple_embeddings(&fq, &[1, 2]).is_err());
    }
}

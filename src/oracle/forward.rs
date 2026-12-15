use std::collections::BTreeMap;

use crate::fitq::Fitq;
use crate::qwen::PLE_HEADS;
use crate::qwen::geom::{AttnKind, FfnKind, GdnGateAct, PleConfig, QwenGeom, ResidualKind};
use crate::qwen::weights::load_ple_hash_meta_at;

use super::math::{
    Gaussian, Mat, NormScale, argsort_desc, dot, linear, linear_serial, par_chunks_mut, par_map,
    rms_norm_eps, sigmoid, sign_zero_preserving, silu, softmax_in_place, softplus,
};

const HC_STREAMS: usize = 4;
const PLE_CONV_DILATION: usize = 3;
const PLE_CONV_TAPS: usize = 4;
const PERTURB_AFTER_LAYER: usize = 3;
const PERTURB_SEED: u64 = 1234;

pub enum Tap<'a> {
    Embed { hidden: &'a Mat },
    AfterPle { layer: usize, hidden: &'a Mat },
    Indexer { layer: usize, sel: &'a Selection },
    QsaAttnOut { layer: usize, out: &'a Mat },
    AfterAttn { layer: usize, hidden: &'a Mat },
    LayerDone { layer: usize, hidden: &'a Mat },
}

#[derive(Clone, Copy, Debug)]
pub struct Perturb {
    pub rel_rms: f32,
}

pub struct Selection {
    pub groups: Vec<Vec<u32>>,
    pub kc: Mat,
    pub group: usize,
    pub budget: usize,
}

impl Selection {
    pub fn token_row(&self, t: usize) -> Vec<i32> {
        topk_token_row(&self.groups[t], t, self.group, self.budget)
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
    dim: usize,
    cos: Mat,
    sin: Mat,
}

impl Rope {
    fn new(len: usize, dim: usize, theta: f32) -> Self {
        let half = dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / theta.powf((2 * i) as f32 / dim as f32))
            .collect();
        let (mut cos, mut sin) = (Mat::zeros(len, dim), Mat::zeros(len, dim));
        for p in 0..len {
            for (i, f) in inv_freq.iter().enumerate() {
                let angle = p as f32 * f;
                for j in [i, i + half] {
                    cos.row_mut(p)[j] = angle.cos();
                    sin.row_mut(p)[j] = angle.sin();
                }
            }
        }
        Self { dim, cos, sin }
    }

    fn apply(&self, pos: usize, head: &mut [f32]) {
        let (cos, sin) = (self.cos.row(pos), self.sin.row(pos));
        let half = self.dim / 2;
        for i in 0..half {
            let (x1, x2) = (head[i], head[i + half]);
            head[i] = x1 * cos[i] - x2 * sin[i];
            head[i + half] = x2 * cos[i + half] + x1 * sin[i + half];
        }
    }
}

fn hc_mix(
    fq: &Fitq,
    geom: &QwenGeom,
    hc_rank: usize,
    prefix: &str,
    hidden: &Mat,
) -> Result<(Mat, Mat), String> {
    let h = geom.hidden;
    let hc_dim = HC_STREAMS * h;
    let norm_w = vector(fq, &format!("{prefix}hc_norm.weight"), hc_dim)?;
    let w_down = load(
        fq,
        &format!("{prefix}input_mix_weight_down.weight"),
        hc_rank,
        hc_dim,
    )?;
    let w_up = load(
        fq,
        &format!("{prefix}input_mix_weight_up.weight"),
        hc_dim,
        hc_rank,
    )?;

    let mut normed = hidden.clone();
    rms_norm_eps(
        &mut normed.data,
        &norm_w,
        h,
        NormScale::ZeroCentered,
        geom.rms_norm_eps,
    );

    let inv_streams = 1.0 / HC_STREAMS as f32;
    let mut lora = linear(&normed, &w_down);
    lora.data
        .iter_mut()
        .for_each(|v| *v = silu(*v * inv_streams));
    let mut mix_w = linear(&lora, &w_up);
    mix_w.data.iter_mut().for_each(|v| *v = sigmoid(*v));

    let mut mixed = Mat::zeros(hidden.rows, h);
    for t in 0..hidden.rows {
        let (w, n) = (mix_w.row(t), normed.row(t));
        for (d, out) in mixed.row_mut(t).iter_mut().enumerate() {
            let sum: f32 = (0..HC_STREAMS).map(|s| w[s * h + d] * n[s * h + d]).sum();
            *out = sum * inv_streams;
        }
    }
    Ok((mixed, normed))
}

fn hc_gains(fq: &Fitq, geom: &QwenGeom, prefix: &str, normed: &Mat) -> Result<Mat, String> {
    let hc_dim = HC_STREAMS * geom.hidden;
    let w_inj = load(
        fq,
        &format!("{prefix}block_inject_weight.weight"),
        HC_STREAMS,
        hc_dim,
    )?;
    let inv_streams = 1.0 / HC_STREAMS as f32;
    let mut gains = linear(normed, &w_inj);
    gains
        .data
        .iter_mut()
        .for_each(|v| *v = 2.0 * sigmoid(*v * inv_streams));
    Ok(gains)
}

fn hc_inject(hidden: &mut Mat, sub_out: &Mat, gains: &Mat, h: usize) {
    for t in 0..hidden.rows {
        let (out, g) = (sub_out.row(t), gains.row(t));
        for (s, stream) in hidden.row_mut(t).chunks_exact_mut(h).enumerate() {
            stream
                .iter_mut()
                .zip(out)
                .for_each(|(hv, o)| *hv += o * g[s]);
        }
    }
}

fn rms_norm_sublayer(
    fq: &Fitq,
    geom: &QwenGeom,
    weight_name: &str,
    hidden: &Mat,
) -> Result<Mat, String> {
    let nw = vector(fq, weight_name, geom.hidden)?;
    let mut out = hidden.clone();
    rms_norm_eps(
        &mut out.data,
        &nw,
        geom.hidden,
        NormScale::ZeroCentered,
        geom.rms_norm_eps,
    );
    Ok(out)
}

fn add_residual(hidden: &mut Mat, sub_out: &Mat) {
    hidden
        .data
        .iter_mut()
        .zip(&sub_out.data)
        .for_each(|(h, o)| *h += *o);
}

fn causal_conv_silu(x: &Mat, w: &Mat, dilation: usize) -> Mat {
    let taps = w.cols;
    let mut out = Mat::zeros(x.rows, x.cols);
    for k in 0..taps {
        let shift = (taps - 1 - k) * dilation;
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

fn ple_embeddings(
    fq: &Fitq,
    geom: &QwenGeom,
    ple_cfg: PleConfig,
    ids: &[u32],
) -> Result<Mat, String> {
    if ple_cfg.n_heads != PLE_HEADS {
        return Err(format!(
            "PLE oracle supports {PLE_HEADS} heads, got {}",
            ple_cfg.n_heads
        ));
    }
    let meta = load_ple_hash_meta_at(fq, &geom.tensor_prefix, ple_cfg.layer)?;
    let rows = ngram_rows(
        ids,
        i64::from(geom.eos_token_id),
        meta.mult,
        &meta.sizes,
        &meta.offs,
    )?;
    let mut by_shard: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (slot, &row) in rows.iter().enumerate() {
        by_shard
            .entry(row / ple_cfg.shard_rows)
            .or_default()
            .push((slot, row % ple_cfg.shard_rows));
    }
    let ple_dim = ple_cfg.embed_dim / ple_cfg.n_heads;
    let mut emb = Mat::zeros(ids.len(), ple_cfg.embed_dim);
    for (shard, slots) in by_shard {
        let name = format!(
            "{}layers.{}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight",
            geom.tensor_prefix, ple_cfg.layer
        );
        let local: Vec<usize> = slots.iter().map(|&(_, r)| r).collect();
        let vals = fq.decode_table_rows(&name, &local)?;
        let shard_mat =
            Mat::from_vec(slots.len(), ple_dim, vals).map_err(|e| format!("{name}: {e}"))?;
        for (i, &(slot, _)) in slots.iter().enumerate() {
            emb.data[slot * ple_dim..(slot + 1) * ple_dim].copy_from_slice(shard_mat.row(i));
        }
    }
    Ok(emb)
}

fn ple(
    fq: &Fitq,
    geom: &QwenGeom,
    ple_cfg: PleConfig,
    hidden: &Mat,
    ids: &[u32],
) -> Result<Mat, String> {
    let h = geom.hidden;
    let hc_dim = geom.hc_dim();
    let streams = geom.hc_streams();
    let p = format!("{}layers.{}.ple.", geom.tensor_prefix, ple_cfg.layer);
    let emb = ple_embeddings(fq, geom, ple_cfg, ids)?;
    let w_key = load(
        fq,
        &format!("{p}key_proj.weight"),
        hc_dim,
        ple_cfg.embed_dim,
    )?;
    let w_val = load(fq, &format!("{p}value_proj.weight"), h, ple_cfg.embed_dim)?;
    let n_key = vector(fq, &format!("{p}norm_key.weight"), hc_dim)?;
    let n_qry = vector(fq, &format!("{p}norm_query.weight"), hc_dim)?;
    let n_conv = vector(fq, &format!("{p}norm_conv.weight"), hc_dim)?;
    let conv_w = load(fq, &format!("{p}conv1d.weight"), hc_dim, PLE_CONV_TAPS)?;

    let mut key = linear(&emb, &w_key);
    rms_norm_eps(
        &mut key.data,
        &n_key,
        h,
        NormScale::ZeroCentered,
        geom.rms_norm_eps,
    );
    let val = linear(&emb, &w_val);
    let mut qry = hidden.clone();
    rms_norm_eps(
        &mut qry.data,
        &n_qry,
        h,
        NormScale::ZeroCentered,
        geom.rms_norm_eps,
    );

    let inv_sqrt = 1.0 / (h as f32).sqrt();
    let mut gated = Mat::zeros(hidden.rows, hc_dim);
    for t in 0..hidden.rows {
        for s in 0..streams {
            let span = s * h..(s + 1) * h;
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
    rms_norm_eps(
        &mut gv_norm.data,
        &n_conv,
        h,
        NormScale::ZeroCentered,
        geom.rms_norm_eps,
    );
    let conv = causal_conv_silu(&gv_norm, &conv_w, PLE_CONV_DILATION);
    gated
        .data
        .iter_mut()
        .zip(&conv.data)
        .for_each(|(g, c)| *g += c);
    Ok(gated)
}

fn delta_rule_head(q: &Mat, k: &Mat, v: &Mat, decay: &[f32], beta: &[f32], d: usize) -> Mat {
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

fn gdn(fq: &Fitq, geom: &QwenGeom, layer: usize, x: &Mat) -> Result<Mat, String> {
    let h = geom.hidden;
    let hk = geom.gdn_hk;
    let hv = geom.gdn_hv;
    let d = geom.gdn_d;
    let p = format!("{}layers.{layer}.linear_attn.", geom.tensor_prefix);
    let (qk_dim, v_dim) = (hk * d, hv * d);
    let conv_dim = 2 * qk_dim + v_dim;
    let w_qkv = load(fq, &format!("{p}in_proj_qkv.weight"), conv_dim, h)?;
    let w_z = load(fq, &format!("{p}in_proj_z.weight"), v_dim, h)?;
    let w_a = load(fq, &format!("{p}in_proj_a.weight"), hv, h)?;
    let w_b = load(fq, &format!("{p}in_proj_b.weight"), hv, h)?;
    let conv_w = load(fq, &format!("{p}conv1d.weight"), conv_dim, geom.gdn_conv_k)?;
    let a_log = vector(fq, &format!("{p}A_log"), hv)?;
    let dt_bias = vector(fq, &format!("{p}dt_bias"), hv)?;
    let norm_w = vector(fq, &format!("{p}norm.weight"), d)?;
    let w_out = load(fq, &format!("{p}out_proj.weight"), h, v_dim)?;

    let t_len = x.rows;
    let conv = causal_conv_silu(&linear(x, &w_qkv), &conv_w, 1);
    let z = linear(x, &w_z);
    let a = linear(x, &w_a);
    let b = linear(x, &w_b);

    let rep = hv / hk;
    let head_slice = |off: usize, head: usize, scale: Option<f32>| -> Mat {
        let mut m = Mat::zeros(t_len, d);
        for t in 0..t_len {
            let src = &conv.row(t)[off + head * d..off + (head + 1) * d];
            let dst = m.row_mut(t);
            dst.copy_from_slice(src);
            if let Some(s) = scale {
                let inv = 1.0 / (dst.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
                dst.iter_mut().for_each(|v| *v *= inv * s);
            }
        }
        m
    };
    let q_scale = 1.0 / (d as f32).sqrt();
    let heads = par_map(hv, |head| {
        let q = head_slice(0, head / rep, Some(q_scale));
        let k = head_slice(qk_dim, head / rep, Some(1.0));
        let v = head_slice(2 * qk_dim, head, None);
        let beta: Vec<f32> = (0..t_len).map(|t| sigmoid(b.row(t)[head])).collect();
        let decay: Vec<f32> = (0..t_len)
            .map(|t| (-a_log[head].exp() * softplus(a.row(t)[head] + dt_bias[head])).exp())
            .collect();
        delta_rule_head(&q, &k, &v, &decay, &beta, d)
    });

    let mut core = Mat::zeros(t_len, v_dim);
    for (head, hmat) in heads.iter().enumerate() {
        for t in 0..t_len {
            core.row_mut(t)[head * d..(head + 1) * d].copy_from_slice(hmat.row(t));
        }
    }
    rms_norm_eps(
        &mut core.data,
        &norm_w,
        d,
        NormScale::Plain,
        geom.rms_norm_eps,
    );
    match geom.gdn_gate_act {
        GdnGateAct::Sigmoid => core
            .data
            .iter_mut()
            .zip(&z.data)
            .for_each(|(c, z)| *c *= sigmoid(*z)),
        GdnGateAct::Silu => core
            .data
            .iter_mut()
            .zip(&z.data)
            .for_each(|(c, z)| *c *= silu(*z)),
    }
    Ok(linear(&core, &w_out))
}

fn rms_norm_heads(m: &mut Mat, w: &[f32], eps: f32) {
    rms_norm_eps(&mut m.data, w, w.len(), NormScale::ZeroCentered, eps);
}

fn rope_heads(m: &mut Mat, rope: &Rope, head_dim: usize) {
    for t in 0..m.rows {
        for head in m.row_mut(t).chunks_exact_mut(head_dim) {
            rope.apply(t, head);
        }
    }
}

#[derive(Clone, Copy)]
struct QsaCfg {
    idx_hq: usize,
    idx_dim: usize,
    idx_group: usize,
    idx_budget: usize,
}

fn indexer(
    fq: &Fitq,
    geom: &QwenGeom,
    layer: usize,
    x: &Mat,
    rope: &Rope,
    cfg: QsaCfg,
) -> Result<Selection, String> {
    let QsaCfg {
        idx_hq,
        idx_dim,
        idx_group,
        idx_budget,
    } = cfg;
    let p = format!("{}layers.{layer}.self_attn.indexer.", geom.tensor_prefix);
    let q_dim = idx_hq * idx_dim;
    let w_qk = load(
        fq,
        &format!("{p}index_qk_proj.weight"),
        q_dim + idx_dim,
        geom.hidden,
    )?;
    let q_ln = vector(fq, &format!("{p}q_layernorm.weight"), idx_dim)?;
    let k_ln = vector(fq, &format!("{p}k_layernorm.weight"), idx_dim)?;

    let t_len = x.rows;
    let qk = linear(x, &w_qk);
    let mut q = Mat::zeros(t_len, q_dim);
    for t in 0..t_len {
        q.row_mut(t).copy_from_slice(&qk.row(t)[..q_dim]);
    }
    rms_norm_heads(&mut q, &q_ln, geom.rms_norm_eps);
    rope_heads(&mut q, rope, idx_dim);

    let n_groups = t_len.div_ceil(idx_group);
    let mut kc = Mat::zeros(n_groups, idx_dim);
    for g in 0..n_groups {
        let row = kc.row_mut(g);
        for t in g * idx_group..((g + 1) * idx_group).min(t_len) {
            row.iter_mut()
                .zip(&qk.row(t)[q_dim..])
                .for_each(|(o, k)| *o += k);
        }
        row.iter_mut().for_each(|v| *v /= idx_group as f32);
        rms_norm_eps(
            row,
            &k_ln,
            idx_dim,
            NormScale::ZeroCentered,
            geom.rms_norm_eps,
        );
        rope.apply(g * idx_group, row);
    }

    let inv_sqrt = 1.0 / (idx_dim as f32).sqrt();
    let budget_groups = idx_budget / idx_group;
    let groups = par_map(t_len, |t| {
        let complete = (t + 1) / idx_group;
        let scores: Vec<f32> = (0..complete)
            .map(|g| {
                let k = kc.row(g);
                let relu_sum: f32 = q
                    .row(t)
                    .chunks_exact(idx_dim)
                    .map(|qh| dot(qh, k).max(0.0))
                    .sum();
                relu_sum * inv_sqrt
            })
            .collect();
        select_groups(&scores, budget_groups)
    });
    Ok(Selection {
        groups,
        kc,
        group: idx_group,
        budget: idx_budget,
    })
}

fn full_attn(
    fq: &Fitq,
    geom: &QwenGeom,
    layer: usize,
    x: &Mat,
    rope: &Rope,
    tap: &mut dyn FnMut(Tap<'_>),
) -> Result<Mat, String> {
    let h = geom.hidden;
    let hq = geom.hq;
    let hkv = geom.hkv;
    let hd = geom.head_dim;
    let p = format!("{}layers.{layer}.self_attn.", geom.tensor_prefix);
    let (q_dim, kv_dim) = (hq * hd, hkv * hd);
    let w_q = load(fq, &format!("{p}q_proj.weight"), 2 * q_dim, h)?;
    let w_k = load(fq, &format!("{p}k_proj.weight"), kv_dim, h)?;
    let w_v = load(fq, &format!("{p}v_proj.weight"), kv_dim, h)?;
    let w_o = load(fq, &format!("{p}o_proj.weight"), h, q_dim)?;
    let q_nw = vector(fq, &format!("{p}q_norm.weight"), hd)?;
    let k_nw = vector(fq, &format!("{p}k_norm.weight"), hd)?;

    let t_len = x.rows;
    let qg = linear(x, &w_q);
    let mut q = Mat::zeros(t_len, q_dim);
    for t in 0..t_len {
        for (head, pair) in qg.row(t).chunks_exact(2 * hd).enumerate() {
            q.row_mut(t)[head * hd..(head + 1) * hd].copy_from_slice(&pair[..hd]);
        }
    }
    let mut k = linear(x, &w_k);
    let v = linear(x, &w_v);
    rms_norm_heads(&mut q, &q_nw, geom.rms_norm_eps);
    rms_norm_heads(&mut k, &k_nw, geom.rms_norm_eps);
    rope_heads(&mut q, rope, hd);
    rope_heads(&mut k, rope, hd);

    let sel = match geom.attn {
        AttnKind::Qsa {
            budget,
            idx_hq,
            idx_dim,
            idx_group,
        } => {
            let s = indexer(
                fq,
                geom,
                layer,
                x,
                rope,
                QsaCfg {
                    idx_hq,
                    idx_dim,
                    idx_group,
                    idx_budget: budget,
                },
            )?;
            tap(Tap::Indexer { layer, sel: &s });
            Some(s)
        }
        AttnKind::DenseGqa => None,
    };

    let scale = 1.0 / (hd as f32).sqrt();
    let gqa = hq / hkv;
    let rows_per_chunk = 16usize;
    let mut attn = Mat::zeros(t_len, q_dim);
    par_chunks_mut(
        &mut attn.data,
        rows_per_chunk * q_dim,
        |chunk_idx, chunk| {
            let mut kv = Vec::<usize>::new();
            let mut probs = Vec::<f32>::new();
            let t0 = chunk_idx * rows_per_chunk;
            for (off, out) in chunk.chunks_exact_mut(q_dim).enumerate() {
                let t = t0 + off;
                kv.clear();
                if let Some(ref s) = sel {
                    kv.extend(
                        s.token_row(t)
                            .into_iter()
                            .filter_map(|i| usize::try_from(i).ok()),
                    );
                } else {
                    kv.extend(0..=t);
                }
                probs.resize(kv.len(), 0.0);
                let qg_row = qg.row(t);
                for head in 0..hq {
                    let span = (head / gqa) * hd..(head / gqa + 1) * hd;
                    let qh = &q.row(t)[head * hd..(head + 1) * hd];
                    for (pr, &s) in probs.iter_mut().zip(&kv) {
                        *pr = dot(qh, &k.row(s)[span.clone()]) * scale;
                    }
                    softmax_in_place(&mut probs);
                    let oh = &mut out[head * hd..(head + 1) * hd];
                    for (pr, &s) in probs.iter().zip(&kv) {
                        oh.iter_mut()
                            .zip(&v.row(s)[span.clone()])
                            .for_each(|(o, vv)| *o += pr * vv);
                    }
                    let gate_h = &qg_row[head * 2 * hd + hd..(head + 1) * 2 * hd];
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

fn expert_ffn(
    fq: &Fitq,
    p: &str,
    e: usize,
    hidden: usize,
    moe_inter: usize,
    x: &Mat,
) -> Result<Mat, String> {
    let w_gu = load(
        fq,
        &format!("{p}experts.{e}.gate_up"),
        2 * moe_inter,
        hidden,
    )?;
    let w_dn = load(fq, &format!("{p}experts.{e}.down"), hidden, moe_inter)?;
    let gu = linear_serial(x, &w_gu);
    let mut act = Mat::zeros(x.rows, moe_inter);
    for t in 0..x.rows {
        let (g, u) = gu.row(t).split_at(moe_inter);
        act.row_mut(t)
            .iter_mut()
            .zip(g.iter().zip(u))
            .for_each(|(a, (g, u))| *a = silu(*g) * u);
    }
    Ok(linear_serial(&act, &w_dn))
}

#[derive(Clone, Copy)]
struct MoeCfg {
    n_experts: usize,
    top_k: usize,
    moe_inter: usize,
    shared_inter: usize,
}

fn moe(fq: &Fitq, geom: &QwenGeom, layer: usize, x: &Mat, cfg: MoeCfg) -> Result<Mat, String> {
    let MoeCfg {
        n_experts,
        top_k,
        moe_inter,
        shared_inter,
    } = cfg;
    let h = geom.hidden;
    let p = format!("{}layers.{layer}.mlp.", geom.tensor_prefix);
    let w_router = load(fq, &format!("{p}gate.weight"), n_experts, h)?;
    let mut probs = linear(x, &w_router);
    let mut routes: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_experts];
    for t in 0..x.rows {
        let row = probs.row_mut(t);
        softmax_in_place(row);
        let top: Vec<usize> = argsort_desc(row).into_iter().take(top_k).collect();
        let total: f32 = top.iter().map(|&e| row[e]).sum();
        for &e in &top {
            routes[e].push((t, row[e] / total));
        }
    }

    let active: Vec<usize> = (0..n_experts).filter(|&e| !routes[e].is_empty()).collect();
    let outputs = par_map(active.len(), |i| {
        let e = active[i];
        let mut xe = Mat::zeros(routes[e].len(), h);
        for (r, &(t, _)) in routes[e].iter().enumerate() {
            xe.row_mut(r).copy_from_slice(x.row(t));
        }
        expert_ffn(fq, &p, e, h, moe_inter, &xe)
    });
    let mut out = Mat::zeros(x.rows, h);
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
        shared_inter,
        h,
    )?;
    let w_su = load(
        fq,
        &format!("{p}shared_expert.up_proj.weight"),
        shared_inter,
        h,
    )?;
    let w_sd = load(
        fq,
        &format!("{p}shared_expert.down_proj.weight"),
        h,
        shared_inter,
    )?;
    let w_sgate = load(fq, &format!("{p}shared_expert_gate.weight"), 1, h)?;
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

fn dense_swiglu(
    fq: &Fitq,
    geom: &QwenGeom,
    layer: usize,
    x: &Mat,
    inter: usize,
) -> Result<Mat, String> {
    let h = geom.hidden;
    let p = format!("{}layers.{layer}.mlp.", geom.tensor_prefix);
    let w_gate = load(fq, &format!("{p}gate_proj.weight"), inter, h)?;
    let w_up = load(fq, &format!("{p}up_proj.weight"), inter, h)?;
    let w_down = load(fq, &format!("{p}down_proj.weight"), h, inter)?;
    let mut act = linear(x, &w_gate);
    let up = linear(x, &w_up);
    act.data
        .iter_mut()
        .zip(&up.data)
        .for_each(|(g, u)| *g = silu(*g) * u);
    Ok(linear(&act, &w_down))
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
    geom: &QwenGeom,
    ids: &[u32],
    perturbation: Option<Perturb>,
    tap: &mut dyn FnMut(Tap<'_>),
) -> Result<Mat, String> {
    let t_len = ids.len();
    let h = geom.hidden;
    let rope = Rope::new(t_len, geom.rotary_dim, geom.rope_theta);
    let rows: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    let embed = Mat::from_vec(
        t_len,
        h,
        fq.decode_table_rows(&format!("{}embed_tokens.weight", geom.tensor_prefix), &rows)?,
    )?;
    tap(Tap::Embed { hidden: &embed });

    let mut hidden = Mat::zeros(t_len, geom.hc_dim());
    for t in 0..t_len {
        for stream in hidden.row_mut(t).chunks_exact_mut(h) {
            stream.copy_from_slice(embed.row(t));
        }
    }

    for layer in 0..geom.n_layers {
        let lp = format!("{}layers.{layer}.", geom.tensor_prefix);
        if let Some(ple_cfg) = geom.ple.filter(|p| p.layer == layer) {
            let ple_out = ple(fq, geom, ple_cfg, &hidden, ids)?;
            add_residual(&mut hidden, &ple_out);
            tap(Tap::AfterPle {
                layer,
                hidden: &hidden,
            });
        }

        match geom.residual {
            ResidualKind::HyperConn4 { rank } => {
                let ahc = format!("{lp}attn_hyper_connection.");
                let (mixed, normed) = hc_mix(fq, geom, rank, &ahc, &hidden)?;
                let gains = hc_gains(fq, geom, &ahc, &normed)?;
                drop(normed);
                let attn_out = if geom.is_full_attn(layer) {
                    full_attn(fq, geom, layer, &mixed, &rope, tap)?
                } else {
                    gdn(fq, geom, layer, &mixed)?
                };
                hc_inject(&mut hidden, &attn_out, &gains, h);
            }
            ResidualKind::RmsNorm => {
                let mixed =
                    rms_norm_sublayer(fq, geom, &format!("{lp}input_layernorm.weight"), &hidden)?;
                let attn_out = if geom.is_full_attn(layer) {
                    full_attn(fq, geom, layer, &mixed, &rope, tap)?
                } else {
                    gdn(fq, geom, layer, &mixed)?
                };
                add_residual(&mut hidden, &attn_out);
            }
        }
        if let Some(p) = perturbation.filter(|_| layer == PERTURB_AFTER_LAYER) {
            perturb(&mut hidden, p);
        }
        tap(Tap::AfterAttn {
            layer,
            hidden: &hidden,
        });

        match geom.residual {
            ResidualKind::HyperConn4 { rank } => {
                let mhc = format!("{lp}mlp_hyper_connection.");
                let (mixed, normed) = hc_mix(fq, geom, rank, &mhc, &hidden)?;
                let gains = hc_gains(fq, geom, &mhc, &normed)?;
                drop(normed);
                let mlp_out = match geom.ffn {
                    FfnKind::Moe {
                        n_experts,
                        top_k,
                        moe_inter,
                        shared_inter,
                    } => moe(
                        fq,
                        geom,
                        layer,
                        &mixed,
                        MoeCfg {
                            n_experts,
                            top_k,
                            moe_inter,
                            shared_inter,
                        },
                    )?,
                    FfnKind::DenseSwiGlu { inter } => dense_swiglu(fq, geom, layer, &mixed, inter)?,
                };
                hc_inject(&mut hidden, &mlp_out, &gains, h);
            }
            ResidualKind::RmsNorm => {
                let mixed = rms_norm_sublayer(
                    fq,
                    geom,
                    &format!("{lp}post_attention_layernorm.weight"),
                    &hidden,
                )?;
                let mlp_out = match geom.ffn {
                    FfnKind::Moe {
                        n_experts,
                        top_k,
                        moe_inter,
                        shared_inter,
                    } => moe(
                        fq,
                        geom,
                        layer,
                        &mixed,
                        MoeCfg {
                            n_experts,
                            top_k,
                            moe_inter,
                            shared_inter,
                        },
                    )?,
                    FfnKind::DenseSwiGlu { inter } => dense_swiglu(fq, geom, layer, &mixed, inter)?,
                };
                add_residual(&mut hidden, &mlp_out);
            }
        }
        tap(Tap::LayerDone {
            layer,
            hidden: &hidden,
        });
    }

    let final_mix = match geom.residual {
        ResidualKind::HyperConn4 { rank } => {
            hc_mix(
                fq,
                geom,
                rank,
                &format!("{}hyper_connection_mixer.", geom.tensor_prefix),
                &hidden,
            )?
            .0
        }
        ResidualKind::RmsNorm => rms_norm_sublayer(
            fq,
            geom,
            &format!("{}norm.weight", geom.tensor_prefix),
            &hidden,
        )?,
    };
    Ok(final_mix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen::geom::PlePlacement;
    use crate::qwen::{PLE_LAYER, PleHasher};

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
        let prefix = "model.language_model.";
        let p = format!("{prefix}layers.{PLE_LAYER}.ple.ple_embedding.");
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

        let ple_cfg = PleConfig {
            layer: PLE_LAYER,
            embed_dim: 2048,
            n_heads: PLE_HEADS,
            n_shards: 1,
            shard_rows: 16384,
            placement: PlePlacement::Vram,
        };
        let geom = QwenGeom {
            model_type: "qwen4_exp".into(),
            tensor_prefix: prefix.into(),
            n_layers: 40,
            hidden: 2048,
            vocab: 248320,
            rms_norm_eps: 1e-6,
            eos_token_id: 248044,
            residual: ResidualKind::HyperConn4 { rank: 256 },
            layer_is_full_attn: vec![false; 40],
            attn: AttnKind::DenseGqa,
            hq: 16,
            hkv: 2,
            head_dim: 256,
            rotary_dim: 64,
            rope_theta: 1e7,
            gdn_hk: 16,
            gdn_hv: 32,
            gdn_d: 128,
            gdn_conv_k: 4,
            gdn_gate_act: GdnGateAct::Sigmoid,
            ffn: FfnKind::DenseSwiGlu { inter: 1024 },
            ple: Some(ple_cfg),
        };
        assert!(ple_embeddings(&fq, &geom, ple_cfg, &[1, 2]).is_err());
    }

    #[test]
    fn dense_rmsnorm_oracle_runs_gdn_and_dense_gqa_layers() {
        let tmp = std::env::temp_dir().join(format!("dense_oracle_{}.fitq", std::process::id()));
        let prefix = "model.language_model.";
        let h = 16usize;
        let hd = 8usize;
        let hq = 2usize;
        let hkv = 1usize;
        let gdn_hk = 2usize;
        let gdn_hv = 2usize;
        let gdn_d = 4usize;
        let conv_dim = (2 * gdn_hk + gdn_hv) * gdn_d; // 24
        let inter = 16usize;
        let vocab = 8usize;

        let mut payload = Vec::<u8>::new();
        let mut tensors = serde_json::Map::new();

        let align64 = |buf: &mut Vec<u8>| {
            let rem = buf.len() % 64;
            if rem != 0 {
                buf.resize(buf.len() + (64 - rem), 0);
            }
        };

        // embed_tokens as int8row [vocab, h]
        {
            align64(&mut payload);
            let scale_off = payload.len();
            let one_f16: u16 = 0x3c00; // 1.0f16
            for _ in 0..vocab {
                payload.extend_from_slice(&one_f16.to_le_bytes());
            }
            align64(&mut payload);
            let u8_off = payload.len();
            for r in 0..vocab {
                for c in 0..h {
                    let v = 128u8.wrapping_add(((r + c) % 5) as u8);
                    payload.push(v);
                }
            }
            tensors.insert(
                format!("{prefix}embed_tokens.weight"),
                serde_json::json!({
                    "kind": "int8row",
                    "layer": -1,
                    "role": "embed",
                    "shape": [vocab, h],
                    "parts": { "scale": [scale_off, vocab * 2], "u8": [u8_off, vocab * h] }
                }),
            );
        }

        let mut add_bf16 = |name: String, shape: Vec<usize>, val: f32| {
            align64(&mut payload);
            let n: usize = shape.iter().product();
            let off = payload.len();
            let bits = (val.to_bits() >> 16) as u16;
            for _ in 0..n {
                payload.extend_from_slice(&bits.to_le_bytes());
            }
            tensors.insert(
                name,
                serde_json::json!({
                    "kind": "exact",
                    "dtype": "BF16",
                    "layer": -1,
                    "role": "test",
                    "shape": shape,
                    "parts": { "data": [off, n * 2] }
                }),
            );
        };

        // Layer 0: GDN + DenseSwiGlu
        let l0 = format!("{prefix}layers.0.");
        add_bf16(format!("{l0}input_layernorm.weight"), vec![h], 0.0);
        add_bf16(
            format!("{l0}linear_attn.in_proj_qkv.weight"),
            vec![conv_dim, h],
            0.05,
        );
        add_bf16(
            format!("{l0}linear_attn.in_proj_z.weight"),
            vec![gdn_hv * gdn_d, h],
            0.05,
        );
        add_bf16(
            format!("{l0}linear_attn.in_proj_a.weight"),
            vec![gdn_hv, h],
            0.05,
        );
        add_bf16(
            format!("{l0}linear_attn.in_proj_b.weight"),
            vec![gdn_hv, h],
            0.05,
        );
        add_bf16(
            format!("{l0}linear_attn.conv1d.weight"),
            vec![conv_dim, 4],
            0.1,
        );
        add_bf16(format!("{l0}linear_attn.A_log"), vec![gdn_hv], 0.0);
        add_bf16(format!("{l0}linear_attn.dt_bias"), vec![gdn_hv], 0.0);
        add_bf16(format!("{l0}linear_attn.norm.weight"), vec![gdn_d], 1.0);
        add_bf16(
            format!("{l0}linear_attn.out_proj.weight"),
            vec![h, gdn_hv * gdn_d],
            0.05,
        );
        add_bf16(format!("{l0}post_attention_layernorm.weight"), vec![h], 0.0);
        add_bf16(format!("{l0}mlp.gate_proj.weight"), vec![inter, h], 0.05);
        add_bf16(format!("{l0}mlp.up_proj.weight"), vec![inter, h], 0.05);
        add_bf16(format!("{l0}mlp.down_proj.weight"), vec![h, inter], 0.05);

        // Layer 1: DenseGqa + DenseSwiGlu
        let l1 = format!("{prefix}layers.1.");
        add_bf16(format!("{l1}input_layernorm.weight"), vec![h], 0.0);
        add_bf16(
            format!("{l1}self_attn.q_proj.weight"),
            vec![2 * hq * hd, h],
            0.05,
        );
        add_bf16(
            format!("{l1}self_attn.k_proj.weight"),
            vec![hkv * hd, h],
            0.05,
        );
        add_bf16(
            format!("{l1}self_attn.v_proj.weight"),
            vec![hkv * hd, h],
            0.05,
        );
        add_bf16(
            format!("{l1}self_attn.o_proj.weight"),
            vec![h, hq * hd],
            0.05,
        );
        add_bf16(format!("{l1}self_attn.q_norm.weight"), vec![hd], 0.0);
        add_bf16(format!("{l1}self_attn.k_norm.weight"), vec![hd], 0.0);
        add_bf16(format!("{l1}post_attention_layernorm.weight"), vec![h], 0.0);
        add_bf16(format!("{l1}mlp.gate_proj.weight"), vec![inter, h], 0.05);
        add_bf16(format!("{l1}mlp.up_proj.weight"), vec![inter, h], 0.05);
        add_bf16(format!("{l1}mlp.down_proj.weight"), vec![h, inter], 0.05);

        // Final norm
        add_bf16(format!("{prefix}norm.weight"), vec![h], 0.0);

        let hdr = serde_json::json!({
            "format": "FITQ",
            "version": 1,
            "meta": {},
            "tensors": tensors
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

        let geom = QwenGeom {
            model_type: "qwen3_5".into(),
            tensor_prefix: prefix.into(),
            n_layers: 2,
            hidden: h,
            vocab,
            rms_norm_eps: 1e-6,
            eos_token_id: 7,
            residual: ResidualKind::RmsNorm,
            layer_is_full_attn: vec![false, true],
            attn: AttnKind::DenseGqa,
            hq,
            hkv,
            head_dim: hd,
            rotary_dim: 4,
            rope_theta: 1e7,
            gdn_hk,
            gdn_hv,
            gdn_d,
            gdn_conv_k: 4,
            gdn_gate_act: GdnGateAct::Silu,
            ffn: FfnKind::DenseSwiGlu { inter },
            ple: None,
        };

        let mut seen = Vec::new();
        let final_mix = forward(&fq, &geom, &[1, 2, 3], None, &mut |tap| match tap {
            Tap::Embed { .. } => seen.push("embed"),
            Tap::AfterAttn { layer, .. } => seen.push(if layer == 0 { "a0" } else { "a1" }),
            Tap::LayerDone { layer, .. } => seen.push(if layer == 0 { "l0" } else { "l1" }),
            _ => {}
        })
        .expect("dense oracle forward");
        assert_eq!(final_mix.rows, 3);
        assert_eq!(final_mix.cols, h);
        assert!(final_mix.data.iter().all(|v| v.is_finite()));
        assert!(final_mix.data.iter().any(|&v| v.abs() > 1e-6));
        assert_eq!(seen, ["embed", "a0", "l0", "a1", "l1"]);
    }
}

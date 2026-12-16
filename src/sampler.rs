//! Host-side token sampling: top-k → top-p → min-p → temperature, then a seeded draw.
//! Temperature 0 is greedy and never reaches this module (the argmax runs on the card).

#[derive(Clone, Debug)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
}

impl SampleParams {
    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }
}

/// SplitMix64: tiny, seedable, good enough for sampling.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub fn sample(logits: &[f32], p: &SampleParams, rng: &mut Rng) -> u32 {
    let k = if p.top_k == 0 {
        logits.len()
    } else {
        p.top_k.min(logits.len())
    };
    let mut cand: Vec<(u32, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .map(|(i, v)| (i as u32, v))
        .collect();
    let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
    if k < cand.len() {
        cand.select_nth_unstable_by(k - 1, cmp);
        cand.truncate(k);
    }
    cand.sort_unstable_by(cmp);

    let softmax = |c: &[(u32, f32)], t: f32| -> Vec<f64> {
        let max = c[0].1 as f64;
        let w: Vec<f64> = c
            .iter()
            .map(|&(_, v)| ((v as f64 - max) / t as f64).exp())
            .collect();
        let s: f64 = w.iter().sum();
        w.into_iter().map(|x| x / s).collect()
    };
    let probs = softmax(&cand, 1.0);
    let mut keep = cand.len();
    if p.top_p < 1.0 {
        let mut cum = 0.0;
        for (i, pr) in probs.iter().enumerate() {
            cum += pr;
            if cum >= p.top_p as f64 {
                keep = i + 1;
                break;
            }
        }
    }
    if p.min_p > 0.0 {
        let floor = probs[0] * p.min_p as f64;
        keep = keep.min(probs.iter().take_while(|&&pr| pr >= floor).count().max(1));
    }
    cand.truncate(keep);

    let probs = softmax(&cand, p.temperature);
    let r = rng.next_f64();
    let mut cum = 0.0;
    for (c, pr) in cand.iter().zip(&probs) {
        cum += pr;
        if r < cum {
            return c.0;
        }
    }
    cand[cand.len() - 1].0
}

/// Sample from descending top-`K` `(token_id, logit)` candidates plus exact full-vocabulary
/// `(global_max, global_sum_exp)` computed on GPU. Returns `None` without advancing `rng` if
/// `top_k == 0` and neither `top_p` nor `min_p` finishes inside `cand`, letting the caller fall
/// back cleanly to full-vocabulary sampling.
pub fn sample_from_top_candidates(
    cand: &[(u32, f32)],
    global_max: f64,
    global_sum_exp: f64,
    p: &SampleParams,
    rng: &mut Rng,
) -> Option<u32> {
    if cand.is_empty() {
        return None;
    }
    if p.greedy() {
        return Some(cand[0].0);
    }

    let keep = if p.top_k > 0 {
        let slice = &cand[..p.top_k.min(cand.len())];
        let max = slice[0].1 as f64;
        let weights: Vec<f64> = slice.iter().map(|&(_, v)| (v as f64 - max).exp()).collect();
        let sum: f64 = weights.iter().sum();
        let probs: Vec<f64> = weights.into_iter().map(|w| w / sum).collect();

        let mut keep = slice.len();
        if p.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, &pr) in probs.iter().enumerate() {
                cum += pr;
                if cum >= p.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
        }
        if p.min_p > 0.0 {
            let floor = probs[0] * p.min_p as f64;
            keep = keep.min(probs.iter().take_while(|&&pr| pr >= floor).count().max(1));
        }
        keep
    } else {
        if !(global_sum_exp.is_finite() && global_sum_exp > 0.0) {
            return None;
        }
        let probs: Vec<f64> = cand
            .iter()
            .map(|&(_, v)| (v as f64 - global_max).exp() / global_sum_exp)
            .collect();

        let mut keep_p = None;
        if p.top_p < 1.0 {
            let mut cum = 0.0;
            for (i, &pr) in probs.iter().enumerate() {
                cum += pr;
                if cum >= p.top_p as f64 {
                    keep_p = Some(i + 1);
                    break;
                }
            }
        }
        let mut keep_m = None;
        if p.min_p > 0.0 {
            let floor = probs[0] * p.min_p as f64;
            if let Some(&last) = probs.last()
                && last < floor
            {
                keep_m = Some(probs.iter().take_while(|&&pr| pr >= floor).count().max(1));
            }
        }
        match (keep_p, keep_m) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        }
    };

    let kept = &cand[..keep];
    let max = kept[0].1 as f64;
    let t = p.temperature as f64;
    let weights: Vec<f64> = kept
        .iter()
        .map(|&(_, v)| ((v as f64 - max) / t).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    let r = rng.next_f64();
    let mut cum = 0.0;
    for (&(id, _), w) in kept.iter().zip(&weights) {
        cum += w / sum;
        if r < cum {
            return Some(id);
        }
    }
    Some(kept[kept.len() - 1].0)
}

/// A generated token's log-probability under the model's own distribution (temperature 1,
/// nothing truncated), with the most likely alternatives in descending order.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// Score `token` against the full-vocabulary `logits` it was chosen from and list the `top_n`
/// most likely tokens. Equal logits keep vocabulary order.
pub fn token_logprob(logits: &[f32], token: u32, top_n: usize) -> TokenLogprob {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
    let log_z = max + sum.ln();
    let logprob = |v: f32| (v as f64 - log_z) as f32;

    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_n + 1);
    if top_n > 0 {
        for (i, &v) in logits.iter().enumerate() {
            if top.len() < top_n || top.last().is_some_and(|&(_, least)| v > least) {
                let at = top.partition_point(|&(_, t)| t >= v);
                top.insert(at, (i as u32, v));
                top.truncate(top_n);
            }
        }
    }
    TokenLogprob {
        token,
        logprob: logprob(logits[token as usize]),
        top: top.into_iter().map(|(i, v)| (i, logprob(v))).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn top_candidates_and_stats(logits: &[f32], k: usize) -> (Vec<(u32, f32)>, f64, f64) {
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max = pairs[0].1 as f64;
        let sum_exp: f64 = logits.iter().map(|&v| (v as f64 - max).exp()).sum();
        pairs.truncate(k);
        (pairs, max, sum_exp)
    }

    #[test]
    fn sample_from_top_candidates_matches_full_sample_exact() {
        let mut logits = vec![-6.0f32; 4096];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = -5.0 + ((i * 97) % 1000) as f32 * 0.004;
        }
        logits[42] = 7.5;
        logits[100] = 7.2;
        logits[3000] = 6.9;
        logits[3001] = 6.9; // exact tie
        logits[777] = 6.1;

        for (label, params) in [
            (
                "top_k_40",
                SampleParams {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 40,
                    min_p: 0.02,
                    seed: 0,
                },
            ),
            (
                "top_k_0_top_p",
                SampleParams {
                    temperature: 0.8,
                    top_p: 0.95,
                    top_k: 0,
                    min_p: 0.0,
                    seed: 0,
                },
            ),
            (
                "top_k_0_min_p",
                SampleParams {
                    temperature: 0.9,
                    top_p: 1.0,
                    top_k: 0,
                    min_p: 0.05,
                    seed: 0,
                },
            ),
        ] {
            let k = if params.top_k > 0 { params.top_k } else { 256 };
            let (cand, gmax, gsum) = top_candidates_and_stats(&logits, k);
            for seed in 1..=25u64 {
                let mut r_full = Rng::new(seed);
                let mut r_gpu = Rng::new(seed);
                let expected = sample(&logits, &params, &mut r_full);
                let actual = sample_from_top_candidates(&cand, gmax, gsum, &params, &mut r_gpu)
                    .expect(label);
                assert_eq!(actual, expected, "{label} mismatch for seed {seed}");
            }
        }
    }

    #[test]
    fn sample_from_top_candidates_returns_none_without_advancing_rng_on_flat_tail() {
        let logits = vec![0.0f32; 2048];
        let (cand, gmax, gsum) = top_candidates_and_stats(&logits, 256);
        let params = SampleParams {
            temperature: 1.0,
            top_p: 0.9,
            top_k: 0,
            min_p: 0.0,
            seed: 0,
        };
        let mut r1 = Rng::new(1234);
        let mut r2 = Rng::new(1234);
        assert_eq!(
            sample_from_top_candidates(&cand, gmax, gsum, &params, &mut r1),
            None
        );
        assert_eq!(r1.next_f64().to_bits(), r2.next_f64().to_bits());
    }
}

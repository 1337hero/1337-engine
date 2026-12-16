//! Graph-timed, cold-MALL kernel microbenchmarks with CPU oracle gates.
//!
//! Shapes mirror Qwen4-35B-A3B at TP=2 (`hidden=2048`, `inter_local=256`,
//! `top_k=8`). Every timing replays a captured HIP graph over a weight ring
//! larger than 3x the 64 MiB Infinity Cache so launches stream from GDDR6.

use crate::fitq::codec::{self, CodeType};
use crate::hip;
use std::process::ExitCode;

const HIDDEN: usize = 2048;
const INTER_LOCAL: usize = 256;
const GU_ROWS: usize = 2 * INTER_LOCAL;
const N_EXPERTS: usize = 256;
const TOP_K: usize = 8;
const XS: usize = 64 * TOP_K;
const PLAIN8_ROWS: usize = 6144;
const PLAIN8_COLS: usize = HIDDEN;
const RING_BYTES: usize = 192 << 20;
const DEFAULT_ITERS: usize = 20;
const DEFAULT_TRIALS: usize = 5;
const MIN_SNR_DB: f64 = 35.0;
const DEFAULT_ROUTING_SEED: u64 = 25;
const DEFAULT_MIX: f32 = 0.5;

pub fn run(args: &[String]) -> ExitCode {
    let mut do_verify = true;
    let mut do_bench = true;
    let mut only: Option<String> = None;
    let mut iters = DEFAULT_ITERS;
    let mut trials = DEFAULT_TRIALS;
    let mut routing_seed = DEFAULT_ROUTING_SEED;
    let mut mix = DEFAULT_MIX;
    let mut scan = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--verify-only" => do_bench = false,
            "--bench-only" => do_verify = false,
            "--routing-seed" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse().ok()) {
                    Some(v) => routing_seed = v,
                    None => {
                        eprintln!("kbench: --routing-seed needs a u64");
                        return ExitCode::from(2);
                    }
                }
            }
            "--mix" => {
                i += 1;
                match args.get(i).and_then(|v| v.parse::<f32>().ok()) {
                    Some(v) if (0.0..=1.0).contains(&v) => mix = v,
                    _ => {
                        eprintln!("kbench: --mix needs a number in 0..=1");
                        return ExitCode::from(2);
                    }
                }
            }
            "--scan-seeds" => {
                i += 1;
                scan = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(DEFAULT_TRIALS);
            }
            "--kernel" => {
                i += 1;
                match args.get(i) {
                    Some(k) => only = Some(k.clone()),
                    None => {
                        eprintln!("kbench: --kernel needs a value");
                        return ExitCode::from(2);
                    }
                }
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(DEFAULT_ITERS);
            }
            "--trials" => {
                i += 1;
                trials = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(DEFAULT_TRIALS);
            }
            other => {
                eprintln!("kbench: unknown argument {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if scan > 0 {
        return scan_seeds(scan);
    }

    let ndev = hip::init();
    if ndev == 0 {
        eprintln!("kbench: no HIP devices");
        return ExitCode::FAILURE;
    }
    hip::set_device(0);
    let s = hip::stream_create();
    let mut failed = false;
    if do_verify && let Err(e) = verify_all(s, only.as_deref()) {
        eprintln!("kbench: verify failed: {e}");
        failed = true;
    }
    if do_bench
        && !failed
        && let Err(e) = bench_all(s, only.as_deref(), iters, trials, routing_seed, mix)
    {
        eprintln!("kbench: bench failed: {e}");
        failed = true;
    }
    // SAFETY: `s` is the live stream created above and is not used after this call.
    unsafe { hip::stream_destroy(s) };
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn wanted(only: Option<&str>, name: &str) -> bool {
    match only {
        None | Some("all") => true,
        Some(k) => name.contains(k),
    }
}

/// CPU-only scan of routing seeds: prints n_groups and cnt histogram per seed.
fn scan_seeds(n: usize) -> ExitCode {
    println!("seed\tn_groups\tcnt1\tcnt2\tcnt3+\tmax_cnt");
    let mut groups = Vec::with_capacity(n);
    for seed in 0..n as u64 {
        let r = make_routing(16, seed);
        let mut hist = [0usize; 3];
        for &c in &r.grp_cnt {
            hist[((c as usize).saturating_sub(1)).min(2)] += 1;
        }
        let max_cnt = r.grp_cnt.iter().copied().max().unwrap_or(0);
        println!(
            "{seed}\t{}\t{}\t{}\t{}\t{max_cnt}",
            r.n_groups, hist[0], hist[1], hist[2]
        );
        groups.push(r.n_groups);
    }
    let mut sorted = groups.clone();
    sorted.sort_unstable();
    let at = |p: f64| sorted[((sorted.len() as f64 - 1.0) * p).round() as usize];
    println!(
        "n_groups: min={} p50={} p75={} p90={} max={}",
        sorted[0],
        at(0.5),
        at(0.75),
        at(0.9),
        sorted[sorted.len() - 1]
    );
    ExitCode::SUCCESS
}

// ---------------------------------------------------------------------------
// Deterministic data generation
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn range(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn fill_u32(len: usize, seed: u64) -> Vec<u32> {
    const BLOCK: usize = 1 << 18; // 1 MiB in u32
    let mut rng = Rng::new(seed);
    let blen = len.min(BLOCK);
    let mut block = Vec::with_capacity(blen);
    for _ in 0..blen {
        block.push(rng.next() as u32);
    }
    let mut out = Vec::with_capacity(len);
    for chunk in 0..len.div_ceil(blen) {
        let n = (len - chunk * blen).min(blen);
        out.extend_from_slice(&block[..n]);
        if n > 0 {
            out[chunk * blen] ^= (chunk as u32).wrapping_mul(0x9E37_79B9);
        }
    }
    out
}

fn fill_u8(len: usize, seed: u64) -> Vec<u8> {
    const BLOCK: usize = 1 << 20;
    let mut rng = Rng::new(seed);
    let blen = len.min(BLOCK);
    let mut block = vec![0u8; blen];
    let mut i = 0;
    while i + 8 <= blen {
        block[i..i + 8].copy_from_slice(&rng.next().to_le_bytes());
        i += 8;
    }
    while i < blen {
        block[i] = rng.next() as u8;
        i += 1;
    }
    let mut out = vec![0u8; len];
    for (chunk, dst) in out.chunks_mut(blen).enumerate() {
        dst.copy_from_slice(&block[..dst.len()]);
        if dst.len() >= 4 {
            let tag = (chunk as u32).wrapping_mul(0x9E37_79B9);
            dst[..4].copy_from_slice(&tag.to_le_bytes());
        }
    }
    out
}

fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32 - 127 + 15;
    let mant = x & 0x007f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    let mut m = mant >> 13;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    let mut e = exp;
    if m == 0x400 {
        m = 0;
        e += 1;
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | (m as u16)
}

fn make_activations(cols: usize, n_tokens: usize, seed: u64) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let nb = cols / 32;
    let mut rng = Rng::new(seed);
    let mut xq = vec![0i8; nb * XS * 32];
    let mut xd = vec![0f32; nb * XS];
    let mut xtot = vec![0f32; XS];
    for blk in 0..nb {
        for (b, tot) in xtot.iter_mut().enumerate().take(n_tokens) {
            let cell = blk * XS + b;
            let d = 0.0005 + 0.002 * rng.unit();
            xd[cell] = d;
            let mut qsum = 0f32;
            for k in 0..32 {
                let q = (rng.range(255) as i32 - 127) as i8;
                xq[cell * 32 + k] = q;
                qsum += q as f32;
            }
            *tot += d * qsum;
        }
    }
    (xq, xd, xtot)
}

fn snr_db(gpu: &[f32], cpu: &[f64]) -> (f64, f64) {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    let mut max_abs = 0.0f64;
    for (g, c) in gpu.iter().zip(cpu) {
        let g = *g as f64;
        let d = (g - *c).abs();
        sig += c * c;
        err += d * d;
        if d > max_abs {
            max_abs = d;
        }
    }
    let snr = if err == 0.0 {
        999.0
    } else {
        10.0 * (sig / err).log10()
    };
    (snr, max_abs)
}

fn report_check(name: &str, (snr, max_abs): (f64, f64)) -> Result<(), String> {
    let ok = snr >= MIN_SNR_DB && max_abs.is_finite();
    println!(
        "CHECK {name} snr_db={snr:.2} max_abs={max_abs:.6} ok={}",
        u8::from(ok)
    );
    if !ok {
        return Err(format!(
            "{name} below oracle gate: snr_db={snr:.2} (min {MIN_SNR_DB})"
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Correctness gates
// ---------------------------------------------------------------------------

const TWO: [usize; 2] = [0, 1];
const TWO_B: [usize; 2] = [2, 3];
const ONE: [usize; 1] = [0];
const ONE_B: [usize; 1] = [1];
const ALL16: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

fn verify_all(s: hip::Stream, only: Option<&str>) -> Result<(), String> {
    if wanted(only, "plain8_tiled") {
        for n in [1usize, 8, 16] {
            report_check(&format!("plain8_tiled_n{n}"), verify_plain8(s, n)?)?;
        }
    }
    if wanted(only, "moe_grouped_gu") {
        report_check(
            "moe_grouped_gu",
            verify_moe_case(
                s,
                32,
                512,
                true,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                4,
            )?,
        )?;
        report_check(
            "moe_grouped_gu_cnt1",
            verify_moe_case(
                s,
                32,
                512,
                true,
                &[false, true],
                &[(0, &ONE), (1, &ONE_B)],
                2,
            )?,
        )?;
        report_check(
            "moe_grouped_gu_cnt16",
            verify_moe_case(s, 32, 512, true, &[true], &[(0, &ALL16)], 1)?,
        )?;
        report_check(
            "moe_grouped_gu_t4",
            verify_moe_case(s, 32, 512, true, &[false], &[(0, &TWO)], 1)?,
        )?;
        report_check(
            "moe_grouped_gu_t6",
            verify_moe_case(s, 32, 512, true, &[true], &[(0, &TWO)], 1)?,
        )?;
        report_check(
            "moe_grouped_gu_real",
            verify_moe_case(
                s,
                GU_ROWS,
                HIDDEN,
                true,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                4,
            )?,
        )?;
    }
    if wanted(only, "moe_grouped_down") {
        report_check(
            "moe_grouped_down",
            verify_moe_case(
                s,
                128,
                256,
                true,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                4,
            )?,
        )?;
        report_check(
            "moe_grouped_down_cnt1",
            verify_moe_case(
                s,
                128,
                256,
                true,
                &[false, true],
                &[(0, &ONE), (1, &ONE_B)],
                2,
            )?,
        )?;
        report_check(
            "moe_grouped_down_cnt16",
            verify_moe_case(s, 128, 256, true, &[true], &[(0, &ALL16)], 1)?,
        )?;
        report_check(
            "moe_grouped_down_real",
            verify_moe_case(
                s,
                HIDDEN,
                INTER_LOCAL,
                true,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                4,
            )?,
        )?;
    }
    if wanted(only, "moe_pairs_gu") {
        report_check(
            "moe_pairs_gu",
            verify_moe_case(
                s,
                32,
                512,
                false,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                0,
            )?,
        )?;
        report_check(
            "moe_pairs_gu_real",
            verify_moe_case(
                s,
                GU_ROWS,
                HIDDEN,
                false,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                0,
            )?,
        )?;
    }
    if wanted(only, "moe_pairs_down") {
        report_check(
            "moe_pairs_down",
            verify_moe_case(
                s,
                128,
                256,
                false,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                0,
            )?,
        )?;
        report_check(
            "moe_pairs_down_real",
            verify_moe_case(
                s,
                HIDDEN,
                INTER_LOCAL,
                false,
                &[false, true],
                &[(0, &TWO), (1, &TWO_B)],
                0,
            )?,
        )?;
    }
    Ok(())
}

fn verify_plain8(s: hip::Stream, n: usize) -> Result<(f64, f64), String> {
    let rows = 64usize;
    let cols = 128usize;
    let ntr = rows / 16;
    let nb = cols / 32;
    let mut rng = Rng::new(0x50_41_49_4E_38);
    let u8_tiled = fill_u8(rows * cols, 0x5041_494E);
    let mut srow_bits = vec![0u16; rows];
    let mut srow_f32 = vec![0f32; rows];
    for r in 0..rows {
        let bits = f32_to_f16(0.001 + 0.01 * rng.unit());
        srow_bits[r] = bits;
        srow_f32[r] = codec::f16_bits_to_f32(bits);
    }
    let (xq, xd, _xtot) = make_activations(cols, n, 0xA11CE);

    let d_u8 = hip::DevBuf::from_slice(&u8_tiled, s);
    let d_srow = hip::DevBuf::from_slice(&srow_bits, s);
    let d_xq = hip::DevBuf::from_slice(&xq, s);
    let d_xd = hip::DevBuf::from_slice(&xd, s);
    let d_y = hip::DevBuf::<f32>::new(n * rows);
    // SAFETY: all device buffers are live, sized for the kernel, and ordered on `s`.
    unsafe {
        hip::fk_plain8_tiled(
            s,
            d_u8.ptr(),
            d_srow.ptr(),
            d_xq.ptr(),
            d_xd.ptr(),
            XS as i32,
            0,
            d_y.ptr(),
            rows as i64,
            cols as i32,
            n as i32,
            rows as i32,
        );
    }
    hip::sync(s);
    let mut y = vec![0f32; n * rows];
    // SAFETY: `d_y` holds `n * rows` floats written by the kernel above.
    unsafe { d_y.download(&mut y, s) };
    hip::sync(s);

    let mut w = vec![0i8; rows * cols];
    for tile in 0..ntr {
        for blk in 0..nb {
            let base = (tile * nb + blk) * 512;
            for lane in 0..32 {
                let lo = lane & 15;
                let hi = lane >> 4;
                let row = tile * 16 + lo;
                for i in 0..8 {
                    // Packed bytes are two's-complement int8 weights; WMMA A_sign=true.
                    w[row * cols + blk * 32 + hi * 8 + i] = u8_tiled[base + lane * 16 + i] as i8;
                    w[row * cols + blk * 32 + 16 + hi * 8 + i] =
                        u8_tiled[base + lane * 16 + 8 + i] as i8;
                }
            }
        }
    }
    let mut ref_y = vec![0f64; n * rows];
    for b in 0..n {
        for r in 0..rows {
            let mut acc = 0f64;
            for blk in 0..nb {
                let cell = blk * XS + b;
                let dx = xd[cell] as f64;
                let mut sum = 0f64;
                for k in 0..32 {
                    sum += w[r * cols + blk * 32 + k] as f64 * xq[cell * 32 + k] as f64;
                }
                acc += dx * sum;
            }
            ref_y[b * rows + r] = acc * srow_f32[r] as f64;
        }
    }
    Ok(snr_db(&y, &ref_y))
}

/// Run one MoE case (grouped or pairs) and compare against the CPU oracle.
///
/// `groups` lists `(expert, pairs)`; pair index equals token index so both the
/// grouped `grp_toks` path and the k256 `p`-as-token path are exercised.
/// `max_groups` may exceed `groups.len()` to exercise the empty-group early return.
fn verify_moe_case(
    s: hip::Stream,
    rows: usize,
    cols: usize,
    grouped: bool,
    is_t6: &[bool],
    groups: &[(usize, &[usize])],
    max_groups: usize,
) -> Result<(f64, f64), String> {
    let n_experts = is_t6.len();
    let n_pairs: usize = groups.iter().map(|(_, ps)| ps.len()).sum();
    let nb = cols / 32;
    let mut rng =
        Rng::new(0x4D_4F_E0 ^ (rows as u64) ^ ((cols as u64) << 20) ^ ((n_pairs as u64) << 44));

    let mut streams: Vec<u32> = Vec::new();
    let mut word_off = vec![0i64; n_experts];
    let mut decoded: Vec<Vec<u8>> = Vec::new();
    let mut srow_bits = vec![0u16; n_experts * rows];
    let mut srow_f32 = vec![0f32; n_experts * rows];
    let mut units = vec![0f32; n_experts];
    for e in 0..n_experts {
        let ct = CodeType::from_str(if is_t6[e] { "t6" } else { "t4" })
            .ok_or_else(|| format!("unknown codec for expert {e}"))?;
        let w_words = if is_t6[e] { 48 } else { 32 };
        let words_per_expert = (rows / 16) * (cols / 16) * w_words;
        word_off[e] = streams.len() as i64;
        for _ in 0..words_per_expert {
            streams.push(rng.next() as u32);
        }
        let raw: Vec<u8> = streams[word_off[e] as usize..]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        decoded.push(codec::decode_packed_matrix_q(&raw, rows, cols, ct));
        for r in 0..rows {
            let bits = f32_to_f16(0.001 + 0.01 * rng.unit());
            srow_bits[e * rows + r] = bits;
            srow_f32[e * rows + r] = codec::f16_bits_to_f32(bits);
        }
        units[e] = 0.01 + 0.05 * rng.unit();
    }

    let mut exp_of_pair = vec![0usize; n_pairs];
    for &(e, pairs) in groups {
        for &p in pairs {
            exp_of_pair[p] = e;
        }
    }

    let (xq, xd, xtot) = make_activations(cols, n_pairs, 0xBEEF);

    let d_streams = hip::DevBuf::from_slice(&streams, s);
    let d_word_off = hip::DevBuf::from_slice(&word_off, s);
    let is_t6_u8: Vec<u8> = is_t6.iter().map(|&b| u8::from(b)).collect();
    let d_is_t6 = hip::DevBuf::from_slice(&is_t6_u8, s);
    let d_srow = hip::DevBuf::from_slice(&srow_bits, s);
    let d_units = hip::DevBuf::from_slice(&units, s);
    let d_xq = hip::DevBuf::from_slice(&xq, s);
    let d_xd = hip::DevBuf::from_slice(&xd, s);
    let d_xtot = hip::DevBuf::from_slice(&xtot, s);
    let d_y = hip::DevBuf::<f32>::new(n_pairs * rows);

    if grouped {
        let n_groups = groups.len();
        let mut grp_exp = vec![0i32; n_groups];
        let mut grp_cnt = vec![0i32; n_groups];
        let mut grp_pairs = vec![0i32; n_groups * 16];
        let mut grp_toks = vec![0i32; n_groups * 16];
        for (g, &(e, pairs)) in groups.iter().enumerate() {
            grp_exp[g] = e as i32;
            grp_cnt[g] = pairs.len() as i32;
            for (i, &p) in pairs.iter().enumerate() {
                grp_pairs[g * 16 + i] = p as i32;
                grp_toks[g * 16 + i] = p as i32;
            }
        }
        let d_n_groups = hip::DevBuf::from_slice(&[n_groups as i32], s);
        let d_grp_exp = hip::DevBuf::from_slice(&grp_exp, s);
        let d_grp_cnt = hip::DevBuf::from_slice(&grp_cnt, s);
        let d_grp_pairs = hip::DevBuf::from_slice(&grp_pairs, s);
        let d_grp_toks = hip::DevBuf::from_slice(&grp_toks, s);
        // SAFETY: every device buffer is live and sized for the requested shape.
        unsafe {
            hip::fk_moe_grouped(
                s,
                d_streams.ptr(),
                d_word_off.ptr(),
                d_is_t6.ptr(),
                d_srow.ptr(),
                d_units.ptr(),
                rows as i32,
                cols as i32,
                max_groups.max(n_groups) as i32,
                d_n_groups.ptr(),
                d_grp_exp.ptr(),
                d_grp_cnt.ptr(),
                d_grp_pairs.ptr(),
                d_grp_toks.ptr(),
                d_xq.ptr(),
                d_xd.ptr(),
                d_xtot.ptr(),
                XS as i32,
                d_y.ptr(),
            );
        }
    } else {
        let tok_idx: Vec<i32> = (0..n_pairs as i32).collect();
        let exp_ids: Vec<i32> = exp_of_pair.iter().map(|&e| e as i32).collect();
        let d_tok_idx = hip::DevBuf::from_slice(&tok_idx, s);
        let d_exp_ids = hip::DevBuf::from_slice(&exp_ids, s);
        // SAFETY: every device buffer is live and sized for the requested shape.
        unsafe {
            hip::fk_moe_pairs(
                s,
                d_streams.ptr(),
                d_word_off.ptr(),
                d_is_t6.ptr(),
                d_srow.ptr(),
                d_units.ptr(),
                rows as i32,
                cols as i32,
                n_pairs as i32,
                d_tok_idx.ptr(),
                d_exp_ids.ptr(),
                d_xq.ptr(),
                d_xd.ptr(),
                d_xtot.ptr(),
                XS as i32,
                d_y.ptr(),
            );
        }
    }
    hip::sync(s);
    let mut y = vec![0f32; n_pairs * rows];
    // SAFETY: `d_y` holds `n_pairs * rows` floats written by the kernel above.
    unsafe { d_y.download(&mut y, s) };
    hip::sync(s);

    let mut ref_y = vec![0f64; n_pairs * rows];
    for p in 0..n_pairs {
        let e = exp_of_pair[p];
        let b = p;
        let centre = if is_t6[e] {
            28800.0 / 256.0
        } else {
            7296.0 / 256.0
        };
        let q = &decoded[e];
        for r in 0..rows {
            let mut acc = 0f64;
            for blk in 0..nb {
                let cell = blk * XS + b;
                let dx = xd[cell] as f64;
                let mut sum = 0f64;
                for k in 0..32 {
                    sum += q[r * cols + blk * 32 + k] as f64 * xq[cell * 32 + k] as f64;
                }
                acc += dx * sum;
            }
            let corr = centre * xtot[b] as f64;
            ref_y[p * rows + r] = (acc - corr) * units[e] as f64 * srow_f32[e * rows + r] as f64;
        }
    }
    Ok(snr_db(&y, &ref_y))
}

// ---------------------------------------------------------------------------
// Graph-timed benchmarks
// ---------------------------------------------------------------------------

fn time_graph(
    graph: &hip::CapturedGraph,
    s: hip::Stream,
    layers: usize,
    iters: usize,
    trials: usize,
) -> f64 {
    for _ in 0..3 {
        // SAFETY: all buffers referenced by the graph are live and untouched.
        unsafe { graph.launch(s) };
    }
    hip::sync(s);
    let e0 = hip::event_create();
    let e1 = hip::event_create();
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        hip::event_record(e0, s);
        for _ in 0..iters {
            // SAFETY: same buffers remain live across replays.
            unsafe { graph.launch(s) };
        }
        hip::event_record(e1, s);
        hip::sync(s);
        let ms = hip::event_elapsed_ms(e0, e1) as f64;
        samples.push(ms * 1000.0 / (iters * layers) as f64);
    }
    hip::event_destroy(e0);
    hip::event_destroy(e1);
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn ring_layers(per_layer_bytes: usize) -> usize {
    RING_BYTES.div_ceil(per_layer_bytes.max(1)).max(2)
}

fn bench_plain8(s: hip::Stream, iters: usize, trials: usize) -> Result<(f64, f64), String> {
    let rows = PLAIN8_ROWS;
    let cols = PLAIN8_COLS;
    let mat_bytes = rows * cols;
    let layers = ring_layers(mat_bytes);
    let pool = fill_u8(layers * mat_bytes, 0x0091_A780);
    let d_pool = hip::DevBuf::from_slice(&pool, s);
    drop(pool);
    let mut rng = Rng::new(0x0005_1075);
    let mut srow_bits = vec![0u16; rows];
    for bits in &mut srow_bits {
        *bits = f32_to_f16(0.001 + 0.01 * rng.unit());
    }
    let d_srow = hip::DevBuf::from_slice(&srow_bits, s);
    let (xq, xd, _) = make_activations(cols, 16, 0xAC7);
    let d_xq = hip::DevBuf::from_slice(&xq, s);
    let d_xd = hip::DevBuf::from_slice(&xd, s);
    let d_y = hip::DevBuf::<f32>::new(16 * rows);

    let mut out = [0.0f64; 2];
    for (slot, n) in [(0usize, 16usize), (1usize, 1usize)] {
        let graph = unsafe {
            hip::CapturedGraph::capture(s, |s| {
                for l in 0..layers {
                    // SAFETY: layer slice lies inside the live pool allocation and
                    // every buffer is live and sized for `rows x cols`.
                    let base = d_pool.ptr().add(l * mat_bytes);
                    hip::fk_plain8_tiled(
                        s,
                        base,
                        d_srow.ptr(),
                        d_xq.ptr(),
                        d_xd.ptr(),
                        XS as i32,
                        0,
                        d_y.ptr(),
                        rows as i64,
                        cols as i32,
                        n as i32,
                        rows as i32,
                    );
                }
            })
        };
        out[slot] = time_graph(&graph, s, layers, iters, trials);
    }
    Ok((out[0], out[1]))
}

struct MoeSetup {
    rows: usize,
    cols: usize,
    layers: usize,
    layer_words: usize,
    streams: hip::DevBuf<u32>,
    word_off: hip::DevBuf<i64>,
    is_t6: hip::DevBuf<u8>,
    srow: hip::DevBuf<u16>,
    units: hip::DevBuf<f32>,
    n_groups_d: hip::DevBuf<i32>,
    grp_exp: hip::DevBuf<i32>,
    grp_cnt: hip::DevBuf<i32>,
    grp_pairs: hip::DevBuf<i32>,
    grp_toks: hip::DevBuf<i32>,
    n_pairs: usize,
    max_groups: usize,
    tok_idx: hip::DevBuf<i32>,
    exp_ids: hip::DevBuf<i32>,
    xq: hip::DevBuf<i8>,
    xd: hip::DevBuf<f32>,
    xtot: hip::DevBuf<f32>,
    y: hip::DevBuf<f32>,
}

struct Routing {
    tok_idx: Vec<i32>,
    exp_ids: Vec<i32>,
    grp_exp: Vec<i32>,
    grp_cnt: Vec<i32>,
    grp_pairs: Vec<i32>,
    grp_toks: Vec<i32>,
    n_groups: usize,
    max_groups: usize,
}

fn make_routing(batch: usize, seed: u64) -> Routing {
    let n_pairs = batch * TOP_K;
    let mut rng = Rng::new(seed);
    let mut tok_idx = Vec::with_capacity(n_pairs);
    let mut exp_ids = Vec::with_capacity(n_pairs);
    for b in 0..batch {
        let mut pool: Vec<usize> = (0..N_EXPERTS).collect();
        for j in 0..TOP_K {
            let k = j + rng.range(N_EXPERTS - j);
            pool.swap(j, k);
            tok_idx.push(b as i32);
            exp_ids.push(pool[j] as i32);
        }
    }
    let mut order: Vec<usize> = (0..n_pairs).collect();
    order.sort_by_key(|&p| exp_ids[p]);
    let mut grp_exp = Vec::new();
    let mut grp_cnt = Vec::new();
    let mut grp_pairs = Vec::new();
    let mut grp_toks = Vec::new();
    let mut i = 0usize;
    while i < order.len() {
        let e = exp_ids[order[i]];
        let start = i;
        while i < order.len() && exp_ids[order[i]] == e {
            i += 1;
        }
        let cnt = (i - start).min(16);
        grp_exp.push(e);
        grp_cnt.push(cnt as i32);
        for k in 0..16 {
            if k < cnt {
                let p = order[start + k];
                grp_pairs.push(p as i32);
                grp_toks.push(tok_idx[p]);
            } else {
                grp_pairs.push(0);
                grp_toks.push(0);
            }
        }
    }
    let n_groups = grp_exp.len();
    Routing {
        tok_idx,
        exp_ids,
        grp_exp,
        grp_cnt,
        grp_pairs,
        grp_toks,
        n_groups,
        max_groups: n_pairs.min(N_EXPERTS + n_pairs / 16),
    }
}

#[allow(clippy::too_many_arguments)]
fn moe_setup(
    s: hip::Stream,
    rows: usize,
    cols: usize,
    batch: usize,
    routing_seed: u64,
    seed: u64,
    mix: f32,
) -> MoeSetup {
    let routing = make_routing(batch, routing_seed);
    let n_pairs = batch * TOP_K;

    let mut used: Vec<usize> = routing.exp_ids.iter().map(|&e| e as usize).collect();
    used.sort_unstable();
    used.dedup();
    let mut word_off = vec![0i64; N_EXPERTS];
    let mut is_t6 = vec![0u8; N_EXPERTS];
    let mut units = vec![0f32; N_EXPERTS];
    let mut rng = Rng::new(seed);
    let mut layer_words = 0usize;
    let n_t6 = (mix * used.len() as f32).round() as usize;
    for (slot, &e) in used.iter().enumerate() {
        let t6 = slot < n_t6;
        is_t6[e] = u8::from(t6);
        let w_words = if t6 { 48 } else { 32 };
        word_off[e] = layer_words as i64;
        layer_words += (rows / 16) * (cols / 16) * w_words;
    }
    for u in &mut units {
        *u = 0.01 + 0.05 * rng.unit();
    }
    let layers = ring_layers(layer_words * 4);
    let pool = fill_u32(layers * layer_words, seed ^ 0xF00D);
    let streams = hip::DevBuf::from_slice(&pool, s);
    drop(pool);

    let mut srow_bits = vec![0u16; N_EXPERTS * rows];
    for bits in &mut srow_bits {
        *bits = f32_to_f16(0.001 + 0.01 * rng.unit());
    }
    let (xq, xd, xtot) = make_activations(cols, n_pairs, seed ^ 0xA110);
    let n_groups_arr = [routing.n_groups as i32];

    MoeSetup {
        rows,
        cols,
        layers,
        layer_words,
        streams,
        word_off: hip::DevBuf::from_slice(&word_off, s),
        is_t6: hip::DevBuf::from_slice(&is_t6, s),
        srow: hip::DevBuf::from_slice(&srow_bits, s),
        units: hip::DevBuf::from_slice(&units, s),
        n_groups_d: hip::DevBuf::from_slice(&n_groups_arr, s),
        grp_exp: hip::DevBuf::from_slice(&routing.grp_exp, s),
        grp_cnt: hip::DevBuf::from_slice(&routing.grp_cnt, s),
        grp_pairs: hip::DevBuf::from_slice(&routing.grp_pairs, s),
        grp_toks: hip::DevBuf::from_slice(&routing.grp_toks, s),
        n_pairs,
        max_groups: routing.max_groups,
        tok_idx: hip::DevBuf::from_slice(&routing.tok_idx, s),
        exp_ids: hip::DevBuf::from_slice(&routing.exp_ids, s),
        xq: hip::DevBuf::from_slice(&xq, s),
        xd: hip::DevBuf::from_slice(&xd, s),
        xtot: hip::DevBuf::from_slice(&xtot, s),
        y: hip::DevBuf::<f32>::new(n_pairs * rows),
    }
}

fn capture_grouped(set: &MoeSetup, s: hip::Stream) -> hip::CapturedGraph {
    unsafe {
        hip::CapturedGraph::capture(s, |s| {
            for l in 0..set.layers {
                // SAFETY: layer slice lies inside the live streams allocation and
                // every buffer is live and sized for the requested shape.
                let base = set.streams.ptr().add(l * set.layer_words);
                hip::fk_moe_grouped(
                    s,
                    base,
                    set.word_off.ptr(),
                    set.is_t6.ptr(),
                    set.srow.ptr(),
                    set.units.ptr(),
                    set.rows as i32,
                    set.cols as i32,
                    set.max_groups as i32,
                    set.n_groups_d.ptr(),
                    set.grp_exp.ptr(),
                    set.grp_cnt.ptr(),
                    set.grp_pairs.ptr(),
                    set.grp_toks.ptr(),
                    set.xq.ptr(),
                    set.xd.ptr(),
                    set.xtot.ptr(),
                    XS as i32,
                    set.y.ptr(),
                );
            }
        })
    }
}

fn capture_pairs(set: &MoeSetup, s: hip::Stream) -> hip::CapturedGraph {
    unsafe {
        hip::CapturedGraph::capture(s, |s| {
            for l in 0..set.layers {
                // SAFETY: layer slice lies inside the live streams allocation and
                // every buffer is live and sized for the requested shape.
                let base = set.streams.ptr().add(l * set.layer_words);
                hip::fk_moe_pairs(
                    s,
                    base,
                    set.word_off.ptr(),
                    set.is_t6.ptr(),
                    set.srow.ptr(),
                    set.units.ptr(),
                    set.rows as i32,
                    set.cols as i32,
                    set.n_pairs as i32,
                    set.tok_idx.ptr(),
                    set.exp_ids.ptr(),
                    set.xq.ptr(),
                    set.xd.ptr(),
                    set.xtot.ptr(),
                    XS as i32,
                    set.y.ptr(),
                );
            }
        })
    }
}

fn bench_all(
    s: hip::Stream,
    only: Option<&str>,
    iters: usize,
    trials: usize,
    routing_seed: u64,
    mix: f32,
) -> Result<(), String> {
    let mut n16 = 0.0f64;
    let mut n1 = 0.0f64;

    if wanted(only, "plain8_n16") || wanted(only, "plain8_n1") {
        let (t16, t1) = bench_plain8(s, iters, trials)?;
        if wanted(only, "plain8_n16") {
            println!("METRIC plain8_n16_us={t16:.2}");
            n16 += t16;
        }
        if wanted(only, "plain8_n1") {
            println!("METRIC plain8_n1_us={t1:.2}");
            n1 += t1;
        }
    }
    if wanted(only, "moe_gu_n16") {
        let set = moe_setup(s, GU_ROWS, HIDDEN, 16, routing_seed, 0xAA, mix);
        let graph = capture_grouped(&set, s);
        let us = time_graph(&graph, s, set.layers, iters, trials);
        println!("METRIC moe_gu_n16_us={us:.2}");
        n16 += us;
    }
    if wanted(only, "moe_down_n16") {
        let set = moe_setup(s, HIDDEN, INTER_LOCAL, 16, routing_seed, 0xBB, mix);
        let graph = capture_grouped(&set, s);
        let us = time_graph(&graph, s, set.layers, iters, trials);
        println!("METRIC moe_down_n16_us={us:.2}");
        n16 += us;
    }
    if wanted(only, "moe_gu_n1") {
        let set = moe_setup(s, GU_ROWS, HIDDEN, 1, routing_seed, 0xCC, mix);
        let graph = capture_pairs(&set, s);
        let us = time_graph(&graph, s, set.layers, iters, trials);
        println!("METRIC moe_gu_n1_us={us:.2}");
        n1 += us;
    }
    if wanted(only, "moe_down_n1") {
        let set = moe_setup(s, HIDDEN, INTER_LOCAL, 1, routing_seed, 0xDD, mix);
        let graph = capture_pairs(&set, s);
        let us = time_graph(&graph, s, set.layers, iters, trials);
        println!("METRIC moe_down_n1_us={us:.2}");
        n1 += us;
    }
    println!("METRIC n16_us={n16:.2}");
    println!("METRIC n1_us={n1:.2}");
    Ok(())
}

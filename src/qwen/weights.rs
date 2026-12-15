//! Parallel tensor-parallel weight loader, driven by `QwenGeom` + `ShardPlan`.

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind, Span};
use crate::hip::{self, DevBuf, Stream};
use crate::qwen::geom::{AttnKind, FfnKind, MoeShardMode, QwenGeom, ShardPlan};
use crate::qwen::{PLE_HEADS, PLE_LAYER, PLE_SHARD_ROWS, PLE_SHARDS};

pub struct Plain8Dev {
    pub u8_w: DevBuf<u8>,
    pub s_row: DevBuf<u16>,
    pub sign_in: Option<DevBuf<u32>>,
    pub out_signs: Option<DevBuf<u32>>,
    pub rows: usize,
    pub cols: usize,
    pub rot_in: usize,
    pub rot_out: usize,
}

pub struct HcWeights {
    pub hc_norm: DevBuf<u16>,  // [8192] BF16
    pub w_down: Plain8Dev,     // [256, 8192] rot=(8192, 128)
    pub w_up: Plain8Dev,       // [8192, 256] rot=(256, 128)
    pub w_inject: DevBuf<u16>, // [4, 8192] BF16
}

pub struct FinalHcWeights {
    pub hc_norm: DevBuf<u16>, // [8192] BF16
    pub w_down: DevBuf<u16>,  // [256, 8192] BF16
    pub w_up: DevBuf<u16>,    // [8192, 256] BF16
}

pub struct PleWeights {
    pub shard_base: usize,
    pub n_local_shards: usize,
    pub unit: f32,
    pub _shard_streams: Vec<DevBuf<u32>>,
    pub _shard_scales: Vec<DevBuf<u16>>,
    pub shard_streams_ptrs: DevBuf<u64>,
    pub shard_scales_ptrs: DevBuf<u64>,
    pub key_proj: Plain8Dev,     // [8192, 2048]
    pub value_proj: Plain8Dev,   // [2048, 2048] (shares sign_in with key_proj)
    pub norm_key: DevBuf<u16>,   // [8192] BF16
    pub norm_query: DevBuf<u16>, // [8192] BF16
    pub norm_conv: DevBuf<u16>,  // [8192] BF16
    pub conv1d: DevBuf<u16>,     // [8192, 4] BF16
}

pub struct GdnWeights {
    pub hk_local: usize,
    pub hv_local: usize,
    pub in_proj_qkvz: Plain8Dev, // [6144, 2048] fused (4096 qkv + 2048 z)
    pub in_proj_ab: DevBuf<u16>, // [32, 2048] fused BF16 (16 a + 16 b)
    pub conv1d: DevBuf<u16>,     // [4096, 4] local BF16
    pub a_log: DevBuf<u16>,      // [16] local BF16
    pub dt_bias: DevBuf<u16>,    // [16] local BF16
    pub norm_w: DevBuf<u16>,     // [128] BF16 (plain, not zero-centered)
    pub out_proj: Plain8Dev,     // [2048, 2048] local col-shard
}

pub struct QsaWeights {
    pub hq_local: usize,
    pub hkv_local: usize,
    pub q_proj: Plain8Dev,    // [4096, 2048] local (8 Q heads * 512)
    pub kv_proj: DevBuf<u16>, // [512, 2048] fused BF16 (256 k + 256 v)
    pub q_norm: DevBuf<u16>,  // [256] BF16
    pub k_norm: DevBuf<u16>,  // [256] BF16
    pub o_proj: Plain8Dev,    // [2048, 2048] local col-shard
    // Sparse indexer (replicated on every rank: [640, 2048] qk proj + [128] norms).
    pub idx_qk_proj: DevBuf<u16>, // [640, 2048] BF16
    pub idx_q_norm: DevBuf<u16>,  // [128] BF16
    pub idx_k_norm: DevBuf<u16>,  // [128] BF16
}

pub enum AttnWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct MoeWeights {
    pub router: DevBuf<u16>, // [256, 2048] BF16
    /// First global expert id held by this rank under `OwnedExperts`.
    #[allow(dead_code)] // consumed by the OwnedExperts routing path
    pub expert_offset: usize,
    /// Number of experts held by this rank.
    #[allow(dead_code)] // consumed by the OwnedExperts routing path
    pub n_local_experts: usize,
    // Routed experts (TP-sharded: gate_up [512, 2048], down [2048, 256] per rank)
    pub gu_sign_in: DevBuf<u32>,  // [64] u32 (shared 2048-bit input sign)
    pub gu_streams: DevBuf<u32>,  // packed streams for all 256 experts concatenated
    pub gu_word_off: DevBuf<i64>, // [256]
    pub gu_is_t6: DevBuf<u8>,     // [256]
    pub gu_srow: DevBuf<u16>,     // [256 * 512] fp16
    pub gu_units: DevBuf<f32>,    // [256]
    pub gu_out_signs: DevBuf<u32>, // [256 * 16] u32 (512 bits per expert)
    pub down_in_signs: DevBuf<u32>, // [256 * 8] u32 (256 bits per expert)
    pub down_streams: DevBuf<u32>, // packed streams for all 256 experts concatenated
    pub down_word_off: DevBuf<i64>, // [256]
    pub down_is_t6: DevBuf<u8>,   // [256]
    pub down_srow: DevBuf<u16>,   // [256 * 2048] fp16
    pub down_units: DevBuf<f32>,  // [256]
    pub down_out_signs: DevBuf<u32>, // [256 * 64] u32 (2048 bits per expert)
    // Shared expert (replicated BF16; only added on rank 0 before allreduce, or post-allreduce)
    pub shared_gate: DevBuf<u16>,      // [512, 2048]
    pub shared_up: DevBuf<u16>,        // [512, 2048]
    pub shared_down: DevBuf<u16>,      // [2048, 512]
    pub shared_gate_proj: DevBuf<u16>, // [1, 2048]
}

pub struct LayerWeights {
    pub ple: Option<PleWeights>,
    pub attn_hc: HcWeights,
    pub attn: AttnWeights,
    pub mlp_hc: HcWeights,
    pub moe: MoeWeights,
}

pub struct Qwen4RankWeights {
    pub vocab0: usize,
    pub vocab_n: usize,
    pub embed_u8: DevBuf<u8>,
    pub embed_scale: DevBuf<u16>,
    pub layers: Vec<LayerWeights>,
    pub final_hc: FinalHcWeights,
    pub lm_head: Plain8Dev,
}

pub struct PleHashMeta {
    pub mult: [i64; 3],
    pub sizes: [i64; PLE_HEADS],
    pub offs: [i64; PLE_HEADS],
}

pub fn load_ple_hash_meta(fq: &Fitq) -> Result<PleHashMeta, String> {
    let base = format!("model.language_model.layers.{PLE_LAYER}.ple.ple_embedding.");
    let mult_v = fq.decode_i64(&format!("{base}layer_multipliers"))?;
    let sizes_v = fq.decode_i64(&format!("{base}ngram_heads_vocab_sizes"))?;
    let offs_v = fq.decode_i64(&format!("{base}ngram_heads_offsets"))?;
    Ok(PleHashMeta {
        mult: mult_v
            .try_into()
            .map_err(|_| "layer_multipliers len != 3")?,
        sizes: sizes_v
            .try_into()
            .map_err(|_| "ngram_heads_vocab_sizes len != 16")?,
        offs: offs_v
            .try_into()
            .map_err(|_| "ngram_heads_offsets len != 16")?,
    })
}

fn bytes_to_u16(raw: &[u8]) -> Vec<u16> {
    raw.chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

fn bytes_to_u32(raw: &[u8]) -> Vec<u32> {
    raw.chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

fn read_exact_bf16(fq: &Fitq, name: &str) -> Result<Vec<u16>, String> {
    let rec = fq.get(name)?;
    let RecordKind::Exact { dtype, data } = &rec.kind else {
        return Err(format!("{name}: expected exact BF16"));
    };
    if dtype != "BF16" {
        return Err(format!("{name}: expected BF16, got {dtype}"));
    }
    let raw = fq.read_span(*data).map_err(|e| format!("{name}: {e}"))?;
    Ok(bytes_to_u16(&raw))
}

fn upload_bf16(fq: &Fitq, name: &str, s: Stream) -> Result<DevBuf<u16>, String> {
    let v = read_exact_bf16(fq, name)?;
    Ok(DevBuf::from_slice(&v, s))
}

fn upload_bf16_rows(
    fq: &Fitq,
    name: &str,
    row_ranges: &[(usize, usize)],
    cols: usize,
    s: Stream,
) -> Result<DevBuf<u16>, String> {
    let full = read_exact_bf16(fq, name)?;
    let total_rows: usize = row_ranges.iter().map(|(a, b)| b - a).sum();
    let mut out = Vec::with_capacity(total_rows * cols);
    for &(r0, r1) in row_ranges {
        out.extend_from_slice(&full[r0 * cols..r1 * cols]);
    }
    Ok(DevBuf::from_slice(&out, s))
}

fn upload_bf16_cols(
    fq: &Fitq,
    name: &str,
    rows: usize,
    cols: usize,
    c0: usize,
    c1: usize,
    s: Stream,
) -> Result<DevBuf<u16>, String> {
    let full = read_exact_bf16(fq, name)?;
    let sub_c = c1 - c0;
    let mut out = Vec::with_capacity(rows * sub_c);
    for r in 0..rows {
        out.extend_from_slice(&full[r * cols + c0..r * cols + c1]);
    }
    Ok(DevBuf::from_slice(&out, s))
}

fn read_signs_u32(fq: &Fitq, name: &str) -> Result<Vec<u32>, String> {
    let rec = fq.get(name)?;
    let RecordKind::Signs { bits, .. } = &rec.kind else {
        return Err(format!("{name}: expected signs"));
    };
    let raw = fq.read_span(*bits).map_err(|e| format!("{name}: {e}"))?;
    Ok(bytes_to_u32(&raw))
}

fn read_span_u32(fq: &Fitq, span: Span, ctx: &str) -> Result<Vec<u32>, String> {
    let raw = fq.read_span(span).map_err(|e| format!("{ctx}: {e}"))?;
    Ok(bytes_to_u32(&raw))
}

fn read_span_u16(fq: &Fitq, span: Span, ctx: &str) -> Result<Vec<u16>, String> {
    let raw = fq.read_span(span).map_err(|e| format!("{ctx}: {e}"))?;
    Ok(bytes_to_u16(&raw))
}

/// Tile-pack row-major `u8 [rows, cols]` into `[rows/16, cols/32, 32 lanes, 16B]`
/// for 100% coalesced `uint4` loads in `k_fitq_plain8_tiled`.
fn pack_plain8_tiled(u8_rm: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert!(rows.is_multiple_of(16) && cols.is_multiple_of(32));
    let ntr = rows / 16;
    let nb = cols / 32;
    let mut out = vec![0u8; rows * cols];
    for tile in 0..ntr {
        for blk in 0..nb {
            let dst_base = (tile * nb + blk) * 512;
            for lane in 0..32 {
                let lo = lane & 15;
                let hi = lane >> 4;
                let src = (tile * 16 + lo) * cols + blk * 32 + hi * 8;
                let dst = dst_base + lane * 16;
                for i in 0..8 {
                    out[dst + i] = u8_rm[src + i] ^ 0x80;
                    out[dst + 8 + i] = u8_rm[src + 16 + i] ^ 0x80;
                }
            }
        }
    }
    out
}

fn load_plain8_full(
    fq: &Fitq,
    name: &str,
    load_sign_in: bool,
    tiled: bool,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let rec = fq.get(name)?;
    let (rows, cols) = (rec.shape[0], rec.shape[1]);
    load_plain8_rows(fq, name, &[(0, rows)], cols, load_sign_in, tiled, s)
}

fn load_plain8_rows(
    fq: &Fitq,
    name: &str,
    row_ranges: &[(usize, usize)],
    expected_cols: usize,
    load_sign_in: bool,
    tiled: bool,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let rec = fq.get(name)?;
    let RecordKind::Plain8 {
        rot_in,
        rot_out,
        sign_in,
        s_row,
        u8_part,
        out_signs,
    } = &rec.kind
    else {
        return Err(format!("{name}: expected plain8"));
    };
    let cols = rec.shape[1];
    if cols != expected_cols {
        return Err(format!("{name}: cols {cols} != expected {expected_cols}"));
    }
    let total_rows: usize = row_ranges.iter().map(|(a, b)| b - a).sum();

    let u8_all = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
    let sr_all = read_span_u16(fq, *s_row, name)?;
    let os_all = match out_signs {
        Some(sp) => Some(read_span_u32(fq, *sp, name)?),
        None => None,
    };

    let mut u8_sub = Vec::with_capacity(total_rows * cols);
    let mut sr_sub = Vec::with_capacity(total_rows);
    let mut os_sub = os_all.as_ref().map(|_| Vec::with_capacity(total_rows / 32));
    for &(r0, r1) in row_ranges {
        assert!(r0.is_multiple_of(32) && r1.is_multiple_of(32));
        u8_sub.extend_from_slice(&u8_all[r0 * cols..r1 * cols]);
        sr_sub.extend_from_slice(&sr_all[r0..r1]);
        if let (Some(src), Some(dst)) = (&os_all, &mut os_sub) {
            dst.extend_from_slice(&src[r0 / 32..r1 / 32]);
        }
    }

    let u8_final = if tiled {
        pack_plain8_tiled(&u8_sub, total_rows, cols)
    } else {
        u8_sub
    };

    let sign_in_dev = if load_sign_in {
        match sign_in {
            Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
            None => None,
        }
    } else {
        None
    };

    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_final, s),
        s_row: DevBuf::from_slice(&sr_sub, s),
        sign_in: sign_in_dev,
        out_signs: os_sub.map(|v| DevBuf::from_slice(&v, s)),
        rows: total_rows,
        cols,
        rot_in: *rot_in,
        rot_out: *rot_out,
    })
}

fn load_plain8_cols(
    fq: &Fitq,
    name: &str,
    col0: usize,
    col1: usize,
    tiled: bool,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let rec = fq.get(name)?;
    let RecordKind::Plain8 {
        rot_in,
        rot_out,
        sign_in,
        s_row,
        u8_part,
        out_signs,
    } = &rec.kind
    else {
        return Err(format!("{name}: expected plain8"));
    };
    let (rows, cols) = (rec.shape[0], rec.shape[1]);
    let sub_cols = col1 - col0;
    assert!(col0.is_multiple_of(*rot_in) && sub_cols.is_multiple_of(*rot_in));

    let u8_all = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
    let mut u8_sub = Vec::with_capacity(rows * sub_cols);
    for r in 0..rows {
        u8_sub.extend_from_slice(&u8_all[r * cols + col0..r * cols + col1]);
    }
    let u8_final = if tiled {
        pack_plain8_tiled(&u8_sub, rows, sub_cols)
    } else {
        u8_sub
    };
    let sr = read_span_u16(fq, *s_row, name)?;
    let os = match out_signs {
        Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
        None => None,
    };
    let sign_in_dev = match sign_in {
        Some(sn) => {
            let full = read_signs_u32(fq, sn)?;
            Some(DevBuf::from_slice(&full[col0 / 32..col1 / 32], s))
        }
        None => None,
    };

    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_final, s),
        s_row: DevBuf::from_slice(&sr, s),
        sign_in: sign_in_dev,
        out_signs: os,
        rows,
        cols: sub_cols,
        rot_in: *rot_in,
        rot_out: *rot_out,
    })
}

fn load_hc(fq: &Fitq, prefix: &str, s: Stream) -> Result<HcWeights, String> {
    Ok(HcWeights {
        hc_norm: upload_bf16(fq, &format!("{prefix}hc_norm.weight"), s)?,
        w_down: load_plain8_full(
            fq,
            &format!("{prefix}input_mix_weight_down.weight"),
            true,
            false,
            s,
        )?,
        w_up: load_plain8_full(
            fq,
            &format!("{prefix}input_mix_weight_up.weight"),
            true,
            false,
            s,
        )?,
        w_inject: upload_bf16(fq, &format!("{prefix}block_inject_weight.weight"), s)?,
    })
}

fn load_ple(fq: &Fitq, rank: usize, n_ranks: usize, s: Stream) -> Result<PleWeights, String> {
    let p = format!("model.language_model.layers.{PLE_LAYER}.ple.");
    let per_rank = PLE_SHARDS / n_ranks;
    let shard_base = rank * per_rank;

    let mut shard_streams = Vec::with_capacity(per_rank);
    let mut shard_scales = Vec::with_capacity(per_rank);
    let mut stream_ptrs = Vec::with_capacity(per_rank);
    let mut scale_ptrs = Vec::with_capacity(per_rank);
    let mut unit = 0.0f32;

    for sh in shard_base..shard_base + per_rank {
        let name = format!("{p}ple_embedding.ngram_embedding.shard_{sh}.weight");
        let rec = fq.get(&name)?;
        let RecordKind::PackedRow {
            code,
            unit: u,
            scale,
            streams,
        } = &rec.kind
        else {
            return Err(format!("{name}: expected packedrow"));
        };
        if code.name != CodeName::T4 || rec.shape != [PLE_SHARD_ROWS, 128] {
            return Err(format!("{name}: unexpected packedrow shape/code"));
        }
        unit = *u;
        let st_words = read_span_u32(fq, *streams, &name)?;
        let sc_vals = read_span_u16(fq, *scale, &name)?;
        let d_st = DevBuf::from_slice(&st_words, s);
        let d_sc = DevBuf::from_slice(&sc_vals, s);
        stream_ptrs.push(d_st.ptr() as u64);
        scale_ptrs.push(d_sc.ptr() as u64);
        shard_streams.push(d_st);
        shard_scales.push(d_sc);
    }

    Ok(PleWeights {
        shard_base,
        n_local_shards: per_rank,
        unit,
        _shard_streams: shard_streams,
        _shard_scales: shard_scales,
        shard_streams_ptrs: DevBuf::from_slice(&stream_ptrs, s),
        shard_scales_ptrs: DevBuf::from_slice(&scale_ptrs, s),
        key_proj: load_plain8_full(fq, &format!("{p}key_proj.weight"), true, true, s)?,
        value_proj: load_plain8_full(fq, &format!("{p}value_proj.weight"), false, true, s)?,
        norm_key: upload_bf16(fq, &format!("{p}norm_key.weight"), s)?,
        norm_query: upload_bf16(fq, &format!("{p}norm_query.weight"), s)?,
        norm_conv: upload_bf16(fq, &format!("{p}norm_conv.weight"), s)?,
        conv1d: upload_bf16(fq, &format!("{p}conv1d.weight"), s)?,
    })
}

fn load_plain8_concat_rows(
    fq: &Fitq,
    specs: &[(&str, &[(usize, usize)])],
    expected_cols: usize,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let mut u8_sub = Vec::new();
    let mut sr_sub = Vec::new();
    let mut os_sub = Vec::new();
    let mut total_rows = 0usize;
    let mut sign_in_dev = None;
    let mut rot_in_v = 0usize;
    let mut rot_out_v = 0usize;

    for (idx, &(name, ranges)) in specs.iter().enumerate() {
        let rec = fq.get(name)?;
        let RecordKind::Plain8 {
            rot_in,
            rot_out,
            sign_in,
            s_row,
            u8_part,
            out_signs,
        } = &rec.kind
        else {
            return Err(format!("{name}: expected plain8"));
        };
        let cols = rec.shape[1];
        if cols != expected_cols {
            return Err(format!("{name}: cols {cols} != {expected_cols}"));
        }
        if idx == 0 {
            rot_in_v = *rot_in;
            rot_out_v = *rot_out;
            if let Some(sn) = sign_in {
                sign_in_dev = Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s));
            }
        }
        let u8_all = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
        let sr_all = read_span_u16(fq, *s_row, name)?;
        let os_all = read_span_u32(
            fq,
            out_signs.ok_or_else(|| format!("{name}: missing out_signs"))?,
            name,
        )?;
        for &(r0, r1) in ranges {
            assert!(r0.is_multiple_of(128) && r1.is_multiple_of(128));
            u8_sub.extend_from_slice(&u8_all[r0 * cols..r1 * cols]);
            sr_sub.extend_from_slice(&sr_all[r0..r1]);
            os_sub.extend_from_slice(&os_all[r0 / 32..r1 / 32]);
            total_rows += r1 - r0;
        }
    }

    let u8_tiled = pack_plain8_tiled(&u8_sub, total_rows, expected_cols);
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_tiled, s),
        s_row: DevBuf::from_slice(&sr_sub, s),
        sign_in: sign_in_dev,
        out_signs: Some(DevBuf::from_slice(&os_sub, s)),
        rows: total_rows,
        cols: expected_cols,
        rot_in: rot_in_v,
        rot_out: rot_out_v,
    })
}

fn upload_bf16_concat_rows(
    fq: &Fitq,
    specs: &[(&str, usize, usize)],
    cols: usize,
    s: Stream,
) -> Result<DevBuf<u16>, String> {
    let mut out = Vec::new();
    for &(name, r0, r1) in specs {
        let full = read_exact_bf16(fq, name)?;
        out.extend_from_slice(&full[r0 * cols..r1 * cols]);
    }
    Ok(DevBuf::from_slice(&out, s))
}

fn load_gdn(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<GdnWeights, String> {
    let p = format!("model.language_model.layers.{l}.linear_attn.");
    let hk = geom.gdn_key_heads;
    let hd = geom.gdn_head_dim;
    let hk_local = plan.gdn_key_heads;
    let hv_local = plan.gdn_value_heads;
    let k0 = plan.gdn_key_head_start * hd;
    let k1 = k0 + hk_local * hd;
    let v0 = plan.gdn_value_head_start * hd;
    let v1 = v0 + hv_local * hd;

    let qkv_ranges = [
        (k0, k1),
        (hk * hd + k0, hk * hd + k1),
        (2 * hk * hd + v0, 2 * hk * hd + v1),
    ];
    let z_ranges = [(v0, v1)];

    let vh0 = plan.gdn_value_head_start;
    let vh1 = vh0 + hv_local;

    let qkv_name = format!("{p}in_proj_qkv.weight");
    let z_name = format!("{p}in_proj_z.weight");
    let a_name = format!("{p}in_proj_a.weight");
    let b_name = format!("{p}in_proj_b.weight");

    Ok(GdnWeights {
        hk_local,
        hv_local,
        in_proj_qkvz: load_plain8_concat_rows(
            fq,
            &[(&qkv_name, &qkv_ranges), (&z_name, &z_ranges)],
            geom.hidden,
            s,
        )?,
        in_proj_ab: upload_bf16_concat_rows(
            fq,
            &[(&a_name, vh0, vh1), (&b_name, vh0, vh1)],
            geom.hidden,
            s,
        )?,
        conv1d: upload_bf16_rows(
            fq,
            &format!("{p}conv1d.weight"),
            &qkv_ranges,
            geom.gdn_conv_kernel,
            s,
        )?,
        a_log: upload_bf16_rows(fq, &format!("{p}A_log"), &[(vh0, vh1)], 1, s)?,
        dt_bias: upload_bf16_rows(fq, &format!("{p}dt_bias"), &[(vh0, vh1)], 1, s)?,
        norm_w: upload_bf16(fq, &format!("{p}norm.weight"), s)?,
        out_proj: load_plain8_cols(fq, &format!("{p}out_proj.weight"), v0, v1, true, s)?,
    })
}

fn load_qsa(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<QsaWeights, String> {
    let p = format!("model.language_model.layers.{l}.self_attn.");
    let d = geom.attn_head_dim;
    let hq_local = plan.attn_heads;
    let hkv_local = plan.attn_kv_heads;
    let qg0 = plan.attn_head_start * (2 * d);
    let qg1 = qg0 + hq_local * (2 * d);
    let kv0 = plan.attn_kv_start * d;
    let kv1 = kv0 + hkv_local * d;
    let o0 = plan.attn_head_start * d;
    let o1 = o0 + hq_local * d;

    let k_name = format!("{p}k_proj.weight");
    let v_name = format!("{p}v_proj.weight");

    Ok(QsaWeights {
        hq_local,
        hkv_local,
        q_proj: load_plain8_rows(
            fq,
            &format!("{p}q_proj.weight"),
            &[(qg0, qg1)],
            geom.hidden,
            true,
            true,
            s,
        )?,
        kv_proj: upload_bf16_concat_rows(
            fq,
            &[(&k_name, kv0, kv1), (&v_name, kv0, kv1)],
            geom.hidden,
            s,
        )?,
        q_norm: upload_bf16(fq, &format!("{p}q_norm.weight"), s)?,
        k_norm: upload_bf16(fq, &format!("{p}k_norm.weight"), s)?,
        o_proj: load_plain8_cols(fq, &format!("{p}o_proj.weight"), o0, o1, true, s)?,
        idx_qk_proj: upload_bf16(fq, &format!("{p}indexer.index_qk_proj.weight"), s)?,
        idx_q_norm: upload_bf16(fq, &format!("{p}indexer.q_layernorm.weight"), s)?,
        idx_k_norm: upload_bf16(fq, &format!("{p}indexer.k_layernorm.weight"), s)?,
    })
}

fn load_moe(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<MoeWeights, String> {
    let p = format!("model.language_model.layers.{l}.mlp.");
    let FfnKind::Moe {
        n_experts,
        moe_inter,
        shared_inter,
        ..
    } = geom.ffn
    else {
        return Err(format!("layer {l}: expected MoE"));
    };
    let hidden = geom.hidden;
    let owned = matches!(geom.moe_mode(plan.tp), MoeShardMode::OwnedExperts);

    // IntraExpert splits each expert's intermediate dim across ranks; OwnedExperts gives
    // each rank whole experts. `i0/i1` are the local intermediate rows (or full when owned).
    let (i0, i1) = if owned {
        (0, moe_inter)
    } else {
        let inter_local = moe_inter / plan.tp;
        (
            plan.rank * inter_local,
            plan.rank * inter_local + inter_local,
        )
    };
    let tr_i0 = i0 / 16;
    let tr_i1 = i1 / 16;
    let tr_u0 = (moe_inter + i0) / 16;
    let tr_u1 = (moe_inter + i1) / 16;
    let nt_c_gu = hidden / 16;

    let tc_d0 = i0 / 16;
    let tc_d1 = i1 / 16;
    let nt_c_dn = moe_inter / 16;
    let nt_r_dn = hidden / 16;

    let expert_range = if owned {
        plan.expert_start..plan.expert_end
    } else {
        0..n_experts
    };

    let gu_sign_name = format!("L{l}.in.mlp.experts.gate_up");
    let gu_sign_in = DevBuf::from_slice(&read_signs_u32(fq, &gu_sign_name)?, s);

    let n_local = expert_range.len();
    let mut gu_streams = Vec::<u32>::new();
    let mut gu_word_off = Vec::<i64>::with_capacity(n_local);
    let mut gu_is_t6 = Vec::<u8>::with_capacity(n_local);
    let mut gu_srow = Vec::<u16>::with_capacity(n_local * 2 * (i1 - i0));
    let mut gu_units = Vec::<f32>::with_capacity(n_local);
    let mut gu_out_signs = Vec::<u32>::with_capacity(n_local * (2 * (i1 - i0) / 32));

    let mut down_in_signs = Vec::<u32>::with_capacity(n_local * ((i1 - i0) / 32));
    let mut down_streams = Vec::<u32>::new();
    let mut down_word_off = Vec::<i64>::with_capacity(n_local);
    let mut down_is_t6 = Vec::<u8>::with_capacity(n_local);
    let mut down_srow = Vec::<u16>::with_capacity(n_local * hidden);
    let mut down_units = Vec::<f32>::with_capacity(n_local);
    let mut down_out_signs = Vec::<u32>::with_capacity(n_local * (hidden / 32));

    for e in expert_range {
        // gate_up: [2*moe_inter, hidden] -> row-shard [i0..i1, moe_inter+i0..moe_inter+i1]
        let gu_name = format!("{p}experts.{e}.gate_up");
        let rec = fq.get(&gu_name)?;
        let RecordKind::Packed {
            code,
            unit,
            s_row,
            streams,
            out_signs,
            ..
        } = &rec.kind
        else {
            return Err(format!("{gu_name}: expected packed"));
        };
        let is_t6 = match code.name {
            CodeName::T6 => 1u8,
            CodeName::T4 => 0u8,
            other => return Err(format!("{gu_name}: unsupported code {other:?}")),
        };
        let w = code.w;
        gu_word_off.push(gu_streams.len() as i64);
        gu_is_t6.push(is_t6);
        gu_units.push(*unit);

        let all_st = read_span_u32(fq, *streams, &gu_name)?;
        let row_words = nt_c_gu * w;
        gu_streams.extend_from_slice(&all_st[tr_i0 * row_words..tr_i1 * row_words]);
        gu_streams.extend_from_slice(&all_st[tr_u0 * row_words..tr_u1 * row_words]);

        let sr = read_span_u16(fq, *s_row, &gu_name)?;
        gu_srow.extend_from_slice(&sr[i0..i1]);
        gu_srow.extend_from_slice(&sr[moe_inter + i0..moe_inter + i1]);

        let os = read_span_u32(
            fq,
            out_signs.ok_or_else(|| format!("{gu_name}: missing out_signs"))?,
            &gu_name,
        )?;
        gu_out_signs.extend_from_slice(&os[i0 / 32..i1 / 32]);
        gu_out_signs.extend_from_slice(&os[(moe_inter + i0) / 32..(moe_inter + i1) / 32]);

        // down: [hidden, moe_inter] -> col-shard [i0..i1]
        let dn_name = format!("{p}experts.{e}.down");
        let rec = fq.get(&dn_name)?;
        let RecordKind::Packed {
            code,
            unit,
            sign_in,
            s_row,
            streams,
            out_signs,
            ..
        } = &rec.kind
        else {
            return Err(format!("{dn_name}: expected packed"));
        };
        let is_t6 = match code.name {
            CodeName::T6 => 1u8,
            CodeName::T4 => 0u8,
            other => return Err(format!("{dn_name}: unsupported code {other:?}")),
        };
        let w = code.w;
        down_word_off.push(down_streams.len() as i64);
        down_is_t6.push(is_t6);
        down_units.push(*unit);

        let all_st = read_span_u32(fq, *streams, &dn_name)?;
        for tr in 0..nt_r_dn {
            let base = (tr * nt_c_dn + tc_d0) * w;
            let len = (tc_d1 - tc_d0) * w;
            down_streams.extend_from_slice(&all_st[base..base + len]);
        }
        let sr = read_span_u16(fq, *s_row, &dn_name)?;
        down_srow.extend_from_slice(&sr);

        let os = read_span_u32(
            fq,
            out_signs.ok_or_else(|| format!("{dn_name}: missing out_signs"))?,
            &dn_name,
        )?;
        down_out_signs.extend_from_slice(&os);

        let sin_name = sign_in
            .as_deref()
            .ok_or_else(|| format!("{dn_name}: missing sign_in"))?;
        let sin = read_signs_u32(fq, sin_name)?;
        down_in_signs.extend_from_slice(&sin[i0 / 32..i1 / 32]);
    }

    // Shared expert: split across ranks under IntraExpert; under OwnedExperts it runs on
    // rank 0 only, so other ranks load nothing for it.
    let (sh0, sh1) = if owned {
        if plan.rank == 0 {
            (0, shared_inter)
        } else {
            (0, 0)
        }
    } else {
        let sh_local = shared_inter / plan.tp;
        (plan.rank * sh_local, plan.rank * sh_local + sh_local)
    };
    Ok(MoeWeights {
        router: upload_bf16(fq, &format!("{p}gate.weight"), s)?,
        expert_offset: if owned { plan.expert_start } else { 0 },
        n_local_experts: n_local,
        gu_sign_in,
        gu_streams: DevBuf::from_slice(&gu_streams, s),
        gu_word_off: DevBuf::from_slice(&gu_word_off, s),
        gu_is_t6: DevBuf::from_slice(&gu_is_t6, s),
        gu_srow: DevBuf::from_slice(&gu_srow, s),
        gu_units: DevBuf::from_slice(&gu_units, s),
        gu_out_signs: DevBuf::from_slice(&gu_out_signs, s),
        down_in_signs: DevBuf::from_slice(&down_in_signs, s),
        down_streams: DevBuf::from_slice(&down_streams, s),
        down_word_off: DevBuf::from_slice(&down_word_off, s),
        down_is_t6: DevBuf::from_slice(&down_is_t6, s),
        down_srow: DevBuf::from_slice(&down_srow, s),
        down_units: DevBuf::from_slice(&down_units, s),
        down_out_signs: DevBuf::from_slice(&down_out_signs, s),
        shared_gate: upload_bf16_rows(
            fq,
            &format!("{p}shared_expert.gate_proj.weight"),
            &[(sh0, sh1)],
            hidden,
            s,
        )?,
        shared_up: upload_bf16_rows(
            fq,
            &format!("{p}shared_expert.up_proj.weight"),
            &[(sh0, sh1)],
            hidden,
            s,
        )?,
        shared_down: upload_bf16_cols(
            fq,
            &format!("{p}shared_expert.down_proj.weight"),
            hidden,
            shared_inter,
            sh0,
            sh1,
            s,
        )?,
        shared_gate_proj: upload_bf16(fq, &format!("{p}shared_expert_gate.weight"), s)?,
    })
}

/// Load all weights for one rank per GPU. `devs.len()` is the tensor-parallel size.
pub fn load_all_ranks(
    fq: &Fitq,
    geom: &QwenGeom,
    devs: &[usize],
) -> Result<Vec<(usize, Stream, Qwen4RankWeights)>, String> {
    let tp = devs.len();
    if tp == 0 {
        return Err("no devices for weight loading".into());
    }

    let mut out = Vec::with_capacity(tp);
    for (rank, &dev) in devs.iter().enumerate() {
        hip::set_device(dev);
        let s = hip::stream_create();
        let plan = ShardPlan::new(geom, tp, rank);
        let w = load_one_rank(fq, geom, &plan, s)?;
        hip::sync(s);
        out.push((dev, s, w));
    }
    Ok(out)
}

fn load_one_rank(
    fq: &Fitq,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<Qwen4RankWeights, String> {
    // Embed tokens (replicated int8row [vocab, hidden]).
    let emb_rec = fq.get("model.language_model.embed_tokens.weight")?;
    let RecordKind::Int8Row { scale, u8_part } = &emb_rec.kind else {
        return Err("embed_tokens: expected int8row".into());
    };
    let embed_u8 = DevBuf::from_slice(
        &fq.read_span(*u8_part)
            .map_err(|e| format!("embed u8: {e}"))?,
        s,
    );
    let embed_scale = DevBuf::from_slice(&read_span_u16(fq, *scale, "embed scale")?, s);

    let mut layers = Vec::with_capacity(geom.n_layers);
    for l in 0..geom.n_layers {
        let lp = format!("model.language_model.layers.{l}.");
        let ple = if geom.ple_layer == Some(l) {
            Some(load_ple(fq, plan.rank, plan.tp, s)?)
        } else {
            None
        };
        let attn_hc = load_hc(fq, &format!("{lp}attn_hyper_connection."), s)?;
        let attn = if geom.is_full_attn(l) {
            match geom.attn_kind {
                AttnKind::Qsa { .. } => AttnWeights::Qsa(load_qsa(fq, l, geom, plan, s)?),
                _ => {
                    return Err(format!(
                        "layer {l}: {:#?} attention not supported yet",
                        geom.attn_kind
                    ));
                }
            }
        } else {
            AttnWeights::Gdn(load_gdn(fq, l, geom, plan, s)?)
        };
        let mlp_hc = load_hc(fq, &format!("{lp}mlp_hyper_connection."), s)?;
        let moe = match geom.ffn {
            FfnKind::Moe { .. } => load_moe(fq, l, geom, plan, s)?,
            FfnKind::DenseSwiGlu { .. } => {
                return Err(format!("layer {l}: dense SwiGLU weights not supported yet"));
            }
        };
        layers.push(LayerWeights {
            ple,
            attn_hc,
            attn,
            mlp_hc,
            moe,
        });
    }

    let fhc = "model.language_model.hyper_connection_mixer.";
    let final_hc = FinalHcWeights {
        hc_norm: upload_bf16(fq, &format!("{fhc}hc_norm.weight"), s)?,
        w_down: upload_bf16(fq, &format!("{fhc}input_mix_weight_down.weight"), s)?,
        w_up: upload_bf16(fq, &format!("{fhc}input_mix_weight_up.weight"), s)?,
    };

    let (vocab0, vocab_n) = plan.vocab_rows();
    let lm_head = load_plain8_rows(
        fq,
        "lm_head.weight",
        &[(vocab0, vocab0 + vocab_n)],
        geom.hidden,
        true,
        true,
        s,
    )?;

    Ok(Qwen4RankWeights {
        vocab0,
        vocab_n,
        embed_u8,
        embed_scale,
        layers,
        final_hc,
        lm_head,
    })
}

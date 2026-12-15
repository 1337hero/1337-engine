//! Geometry-driven tensor-parallel weight loader for Qwen-family FITQ containers.

use std::sync::Arc;

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind, Span};
use crate::hip::{self, DevBuf, HostMappedBuf, Stream};
use crate::qwen::geom::{
    AttnKind, FfnKind, MoeShardMode, PleConfig, PlePlacement, QwenGeom, ResidualKind, ShardPlan,
};
use crate::qwen::{PLE_HEADS, PLE_LAYER};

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
    pub hc_norm: DevBuf<u16>,
    pub w_down: Plain8Dev,
    pub w_up: Plain8Dev,
    pub w_inject: DevBuf<u16>,
}

pub enum ResidualWeights {
    HyperConn(Box<HcWeights>),
    RmsNorm(DevBuf<u16>),
}

pub struct FinalHcWeights {
    pub hc_norm: DevBuf<u16>,
    pub w_down: DevBuf<u16>,
    pub w_up: DevBuf<u16>,
}

pub enum FinalNormWeights {
    HyperConn(FinalHcWeights),
    RmsNorm(DevBuf<u16>),
}

pub struct PleHostTable {
    pub unit: f32,
    pub streams: Vec<HostMappedBuf<u32>>,
    pub scales: Vec<HostMappedBuf<u16>>,
}

pub enum PleStorage {
    Vram {
        _streams: Vec<DevBuf<u32>>,
        _scales: Vec<DevBuf<u16>>,
    },
    HostMapped {
        _table: Arc<PleHostTable>,
    },
}

pub struct PleWeights {
    pub shard_base: usize,
    pub n_local_shards: usize,
    pub needs_allreduce: bool,
    pub unit: f32,
    pub _storage: PleStorage,
    pub shard_streams_ptrs: DevBuf<u64>,
    pub shard_scales_ptrs: DevBuf<u64>,
    pub key_proj: Plain8Dev,
    pub value_proj: Plain8Dev,
    pub norm_key: DevBuf<u16>,
    pub norm_query: DevBuf<u16>,
    pub norm_conv: DevBuf<u16>,
    pub conv1d: DevBuf<u16>,
}

pub struct GdnWeights {
    pub hk_local: usize,
    pub hv_local: usize,
    pub in_proj_qkvz: Plain8Dev,
    pub in_proj_ab: DevBuf<u16>,
    pub conv1d: DevBuf<u16>,
    pub a_log: DevBuf<u16>,
    pub dt_bias: DevBuf<u16>,
    pub norm_w: DevBuf<u16>,
    pub out_proj: Plain8Dev,
}

pub struct QsaIndexerWeights {
    pub qk_proj: DevBuf<u16>,
    pub q_norm: DevBuf<u16>,
    pub k_norm: DevBuf<u16>,
}

pub struct FullAttnWeights {
    pub hq_local: usize,
    pub hkv_local: usize,
    pub q_head_start: usize,
    pub kv_head_start: usize,
    pub kv_group_size: usize,
    pub q_proj: Plain8Dev,
    pub kv_proj: DevBuf<u16>,
    pub q_norm: DevBuf<u16>,
    pub k_norm: DevBuf<u16>,
    pub o_proj: Plain8Dev,
    pub indexer: Option<QsaIndexerWeights>,
}

pub enum AttnWeights {
    Gdn(GdnWeights),
    Full(FullAttnWeights),
}

pub struct SharedExpertWeights {
    pub inter_local: usize,
    pub gate: DevBuf<u16>,
    pub up: DevBuf<u16>,
    pub down: DevBuf<u16>,
    pub gate_proj: DevBuf<u16>,
}

pub struct MoeWeights {
    pub router: DevBuf<u16>,
    pub expert_offset: usize,
    pub n_local_experts: usize,
    pub inter_local: usize,
    pub gu_rot_in: usize,
    pub down_rot_in: usize,
    pub gu_sign_in: DevBuf<u32>,
    pub gu_streams: DevBuf<u32>,
    pub gu_word_off: DevBuf<i64>,
    pub gu_is_t6: DevBuf<u8>,
    pub gu_srow: DevBuf<u16>,
    pub gu_units: DevBuf<f32>,
    pub gu_out_signs: DevBuf<u32>,
    pub down_in_signs: DevBuf<u32>,
    pub down_streams: DevBuf<u32>,
    pub down_word_off: DevBuf<i64>,
    pub down_is_t6: DevBuf<u8>,
    pub down_srow: DevBuf<u16>,
    pub down_units: DevBuf<f32>,
    pub down_out_signs: DevBuf<u32>,
    pub shared: Option<SharedExpertWeights>,
}

pub struct DenseSwiGluWeights {
    pub inter_local: usize,
    pub gate_up: Plain8Dev,
    pub down: Plain8Dev,
}

pub enum FfnWeights {
    Moe(MoeWeights),
    DenseSwiGlu(DenseSwiGluWeights),
}

pub struct LayerWeights {
    pub ple: Option<PleWeights>,
    pub attn_res: ResidualWeights,
    pub attn: AttnWeights,
    pub mlp_res: ResidualWeights,
    pub ffn: FfnWeights,
}

pub struct QwenRankWeights {
    pub vocab0: usize,
    pub vocab_n: usize,
    pub embed_u8: DevBuf<u8>,
    pub embed_scale: DevBuf<u16>,
    pub layers: Vec<LayerWeights>,
    pub final_norm: FinalNormWeights,
    pub lm_head: Plain8Dev,
}

pub struct PleHashMeta {
    pub mult: [i64; 3],
    pub sizes: [i64; PLE_HEADS],
    pub offs: [i64; PLE_HEADS],
}

pub fn load_ple_hash_meta(fq: &Fitq) -> Result<PleHashMeta, String> {
    load_ple_hash_meta_at(fq, "model.language_model.", PLE_LAYER)
}

pub fn load_ple_hash_meta_at(
    fq: &Fitq,
    prefix: &str,
    ple_layer: usize,
) -> Result<PleHashMeta, String> {
    let base = format!("{prefix}layers.{ple_layer}.ple.ple_embedding.");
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
    Ok(DevBuf::from_slice(&read_exact_bf16(fq, name)?, s))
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
    let u8_raw = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
    let u8_up = if tiled {
        pack_plain8_tiled(&u8_raw, rows, cols)
    } else {
        u8_raw
    };
    let sr = read_span_u16(fq, *s_row, name)?;
    let sin = if load_sign_in {
        match sign_in {
            Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
            None => None,
        }
    } else {
        None
    };
    let os = match out_signs {
        Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
        None => None,
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_up, s),
        s_row: DevBuf::from_slice(&sr, s),
        sign_in: sin,
        out_signs: os,
        rows,
        cols,
        rot_in: *rot_in,
        rot_out: *rot_out,
    })
}

fn load_plain8_rows(
    fq: &Fitq,
    name: &str,
    row_ranges: &[(usize, usize)],
    cols: usize,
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
    let total_rows: usize = row_ranges.iter().map(|(a, b)| b - a).sum();
    let mut u8_sub = Vec::with_capacity(total_rows * cols);
    let mut sr_sub = Vec::with_capacity(total_rows);
    let sr_all = read_span_u16(fq, *s_row, name)?;
    let os_all = match out_signs {
        Some(sp) => Some(read_span_u32(fq, *sp, name)?),
        None => None,
    };
    let mut os_sub = os_all
        .as_ref()
        .map(|_| Vec::<u32>::with_capacity(total_rows / 32));
    for &(r0, r1) in row_ranges {
        let sub_span = Span {
            offset: u8_part.offset + (r0 * cols) as u64,
            len: (r1 - r0) * cols,
        };
        let chunk = fq.read_span(sub_span).map_err(|e| format!("{name}: {e}"))?;
        u8_sub.extend_from_slice(&chunk);
        sr_sub.extend_from_slice(&sr_all[r0..r1]);
        if let (Some(all), Some(dst)) = (&os_all, &mut os_sub) {
            if !r0.is_multiple_of(32) || !r1.is_multiple_of(32) {
                return Err(format!(
                    "{name}: row cut [{r0}..{r1}] not 32-aligned for out_signs"
                ));
            }
            dst.extend_from_slice(&all[r0 / 32..r1 / 32]);
        }
    }
    let u8_up = if tiled {
        pack_plain8_tiled(&u8_sub, total_rows, cols)
    } else {
        u8_sub
    };
    let sin = if load_sign_in {
        match sign_in {
            Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, sn)?, s)),
            None => None,
        }
    } else {
        None
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_up, s),
        s_row: DevBuf::from_slice(&sr_sub, s),
        sign_in: sin,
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
    let (rows, cols) = (rec.shape[0], rec.shape[1]);
    let sub_cols = col1 - col0;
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
    if *rot_in > 1 && (!col0.is_multiple_of(*rot_in) || !sub_cols.is_multiple_of(*rot_in)) {
        return Err(format!(
            "{name}: column cut [{col0}..{col1}] crosses rot_in={rot_in}"
        ));
    }
    let u8_all = fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?;
    let mut u8_sub = Vec::with_capacity(rows * sub_cols);
    for r in 0..rows {
        u8_sub.extend_from_slice(&u8_all[r * cols + col0..r * cols + col1]);
    }
    let u8_up = if tiled {
        pack_plain8_tiled(&u8_sub, rows, sub_cols)
    } else {
        u8_sub
    };
    let sr = read_span_u16(fq, *s_row, name)?;
    let sin = match sign_in {
        Some(sn) => {
            let full = read_signs_u32(fq, sn)?;
            Some(DevBuf::from_slice(&full[col0 / 32..col1 / 32], s))
        }
        None => None,
    };
    let os = match out_signs {
        Some(sp) => Some(DevBuf::from_slice(&read_span_u32(fq, *sp, name)?, s)),
        None => None,
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_up, s),
        s_row: DevBuf::from_slice(&sr, s),
        sign_in: sin,
        out_signs: os,
        rows,
        cols: sub_cols,
        rot_in: *rot_in,
        rot_out: *rot_out,
    })
}

fn load_plain8_concat_rows(
    fq: &Fitq,
    specs: &[(&str, &[(usize, usize)])],
    cols: usize,
    s: Stream,
) -> Result<Plain8Dev, String> {
    let mut u8_cat = Vec::<u8>::new();
    let mut sr_cat = Vec::<u16>::new();
    let mut os_cat = Vec::<u32>::new();
    let mut sign_in_name: Option<String> = None;
    let mut rot_in = 0usize;
    let mut rot_out = 0usize;
    let mut total_rows = 0usize;
    for &(name, ranges) in specs {
        let rec = fq.get(name)?;
        let RecordKind::Plain8 {
            rot_in: ri,
            rot_out: ro,
            sign_in: si,
            s_row,
            u8_part,
            out_signs,
        } = &rec.kind
        else {
            return Err(format!("{name}: expected plain8"));
        };
        if rot_in == 0 {
            rot_in = *ri;
            rot_out = *ro;
            sign_in_name = si.clone();
        } else {
            if rot_in != *ri || rot_out != *ro || sign_in_name != *si {
                return Err(format!("{name}: incompatible sign_in/rot in concat"));
            }
        }
        let sr_all = read_span_u16(fq, *s_row, name)?;
        let os_all = read_span_u32(
            fq,
            out_signs.ok_or_else(|| format!("{name}: missing out_signs"))?,
            name,
        )?;
        for &(r0, r1) in ranges {
            let sub_span = Span {
                offset: u8_part.offset + (r0 * cols) as u64,
                len: (r1 - r0) * cols,
            };
            let chunk = fq.read_span(sub_span).map_err(|e| format!("{name}: {e}"))?;
            u8_cat.extend_from_slice(&chunk);
            sr_cat.extend_from_slice(&sr_all[r0..r1]);
            os_cat.extend_from_slice(&os_all[r0 / 32..r1 / 32]);
            total_rows += r1 - r0;
        }
    }
    let u8_tiled = pack_plain8_tiled(&u8_cat, total_rows, cols);
    let sin = match sign_in_name {
        Some(sn) => Some(DevBuf::from_slice(&read_signs_u32(fq, &sn)?, s)),
        None => None,
    };
    Ok(Plain8Dev {
        u8_w: DevBuf::from_slice(&u8_tiled, s),
        s_row: DevBuf::from_slice(&sr_cat, s),
        sign_in: sin,
        out_signs: Some(DevBuf::from_slice(&os_cat, s)),
        rows: total_rows,
        cols,
        rot_in,
        rot_out,
    })
}

fn upload_bf16_concat_rows(
    fq: &Fitq,
    specs: &[(&str, usize, usize)],
    cols: usize,
    s: Stream,
) -> Result<DevBuf<u16>, String> {
    let mut out = Vec::<u16>::new();
    for &(name, r0, r1) in specs {
        let full = read_exact_bf16(fq, name)?;
        out.extend_from_slice(&full[r0 * cols..r1 * cols]);
    }
    Ok(DevBuf::from_slice(&out, s))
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

fn load_ple_host_table(
    fq: &Fitq,
    prefix: &str,
    ple: PleConfig,
) -> Result<Arc<PleHostTable>, String> {
    let base = format!("{prefix}layers.{}.ple.", ple.layer);
    let mut streams = Vec::with_capacity(ple.n_shards);
    let mut scales = Vec::with_capacity(ple.n_shards);
    let mut unit = 0.0f32;
    for sh in 0..ple.n_shards {
        let name = format!("{base}ple_embedding.ngram_embedding.shard_{sh}.weight");
        let rec = fq.get(&name)?;
        let RecordKind::PackedRow {
            code,
            unit: u,
            scale,
            streams: st,
            ..
        } = &rec.kind
        else {
            return Err(format!("{name}: expected packedrow"));
        };
        if code.name != CodeName::T4 {
            return Err(format!("{name}: expected t4, got {:?}", code.name));
        }
        unit = *u;
        streams.push(HostMappedBuf::from_slice(&read_span_u32(fq, *st, &name)?)?);
        scales.push(HostMappedBuf::from_slice(&read_span_u16(
            fq, *scale, &name,
        )?)?);
    }
    Ok(Arc::new(PleHostTable {
        unit,
        streams,
        scales,
    }))
}

fn load_ple(
    fq: &Fitq,
    geom: &QwenGeom,
    ple: PleConfig,
    plan: &ShardPlan,
    host_table: Option<&Arc<PleHostTable>>,
    s: Stream,
) -> Result<PleWeights, String> {
    let base = format!("{}layers.{}.ple.", geom.tensor_prefix, ple.layer);
    let (shard_base, n_local_shards, needs_allreduce, unit, storage, st_ptrs, sc_ptrs) =
        match ple.placement {
            PlePlacement::HostMapped => {
                let tbl = host_table.ok_or("missing shared PleHostTable")?;
                let mut sp = Vec::with_capacity(ple.n_shards);
                let mut cp = Vec::with_capacity(ple.n_shards);
                for sh in 0..ple.n_shards {
                    sp.push(tbl.streams[sh].dev_ptr()? as u64);
                    cp.push(tbl.scales[sh].dev_ptr()? as u64);
                }
                (
                    0,
                    ple.n_shards,
                    false,
                    tbl.unit,
                    PleStorage::HostMapped {
                        _table: Arc::clone(tbl),
                    },
                    sp,
                    cp,
                )
            }
            PlePlacement::Vram => {
                let shard_base = plan.ple_shard_start;
                let n_local = plan.ple_shard_end - plan.ple_shard_start;
                let mut streams = Vec::with_capacity(n_local);
                let mut scales = Vec::with_capacity(n_local);
                let mut sp = Vec::with_capacity(n_local);
                let mut cp = Vec::with_capacity(n_local);
                let mut unit = 0.0f32;
                for sh in shard_base..shard_base + n_local {
                    let name = format!("{base}ple_embedding.ngram_embedding.shard_{sh}.weight");
                    let rec = fq.get(&name)?;
                    let RecordKind::PackedRow {
                        code,
                        unit: u,
                        scale,
                        streams: st,
                        ..
                    } = &rec.kind
                    else {
                        return Err(format!("{name}: expected packedrow"));
                    };
                    if code.name != CodeName::T4 {
                        return Err(format!("{name}: expected t4, got {:?}", code.name));
                    }
                    unit = *u;
                    let db_st = DevBuf::from_slice(&read_span_u32(fq, *st, &name)?, s);
                    let db_sc = DevBuf::from_slice(&read_span_u16(fq, *scale, &name)?, s);
                    sp.push(db_st.ptr() as u64);
                    cp.push(db_sc.ptr() as u64);
                    streams.push(db_st);
                    scales.push(db_sc);
                }
                (
                    shard_base,
                    n_local,
                    plan.tp > 1,
                    unit,
                    PleStorage::Vram {
                        _streams: streams,
                        _scales: scales,
                    },
                    sp,
                    cp,
                )
            }
        };

    Ok(PleWeights {
        shard_base,
        n_local_shards,
        needs_allreduce,
        unit,
        _storage: storage,
        shard_streams_ptrs: DevBuf::from_slice(&st_ptrs, s),
        shard_scales_ptrs: DevBuf::from_slice(&sc_ptrs, s),
        key_proj: load_plain8_full(fq, &format!("{base}key_proj.weight"), true, true, s)?,
        value_proj: load_plain8_full(fq, &format!("{base}value_proj.weight"), false, true, s)?,
        norm_key: upload_bf16(fq, &format!("{base}norm_key.weight"), s)?,
        norm_query: upload_bf16(fq, &format!("{base}norm_query.weight"), s)?,
        norm_conv: upload_bf16(fq, &format!("{base}norm_conv.weight"), s)?,
        conv1d: upload_bf16(fq, &format!("{base}conv1d.weight"), s)?,
    })
}

fn load_gdn(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<GdnWeights, String> {
    let p = format!("{}layers.{l}.linear_attn.", geom.tensor_prefix);
    let hk = geom.gdn_hk;
    let hd = geom.gdn_d;
    let hk_local = plan.gdn_hk_local;
    let hv_local = plan.gdn_hv_local;
    let k0 = plan.gdn_hk_start * hd;
    let k1 = k0 + hk_local * hd;
    let v0 = plan.gdn_hv_start * hd;
    let v1 = v0 + hv_local * hd;

    let qkv_ranges = [
        (k0, k1),
        (hk * hd + k0, hk * hd + k1),
        (2 * hk * hd + v0, 2 * hk * hd + v1),
    ];
    let z_ranges = [(v0, v1)];
    let vh0 = plan.gdn_hv_start;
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
            geom.gdn_conv_k,
            s,
        )?,
        a_log: upload_bf16_rows(fq, &format!("{p}A_log"), &[(vh0, vh1)], 1, s)?,
        dt_bias: upload_bf16_rows(fq, &format!("{p}dt_bias"), &[(vh0, vh1)], 1, s)?,
        norm_w: upload_bf16(fq, &format!("{p}norm.weight"), s)?,
        out_proj: load_plain8_cols(fq, &format!("{p}out_proj.weight"), v0, v1, true, s)?,
    })
}

fn load_full_attn(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<FullAttnWeights, String> {
    let p = format!("{}layers.{l}.self_attn.", geom.tensor_prefix);
    let d = geom.head_dim;
    let hq_local = plan.hq_local;
    let hkv_local = plan.hkv_local;
    let qg0 = plan.hq_start * (2 * d);
    let qg1 = qg0 + hq_local * (2 * d);
    let kv0 = plan.hkv_start * d;
    let kv1 = kv0 + hkv_local * d;
    let o0 = plan.hq_start * d;
    let o1 = o0 + hq_local * d;

    let k_name = format!("{p}k_proj.weight");
    let v_name = format!("{p}v_proj.weight");

    let indexer = match geom.attn {
        AttnKind::Qsa { .. } => Some(QsaIndexerWeights {
            qk_proj: upload_bf16(fq, &format!("{p}indexer.index_qk_proj.weight"), s)?,
            q_norm: upload_bf16(fq, &format!("{p}indexer.q_layernorm.weight"), s)?,
            k_norm: upload_bf16(fq, &format!("{p}indexer.k_layernorm.weight"), s)?,
        }),
        AttnKind::DenseGqa => None,
    };

    Ok(FullAttnWeights {
        hq_local,
        hkv_local,
        q_head_start: plan.hq_start,
        kv_head_start: plan.hkv_start,
        kv_group_size: plan.kv_group_size,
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
        indexer,
    })
}

fn load_moe(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<MoeWeights, String> {
    let p = format!("{}layers.{l}.mlp.", geom.tensor_prefix);
    let FfnKind::Moe {
        moe_inter,
        shared_inter,
        ..
    } = geom.ffn
    else {
        return Err(format!("layer {l}: expected MoE"));
    };
    let hidden = geom.hidden;
    let owned = plan.moe_mode == MoeShardMode::OwnedExperts;

    let (i0, i1) = if owned {
        (0, moe_inter)
    } else {
        let inter_local = moe_inter / plan.tp;
        (plan.rank * inter_local, (plan.rank + 1) * inter_local)
    };
    let inter_local = i1 - i0;
    let tr_i0 = i0 / 16;
    let tr_i1 = i1 / 16;
    let tr_u0 = (moe_inter + i0) / 16;
    let tr_u1 = (moe_inter + i1) / 16;
    let nt_c_gu = hidden / 16;

    let tc_d0 = i0 / 16;
    let tc_d1 = i1 / 16;
    let nt_c_dn = moe_inter / 16;
    let nt_r_dn = hidden / 16;

    let expert_range = plan.expert_start..plan.expert_end;
    let n_local = expert_range.len();

    let gu_sign_name = format!("L{l}.in.mlp.experts.gate_up");
    let gu_sign_in = DevBuf::from_slice(&read_signs_u32(fq, &gu_sign_name)?, s);

    let mut gu_streams = Vec::<u32>::new();
    let mut gu_word_off = Vec::<i64>::with_capacity(n_local);
    let mut gu_is_t6 = Vec::<u8>::with_capacity(n_local);
    let mut gu_srow = Vec::<u16>::with_capacity(n_local * 2 * inter_local);
    let mut gu_units = Vec::<f32>::with_capacity(n_local);
    let mut gu_out_signs = Vec::<u32>::with_capacity(n_local * (2 * inter_local / 32));

    let mut down_in_signs = Vec::<u32>::with_capacity(n_local * (inter_local / 32));
    let mut down_streams = Vec::<u32>::new();
    let mut down_word_off = Vec::<i64>::with_capacity(n_local);
    let mut down_is_t6 = Vec::<u8>::with_capacity(n_local);
    let mut down_srow = Vec::<u16>::with_capacity(n_local * hidden);
    let mut down_units = Vec::<f32>::with_capacity(n_local);
    let mut down_out_signs = Vec::<u32>::with_capacity(n_local * (hidden / 32));
    let mut gu_rot_in = 0usize;
    let mut down_rot_in = 0usize;

    for e in expert_range {
        let gu_name = format!("{p}experts.{e}.gate_up");
        let rec = fq.get(&gu_name)?;
        let RecordKind::Packed {
            code,
            unit,
            rot_in,
            s_row,
            streams,
            out_signs,
            ..
        } = &rec.kind
        else {
            return Err(format!("{gu_name}: expected packed"));
        };
        gu_rot_in = *rot_in;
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

        let dn_name = format!("{p}experts.{e}.down");
        let rec = fq.get(&dn_name)?;
        let RecordKind::Packed {
            code,
            unit,
            rot_in,
            sign_in,
            s_row,
            streams,
            out_signs,
            ..
        } = &rec.kind
        else {
            return Err(format!("{dn_name}: expected packed"));
        };
        if *rot_in > 1 && (!i0.is_multiple_of(*rot_in) || !inter_local.is_multiple_of(*rot_in)) {
            return Err(format!(
                "{dn_name}: TP col cut [{i0}..{i1}] crosses rot_in={rot_in}"
            ));
        }
        down_rot_in = *rot_in;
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
        down_srow.extend_from_slice(&read_span_u16(fq, *s_row, &dn_name)?);
        down_out_signs.extend_from_slice(&read_span_u32(
            fq,
            out_signs.ok_or_else(|| format!("{dn_name}: missing out_signs"))?,
            &dn_name,
        )?);
        let sin_name = sign_in
            .as_deref()
            .ok_or_else(|| format!("{dn_name}: missing sign_in"))?;
        let sin = read_signs_u32(fq, sin_name)?;
        down_in_signs.extend_from_slice(&sin[i0 / 32..i1 / 32]);
    }

    let shared = if owned && plan.rank != 0 {
        None
    } else {
        let (sh0, sh1) = if owned {
            (0, shared_inter)
        } else {
            let sh_local = shared_inter / plan.tp;
            (plan.rank * sh_local, (plan.rank + 1) * sh_local)
        };
        Some(SharedExpertWeights {
            inter_local: sh1 - sh0,
            gate: upload_bf16_rows(
                fq,
                &format!("{p}shared_expert.gate_proj.weight"),
                &[(sh0, sh1)],
                hidden,
                s,
            )?,
            up: upload_bf16_rows(
                fq,
                &format!("{p}shared_expert.up_proj.weight"),
                &[(sh0, sh1)],
                hidden,
                s,
            )?,
            down: upload_bf16_cols(
                fq,
                &format!("{p}shared_expert.down_proj.weight"),
                hidden,
                shared_inter,
                sh0,
                sh1,
                s,
            )?,
            gate_proj: upload_bf16(fq, &format!("{p}shared_expert_gate.weight"), s)?,
        })
    };

    Ok(MoeWeights {
        router: upload_bf16(fq, &format!("{p}gate.weight"), s)?,
        expert_offset: plan.expert_start,
        n_local_experts: n_local,
        inter_local,
        gu_rot_in,
        down_rot_in,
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
        shared,
    })
}

fn load_dense_swiglu(
    fq: &Fitq,
    l: usize,
    geom: &QwenGeom,
    plan: &ShardPlan,
    s: Stream,
) -> Result<DenseSwiGluWeights, String> {
    let p = format!("{}layers.{l}.mlp.", geom.tensor_prefix);
    let i0 = plan.dense_inter_start;
    let i1 = plan.dense_inter_end;
    let gate_name = format!("{p}gate_proj.weight");
    let up_name = format!("{p}up_proj.weight");
    let ranges = [(i0, i1)];
    Ok(DenseSwiGluWeights {
        inter_local: i1 - i0,
        gate_up: load_plain8_concat_rows(
            fq,
            &[(&gate_name, &ranges), (&up_name, &ranges)],
            geom.hidden,
            s,
        )?,
        down: load_plain8_cols(fq, &format!("{p}down_proj.weight"), i0, i1, true, s)?,
    })
}

pub fn load_all_ranks(
    fq: &Fitq,
    geom: &QwenGeom,
    plans: &[ShardPlan],
    devs: &[usize],
) -> Result<Vec<(usize, Stream, QwenRankWeights)>, String> {
    if devs.is_empty() || devs.len() != plans.len() {
        return Err("device/plan count mismatch".into());
    }
    geom.validate_tp(fq, devs.len(), plans)?;

    let host_ple = match geom.ple {
        Some(ple) if ple.placement == PlePlacement::HostMapped => {
            Some(load_ple_host_table(fq, &geom.tensor_prefix, ple)?)
        }
        _ => None,
    };

    let mut out = Vec::with_capacity(devs.len());
    for (rank, &dev) in devs.iter().enumerate() {
        hip::set_device(dev);
        let s = hip::stream_create();
        let w = load_one_rank(fq, geom, &plans[rank], host_ple.as_ref(), s)?;
        hip::sync(s);
        out.push((dev, s, w));
    }
    Ok(out)
}

fn load_one_rank(
    fq: &Fitq,
    geom: &QwenGeom,
    plan: &ShardPlan,
    host_ple: Option<&Arc<PleHostTable>>,
    s: Stream,
) -> Result<QwenRankWeights, String> {
    let p = &geom.tensor_prefix;
    let emb_rec = fq.get(&format!("{p}embed_tokens.weight"))?;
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
        let lp = format!("{p}layers.{l}.");
        let ple = match geom.ple {
            Some(pc) if pc.layer == l => Some(load_ple(fq, geom, pc, plan, host_ple, s)?),
            _ => None,
        };
        let attn_res = match geom.residual {
            ResidualKind::HyperConn4 { .. } => ResidualWeights::HyperConn(Box::new(load_hc(
                fq,
                &format!("{lp}attn_hyper_connection."),
                s,
            )?)),
            ResidualKind::RmsNorm => ResidualWeights::RmsNorm(upload_bf16(
                fq,
                &format!("{lp}input_layernorm.weight"),
                s,
            )?),
        };
        let attn = if geom.is_full_attn(l) {
            AttnWeights::Full(load_full_attn(fq, l, geom, plan, s)?)
        } else {
            AttnWeights::Gdn(load_gdn(fq, l, geom, plan, s)?)
        };
        let mlp_res = match geom.residual {
            ResidualKind::HyperConn4 { .. } => ResidualWeights::HyperConn(Box::new(load_hc(
                fq,
                &format!("{lp}mlp_hyper_connection."),
                s,
            )?)),
            ResidualKind::RmsNorm => ResidualWeights::RmsNorm(upload_bf16(
                fq,
                &format!("{lp}post_attention_layernorm.weight"),
                s,
            )?),
        };
        let ffn = match geom.ffn {
            FfnKind::Moe { .. } => FfnWeights::Moe(load_moe(fq, l, geom, plan, s)?),
            FfnKind::DenseSwiGlu { .. } => {
                FfnWeights::DenseSwiGlu(load_dense_swiglu(fq, l, geom, plan, s)?)
            }
        };
        layers.push(LayerWeights {
            ple,
            attn_res,
            attn,
            mlp_res,
            ffn,
        });
    }

    let final_norm = match geom.residual {
        ResidualKind::HyperConn4 { .. } => {
            let fhc = format!("{p}hyper_connection_mixer.");
            FinalNormWeights::HyperConn(FinalHcWeights {
                hc_norm: upload_bf16(fq, &format!("{fhc}hc_norm.weight"), s)?,
                w_down: upload_bf16(fq, &format!("{fhc}input_mix_weight_down.weight"), s)?,
                w_up: upload_bf16(fq, &format!("{fhc}input_mix_weight_up.weight"), s)?,
            })
        }
        ResidualKind::RmsNorm => {
            FinalNormWeights::RmsNorm(upload_bf16(fq, &format!("{p}norm.weight"), s)?)
        }
    };

    let vocab0 = plan.vocab_start;
    let vocab_n = plan.vocab_len();
    let lm_head = load_plain8_rows(
        fq,
        "lm_head.weight",
        &[(vocab0, vocab0 + vocab_n)],
        geom.hidden,
        true,
        true,
        s,
    )?;

    Ok(QwenRankWeights {
        vocab0,
        vocab_n,
        embed_u8,
        embed_scale,
        layers,
        final_norm,
        lm_head,
    })
}

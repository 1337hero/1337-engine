//! PLE (per-layer embedding) shard loading: VRAM shards and the host-mapped table.

use std::sync::Arc;

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind};
use crate::hip::{DevBuf, HostMappedBuf, Stream};
use crate::qwen::geom::{PleConfig, PlePlacement, QwenGeom, ShardPlan};

use super::{
    PleHostTable, PleStorage, PleWeights, load_plain8_full, read_span_u16, read_span_u32,
    upload_bf16,
};

pub(super) fn load_ple_host_table(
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

pub(super) fn load_ple(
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

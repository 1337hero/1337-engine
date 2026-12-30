//! PLE (per-layer embedding) shard loading: VRAM shards and the host-mapped table.

use std::sync::Arc;

use crate::fitq::codec::CodeName;
use crate::fitq::{Fitq, RecordKind};
use crate::hip::{DevBuf, HostMappedBuf, Stream};
use crate::qwen::geom::{PleConfig, PlePlacement, QwenGeom, ShardPlan};

use super::{
	PleHostRows, PleHostTable, PleStorage, PleTableKind, PleVramRows, PleWeights, load_plain8_full,
	read_span_u16, read_span_u32, upload_bf16,
};

/// Values per n-gram table row; the gather kernels write 128 per head.
const PLE_ROW_VALUES: usize = 128;

/// One shard's table rows as the container stores them: `t4` packed rows (v1) or `int8row` rows (v2).
enum PleShardRows {
	PackedT4(Vec<u32>),
	Int8Row(Vec<u8>),
}

struct PleShard {
	rows: PleShardRows,
	scales: Vec<u16>,
	unit: f32,
}

impl PleShard {
	fn kind(&self) -> PleTableKind {
		match self.rows {
			PleShardRows::PackedT4(_) => PleTableKind::PackedT4,
			PleShardRows::Int8Row(_) => PleTableKind::Int8Row,
		}
	}
}

fn read_ple_shard(fq: &Fitq, name: &str) -> Result<PleShard, String> {
	let rec = fq.get(name)?;
	let (rows, cols) = match rec.shape.as_slice() {
		[r, c] => (*r, *c),
		_ => return Err(format!("{name}: table shard must be 2D, got {:?}", rec.shape)),
	};
	if cols != PLE_ROW_VALUES {
		return Err(format!("{name}: table row is {cols} values, expected {PLE_ROW_VALUES}"));
	}
	let (rows_data, scales, unit) = match &rec.kind {
		RecordKind::PackedRow { code, unit, scale, streams, .. } => {
			if code.name != CodeName::T4 {
				return Err(format!(
					"{name}: table rows are packed {:?}, only t4 or int8row rows are readable",
					code.name
				));
			}
			(
				PleShardRows::PackedT4(read_span_u32(fq, *streams, name)?),
				read_span_u16(fq, *scale, name)?,
				*unit,
			)
		}
		RecordKind::Int8Row { scale, u8_part } => (
			PleShardRows::Int8Row(fq.read_span(*u8_part).map_err(|e| format!("{name}: {e}"))?),
			read_span_u16(fq, *scale, name)?,
			0.0,
		),
		_ => return Err(format!("{name}: table rows must be packedrow or int8row")),
	};
	if scales.len() != rows {
		return Err(format!("{name}: {rows} rows but {} row scales", scales.len()));
	}
	Ok(PleShard { rows: rows_data, scales, unit })
}

fn table_kind(
	prev: Option<PleTableKind>, next: PleTableKind, name: &str,
) -> Result<PleTableKind, String> {
	match prev {
		Some(p) if p != next => Err(format!("{name}: PLE table shards disagree on row storage")),
		_ => Ok(next),
	}
}

pub(super) fn load_ple_host_table(
	fq: &Fitq, prefix: &str, ple: PleConfig,
) -> Result<Arc<PleHostTable>, String> {
	let base = format!("{prefix}layers.{}.ple.", ple.layer);
	let mut kind = None;
	let mut packed = Vec::new();
	let mut int8 = Vec::new();
	let mut scales = Vec::with_capacity(ple.n_shards);
	let mut unit = 0.0f32;
	for sh in 0..ple.n_shards {
		let name = format!("{base}ple_embedding.ngram_embedding.shard_{sh}.weight");
		let shard = read_ple_shard(fq, &name)?;
		kind = Some(table_kind(kind, shard.kind(), &name)?);
		match shard.rows {
			PleShardRows::PackedT4(w) => {
				unit = shard.unit;
				packed.push(HostMappedBuf::from_slice(&w)?);
			}
			PleShardRows::Int8Row(b) => int8.push(HostMappedBuf::from_slice(&b)?),
		}
		scales.push(HostMappedBuf::from_slice(&shard.scales)?);
	}
	let rows = match kind {
		Some(PleTableKind::Int8Row) => PleHostRows::Int8Row(int8),
		_ => PleHostRows::PackedT4(packed),
	};
	Ok(Arc::new(PleHostTable { rows, scales, unit }))
}

pub(super) fn load_ple(
	fq: &Fitq, geom: &QwenGeom, ple: PleConfig, plan: &ShardPlan,
	host_table: Option<&Arc<PleHostTable>>, s: Stream,
) -> Result<PleWeights, String> {
	let base = format!("{}layers.{}.ple.", geom.tensor_prefix, ple.layer);
	let (kind, shard_base, n_local_shards, needs_allreduce, unit, storage, st_ptrs, sc_ptrs) =
		match ple.placement {
			PlePlacement::HostMapped => {
				let tbl = host_table.ok_or("missing shared PleHostTable")?;
				let mut sp = Vec::with_capacity(ple.n_shards);
				let kind = match &tbl.rows {
					PleHostRows::PackedT4(st) => {
						for b in st {
							sp.push(b.dev_ptr()? as u64);
						}
						PleTableKind::PackedT4
					}
					PleHostRows::Int8Row(rows) => {
						for b in rows {
							sp.push(b.dev_ptr()? as u64);
						}
						PleTableKind::Int8Row
					}
				};
				let mut cp = Vec::with_capacity(ple.n_shards);
				for b in &tbl.scales {
					cp.push(b.dev_ptr()? as u64);
				}
				(
					kind,
					0,
					ple.n_shards,
					false,
					tbl.unit,
					PleStorage::HostMapped { _table: Arc::clone(tbl) },
					sp,
					cp,
				)
			}
			PlePlacement::Vram => {
				let shard_base = plan.ple_shard_start;
				let n_local = plan.ple_shard_end - plan.ple_shard_start;
				let mut packed = Vec::with_capacity(n_local);
				let mut int8 = Vec::with_capacity(n_local);
				let mut scales = Vec::with_capacity(n_local);
				let mut sp = Vec::with_capacity(n_local);
				let mut cp = Vec::with_capacity(n_local);
				let mut unit = 0.0f32;
				let mut kind = None;
				for sh in shard_base..shard_base + n_local {
					let name = format!("{base}ple_embedding.ngram_embedding.shard_{sh}.weight");
					let shard = read_ple_shard(fq, &name)?;
					kind = Some(table_kind(kind, shard.kind(), &name)?);
					match shard.rows {
						PleShardRows::PackedT4(w) => {
							unit = shard.unit;
							let db = DevBuf::from_slice(&w, s);
							sp.push(db.ptr() as u64);
							packed.push(db);
						}
						PleShardRows::Int8Row(b) => {
							let db = DevBuf::from_slice(&b, s);
							sp.push(db.ptr() as u64);
							int8.push(db);
						}
					}
					let db_sc = DevBuf::from_slice(&shard.scales, s);
					cp.push(db_sc.ptr() as u64);
					scales.push(db_sc);
				}
				let rows = match kind {
					Some(PleTableKind::Int8Row) => PleVramRows::Int8Row { _rows: int8 },
					_ => PleVramRows::PackedT4 { _streams: packed },
				};
				(
					kind.unwrap_or(PleTableKind::PackedT4),
					shard_base,
					n_local,
					plan.tp > 1,
					unit,
					PleStorage::Vram { _rows: rows, _scales: scales },
					sp,
					cp,
				)
			}
		};

	Ok(PleWeights {
		kind,
		shard_base,
		n_local_shards,
		needs_allreduce,
		unit,
		_storage: storage,
		shard_rows_ptrs: DevBuf::from_slice(&st_ptrs, s),
		shard_scales_ptrs: DevBuf::from_slice(&sc_ptrs, s),
		key_proj: load_plain8_full(fq, &format!("{base}key_proj.weight"), true, true, s)?,
		value_proj: load_plain8_full(fq, &format!("{base}value_proj.weight"), false, true, s)?,
		norm_key: upload_bf16(fq, &format!("{base}norm_key.weight"), s)?,
		norm_query: upload_bf16(fq, &format!("{base}norm_query.weight"), s)?,
		norm_conv: upload_bf16(fq, &format!("{base}norm_conv.weight"), s)?,
		conv1d: upload_bf16(fq, &format!("{base}conv1d.weight"), s)?,
	})
}

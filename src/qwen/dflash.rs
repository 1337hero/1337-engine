//! DFlash2 5-layer parallel block drafter sharded across TP=1/2 (reusing target `lm_head`,
//! optionally restricted to the drafter's `hot_vocab` subset).

use std::path::{Path, PathBuf};
use std::ptr;
use std::time::Instant;

use serde_json::Value;

use crate::fitq::{Fitq, RecordKind};
use crate::hip::{self, DevBuf, FinegrainedBuf, Stream};
use crate::qwen::engine::MAX_VERIFY_ROWS;
use crate::qwen::geom::{QwenGeom, TargetAnchor};
use crate::qwen::weights::{
	PackedDev as ContainerPacked, Plain8Dev, ProjDev, load_drafter_linear, load_lm_head_hot_rows,
};
use crate::qwen::{EPS, HIDDEN, VOCAB};

pub const DF2_LAYERS: usize = 5;
pub const DF2_BLOCK: usize = 8;
pub const DF2_DRAFT_K: usize = 7;
pub const DF2_WINDOW: usize = 2048;
pub const DF2_FF: usize = 6144;
pub const DF2_MASK_ID: i32 = 248_077;
pub const DF2_TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
pub const DF2_XS: usize = 256;

/// Drafter KV rows (fp16) per rank's context ring: the drafter's 2 KV heads split over `tp`
/// ranks. A drafter only loads at `tp` 1 or 2, so a wider TP reserves none.
pub fn drafter_kv_rows(tp: usize) -> usize {
	if tp <= 2 { (2 / tp) * 128 } else { 0 }
}

/// Tile decoder the drafter's linears dispatch on: v1 `t6`, or a v2 `fq` code id.
#[derive(Clone, Copy)]
enum PackedCode {
	LegacyT6,
	Fq(i32),
}

/// A drafter linear, dereferencing to the container layout its kernels read.
struct PackedDev {
	dev: ContainerPacked,
	code: PackedCode,
}

impl std::ops::Deref for PackedDev {
	type Target = ContainerPacked;

	fn deref(&self) -> &ContainerPacked {
		&self.dev
	}
}

impl PackedDev {
	fn sign_ptr(&self) -> *const u32 {
		self.sign_in.as_ref().map_or(ptr::null(), |b| b.ptr())
	}
}

/// A drafter linear: either a packed trellis projection (`t6` or v2 `fq4`/`fq5`/`fq6`) or a
/// `plain8` projection (unrotated `rot_in=1` or rotated `rot_in=128`).
enum DraftLinear {
	Packed(PackedDev),
	Plain8(Plain8Dev),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LinearKind {
	LegacyT6,
	Fq,
	Plain8Unrot,
	Plain8Rot128,
}

impl DraftLinear {
	fn kind(&self) -> LinearKind {
		match self {
			Self::Packed(p) => match p.code {
				PackedCode::LegacyT6 => LinearKind::LegacyT6,
				PackedCode::Fq(_) => LinearKind::Fq,
			},
			Self::Plain8(p) => {
				if p.rot_in == 1 {
					LinearKind::Plain8Unrot
				} else {
					LinearKind::Plain8Rot128
				}
			}
		}
	}

	fn sign_ptr(&self) -> *const u32 {
		match self {
			Self::Packed(p) => p.sign_ptr(),
			Self::Plain8(p) => p.sign_in.as_ref().map_or(ptr::null(), |b| b.ptr()),
		}
	}

	fn rot_in(&self) -> usize {
		match self {
			Self::Packed(p) => p.rot_in,
			Self::Plain8(p) => p.rot_in,
		}
	}
}

struct HotHeadRank {
	proj: ProjDev,
	ids: DevBuf<i32>,
	n: usize,
}

struct Df2Layer {
	input_ln: DevBuf<u16>,
	post_ln: DevBuf<u16>,
	q_norm: DevBuf<u16>,
	k_norm: DevBuf<u16>,
	q_proj: DraftLinear,
	k_proj: DraftLinear,
	v_proj: DraftLinear,
	o_proj: DraftLinear,
	gate_proj: DraftLinear,
	up_proj: DraftLinear,
	down_proj: DraftLinear,
	attn_conv_kp: DevBuf<u16>,   // [512, 2048]
	attn_conv_base: DevBuf<u16>, // [2, 2, 2048]
	mlp_conv_kp: DevBuf<u16>,    // [512, 2048]
	mlp_conv_base: DevBuf<u16>,  // [2, 2, 2048]
}

struct QuantScratch {
	xq: DevBuf<i8>,
	xd: DevBuf<f32>,
	xtot: DevBuf<f32>,
}

struct Df2P2p {
	scratch: FinegrainedBuf<u64>,
	flags: FinegrainedBuf<u64>,
	seq_ctrs: DevBuf<u32>,
	peer_scratch: *mut u64,
	peer_flags: *mut u64,
	top16_buf: FinegrainedBuf<u64>,
	top16_flags: FinegrainedBuf<u64>,
	top16_seq: DevBuf<u32>,
	peer_top16_buf: *mut u64,
	peer_top16_flags: *mut u64,
}

#[allow(dead_code)]
struct Df2Rank {
	dev: usize,
	s: Stream,
	fc: DraftLinear,
	hidden_norm: DevBuf<u16>,
	norm: DevBuf<u16>,
	layers: Vec<Df2Layer>,
	hot_head: Option<HotHeadRank>,
	// 2048-row sliding context KV rings per layer and slot (fp16, [DF2_WINDOW, hkv_local * 128]),
	// laid out [layer][slot]. Slot rings are independent so each slot's context is its own.
	kr: Vec<DevBuf<u16>>,
	vr: Vec<DevBuf<u16>>,
	ctx_pos_buf: DevBuf<i32>,
	// Context store scratch
	cat5: DevBuf<f32>,
	ax: DevBuf<f32>,
	axn: DevBuf<f32>,
	ck: DevBuf<f32>,
	cv: DevBuf<f32>,
	ctx_q: QuantScratch,
	// Draft block scratch, sized for every slot: 8 rows per slot, 7 drafts per slot
	h: DevBuf<f32>,
	n_buf: DevBuf<f32>,
	cf: DevBuf<f32>,
	a_buf: DevBuf<f32>,
	q_buf: DevBuf<f32>,
	bk_buf: DevBuf<f32>,
	bv_buf: DevBuf<f32>,
	mg_buf: DevBuf<f32>,
	mu_buf: DevBuf<f32>,
	h_draft: DevBuf<f32>,
	q_scratch: [QuantScratch; 3],
	// Device-resident metadata, [layer][slot] layout. Host boxes stay pinned so the async
	// uploads queued by a draft pass stay valid until the pass synchronizes the stream.
	pos_rows: DevBuf<i32>,
	draft_meta_buf: DevBuf<i32>,
	host_draft_meta: Box<[i32]>,
	host_pos_rows: Box<[i32]>,
	host_ctx_pos: Box<[i32]>,
	// Rank-local error flag
	err: DevBuf<i32>,
	// Selector scratch, sized for every slot: 8 rows per slot, 7 drafts per slot
	sel_h: DevBuf<f32>,
	sel_cand: DevBuf<i32>,
	sel_unary: DevBuf<f32>,
	sel_scores: DevBuf<f32>,
	draft_ids: DevBuf<i32>,
	top16_cand: DevBuf<i32>,
	top16_unary: DevBuf<f32>,
	top16_part_i: DevBuf<i32>,
	top16_part_v: DevBuf<f32>,
	// BAR1 P2P state (used when tp == 2), sized for every slot
	p2p: Df2P2p,
}

#[allow(dead_code)]
pub struct Df2Selector {
	hidden_proj: DevBuf<u16>, // [256, 2048]
	pred_cb: DevBuf<u16>,     // [248320, 256]
	succ_cb: DevBuf<u16>,     // [248320, 256]
}

#[allow(dead_code)]
pub struct DFlash2Drafter {
	tp: usize,
	pub n_slots: usize,
	hq_local: usize,
	hkv_local: usize,
	ff_local: usize,
	q_rows: usize,
	kv_rows: usize,
	ranks: Vec<Df2Rank>,
	selector: Df2Selector,
}

/// The drafter's fused q/k/v and gate/up paths dispatch on one linear mode across a container.
fn require_uniform_linears(fc: &DraftLinear, layers: &[Df2Layer]) -> Result<LinearKind, String> {
	let want = fc.kind();
	for (i, l) in layers.iter().enumerate() {
		for p in [&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj, &l.gate_proj, &l.up_proj, &l.down_proj] {
			if p.kind() != want {
				return Err(format!("drafter layer {i}: linears mix storage/rotation modes"));
			}
		}
	}
	Ok(want)
}

/// Resolve a drafter path: FITQ 2.0 folders hold `fitq_manifest.json` directly, whereas legacy
/// v1 drafter directories hold `drafter.fitq`.
fn resolve_drafter_path(path: &Path) -> PathBuf {
	if path.is_dir() {
		if path.join("fitq_manifest.json").is_file() {
			return path.to_path_buf();
		}
		let legacy = path.join("drafter.fitq");
		if legacy.is_file() {
			return legacy;
		}
	}
	path.to_path_buf()
}

/// Parse and validate an optional `hot_vocab` `exact` `U32` tensor (`K > 0`, `K % 128 == 0`,
/// unique token IDs in `0..vocab`).
fn parse_hot_vocab(fq: &Fitq, vocab: usize) -> Result<Option<Vec<u32>>, String> {
	let Ok(rec) = fq.get("hot_vocab") else {
		return Ok(None);
	};
	let RecordKind::Exact { dtype, data } = &rec.kind else {
		return Err("hot_vocab: expected exact U32 tensor".to_string());
	};
	if dtype != "U32" {
		return Err(format!("hot_vocab: expected dtype U32, got {dtype}"));
	}
	if rec.shape.len() != 1 {
		return Err(format!("hot_vocab: expected 1D shape [K], got {:?}", rec.shape));
	}
	let k = rec.shape[0];
	if k == 0 || !k.is_multiple_of(128) {
		return Err(format!("hot_vocab: length {k} must be a positive multiple of 128"));
	}
	if k > vocab {
		return Err(format!("hot_vocab: length {k} exceeds model vocab {vocab}"));
	}
	let want_bytes = k.checked_mul(4).ok_or("hot_vocab: byte length overflows")?;
	if data.len != want_bytes {
		return Err(format!("hot_vocab: payload holds {} bytes, expected {want_bytes}", data.len));
	}
	let raw = fq.read_span(*data).map_err(|e| format!("hot_vocab: {e}"))?;
	let mut ids = Vec::with_capacity(k);
	let mut seen = vec![false; vocab];
	for chunk in raw.as_chunks::<4>().0 {
		let id = u32::from_le_bytes(*chunk);
		let idx = id as usize;
		if idx >= vocab || id > i32::MAX as u32 {
			return Err(format!("hot_vocab: token id {id} out of range (vocab={vocab})"));
		}
		if std::mem::replace(&mut seen[idx], true) {
			return Err(format!("hot_vocab: duplicate token id {id}"));
		}
		ids.push(id);
	}
	Ok(Some(ids))
}

fn bytes_to_u16(raw: &[u8]) -> Vec<u16> {
	raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect()
}

fn load_bf16(fq: &Fitq, name: &str, s: Stream) -> Result<DevBuf<u16>, String> {
	let rec = fq.get(name)?;
	let RecordKind::Exact { dtype, data } = &rec.kind else {
		return Err(format!("{name}: expected exact BF16"));
	};
	if dtype != "BF16" {
		return Err(format!("{name}: expected BF16, got {dtype}"));
	}
	let raw = fq.read_span(*data).map_err(|e| format!("{name}: {e}"))?;
	Ok(DevBuf::from_slice(&bytes_to_u16(&raw), s))
}

/// Load one drafter linear (`t6`, v2 `fq4`/`fq5`/`fq6`, or `plain8`), slicing rows or columns
/// for this rank's TP shard.
fn load_linear_slice(
	fq: &Fitq, name: &str, row_range: Option<(usize, usize)>, col_range: Option<(usize, usize)>,
	s: Stream,
) -> Result<DraftLinear, String> {
	match load_drafter_linear(fq, name, row_range, col_range, s)? {
		ProjDev::Packed(dev) => {
			let code = match (dev.fq_id, dev.is_t6) {
				(Some(id), _) => PackedCode::Fq(id),
				(None, true) => PackedCode::LegacyT6,
				(None, false) => {
					return Err(format!("{name}: drafter linears need t6, an fq code, or plain8, got t4"));
				}
			};
			Ok(DraftLinear::Packed(PackedDev { dev, code }))
		}
		ProjDev::Plain8(dev) => Ok(DraftLinear::Plain8(dev)),
		ProjDev::Exact(_) => Err(format!("{name}: drafter linears must be packed or plain8")),
	}
}

/// The target a drafter declares it was converted for (`meta.drafter.target`).
fn declared_target_anchor(meta: &Value, origin: &str) -> Result<TargetAnchor, String> {
	crate::qwen::geom::declared_anchor(meta, &["drafter", "target"], origin)
}

/// Reject a drafter whose anchor names a different checkpoint than the one it will speculate for.
fn require_matching_anchor(declared: &TargetAnchor, target: &TargetAnchor) -> Result<(), String> {
	crate::qwen::geom::require_matching_anchor("drafter", declared, target)
}

impl DFlash2Drafter {
	/// Load the DFlash2 block drafter sharded across `devs_and_streams` (`TP=1` or `TP=2`).
	pub fn load(
		path: &Path, target_dir: &Path, devs_and_streams: &[(usize, Stream)], geom: &QwenGeom,
		n_slots: usize,
	) -> Result<Self, String> {
		if geom.hidden != HIDDEN || geom.vocab != VOCAB || geom.rms_norm_eps != EPS {
			return Err(format!(
				"DFlash2 drafter is built for hidden={HIDDEN} vocab={VOCAB} eps={EPS}, \
                 model has hidden={} vocab={} eps={}",
				geom.hidden, geom.vocab, geom.rms_norm_eps
			));
		}
		if geom.hc_streams() != 4 {
			return Err(format!(
				"DFlash2 drafter needs 4 hyper-connection streams, model has {}",
				geom.hc_streams()
			));
		}
		let tp = devs_and_streams.len();
		if tp != 1 && tp != 2 {
			return Err(format!("DFlash2 drafter supports TP=1 or TP=2 (KV heads=2), got TP={tp}"));
		}
		// Number of draft slots the server runs at once (the engine's slot count): the rings and
		// scratch buffers are sized per slot so every slot keeps its own context and state.
		if n_slots == 0 || n_slots > MAX_VERIFY_ROWS / DF2_BLOCK {
			return Err(format!("DFlash2 drafter n_slots {n_slots} out of range (1..=8)"));
		}
		let fq_path = resolve_drafter_path(path);
		let fq = Fitq::open(&fq_path)?;
		let hq_local = 16 / tp;
		let hkv_local = 2 / tp;
		let ff_local = DF2_FF / tp;
		let q_rows = hq_local * 128;
		let kv_rows = drafter_kv_rows(tp);

		let t0 = Instant::now();
		let target = geom.target_anchor.as_ref().ok_or_else(|| {
			"target geometry carries no config.json anchor, cannot pair it with a drafter".to_string()
		})?;
		let declared = declared_target_anchor(&fq.meta, &fq.path.display().to_string())?;
		require_matching_anchor(&declared, target)?;
		eprintln!(
			"dflash2: anchored to {} target config.json sha256 {}",
			declared.model_type, declared.config_sha256
		);

		let hot_vocab = parse_hot_vocab(&fq, geom.vocab)?;
		let target_fq = if hot_vocab.is_some() { Some(Fitq::open(target_dir)?) } else { None };
		if let Some(hv) = &hot_vocab {
			eprintln!(
				"dflash2: restricting drafter lm_head to hot_vocab ({} / {} tokens)",
				hv.len(),
				geom.vocab
			);
		}

		let mut ranks = Vec::with_capacity(tp);
		for (ri, &(dev, s)) in devs_and_streams.iter().enumerate() {
			hip::set_device(dev);
			let fc = load_linear_slice(&fq, "fc.weight", None, None, s)?;
			let hidden_norm = load_bf16(&fq, "hidden_norm.weight", s)?;
			let norm = load_bf16(&fq, "norm.weight", s)?;

			let q_r = (ri * q_rows, (ri + 1) * q_rows);
			let kv_r = (ri * kv_rows, (ri + 1) * kv_rows);
			let ff_r = (ri * ff_local, (ri + 1) * ff_local);

			let mut layers = Vec::with_capacity(DF2_LAYERS);
			let mut kr = Vec::with_capacity(DF2_LAYERS);
			let mut vr = Vec::with_capacity(DF2_LAYERS);
			for i in 0..DF2_LAYERS {
				let p = format!("layers.{i}.");
				layers.push(Df2Layer {
					input_ln: load_bf16(&fq, &format!("{p}input_layernorm.weight"), s)?,
					post_ln: load_bf16(&fq, &format!("{p}post_attention_layernorm.weight"), s)?,
					q_norm: load_bf16(&fq, &format!("{p}self_attn.q_norm.weight"), s)?,
					k_norm: load_bf16(&fq, &format!("{p}self_attn.k_norm.weight"), s)?,
					q_proj: load_linear_slice(&fq, &format!("{p}self_attn.q_proj.weight"), Some(q_r), None, s)?,
					k_proj: load_linear_slice(&fq, &format!("{p}self_attn.k_proj.weight"), Some(kv_r), None, s)?,
					v_proj: load_linear_slice(&fq, &format!("{p}self_attn.v_proj.weight"), Some(kv_r), None, s)?,
					o_proj: load_linear_slice(&fq, &format!("{p}self_attn.o_proj.weight"), None, Some(q_r), s)?,
					gate_proj: load_linear_slice(&fq, &format!("{p}mlp.gate_proj.weight"), Some(ff_r), None, s)?,
					up_proj: load_linear_slice(&fq, &format!("{p}mlp.up_proj.weight"), Some(ff_r), None, s)?,
					down_proj: load_linear_slice(&fq, &format!("{p}mlp.down_proj.weight"), None, Some(ff_r), s)?,
					attn_conv_kp: load_bf16(&fq, &format!("{p}attention_conv.kernel_projection.weight"), s)?,
					attn_conv_base: load_bf16(&fq, &format!("{p}attention_conv.base_kernel"), s)?,
					mlp_conv_kp: load_bf16(&fq, &format!("{p}mlp_conv.kernel_projection.weight"), s)?,
					mlp_conv_base: load_bf16(&fq, &format!("{p}mlp_conv.base_kernel"), s)?,
				});
				// One buffer per layer holding `n_slots` rings back to back: the batched kernels
				// address a row's slot as `kr + (row / 8) * slot_stride`.
				kr.push(DevBuf::zeroed(n_slots * DF2_WINDOW * kv_rows, s));
				vr.push(DevBuf::zeroed(n_slots * DF2_WINDOW * kv_rows, s));
			}

			let _mode = require_uniform_linears(&fc, &layers)?;

			let hot_head = if let (Some(hv), Some(tfq)) = (&hot_vocab, &target_fq) {
				let per_rank = hv.len() / tp;
				let sub = &hv[ri * per_rank..(ri + 1) * per_rank];
				let proj = load_lm_head_hot_rows(tfq, "lm_head.weight", sub, geom.hidden, s)?;
				let ids_i32: Vec<i32> = sub.iter().map(|&id| id as i32).collect();
				Some(HotHeadRank { proj, ids: DevBuf::from_slice(&ids_i32, s), n: sub.len() })
			} else {
				None
			};

			let draft_blks = (ff_local.max(HIDDEN)) / 32;
			let make_draft_q = || QuantScratch {
				xq: DevBuf::new(draft_blks * n_slots * DF2_BLOCK * 32),
				xd: DevBuf::new(draft_blks * n_slots * DF2_BLOCK),
				xtot: DevBuf::new(n_slots * DF2_BLOCK),
			};
			let n_rows = n_slots * DF2_BLOCK;
			let n_drafts = n_slots * DF2_DRAFT_K;
			let p2p = Df2P2p {
				scratch: FinegrainedBuf::zeroed(if tp > 1 { 2 * 16 * 256 } else { 0 }, s),
				flags: FinegrainedBuf::zeroed(if tp > 1 { 2 * 16 } else { 0 }, s),
				seq_ctrs: DevBuf::zeroed(if tp > 1 { 16 } else { 0 }, s),
				peer_scratch: ptr::null_mut(),
				peer_flags: ptr::null_mut(),
				top16_buf: FinegrainedBuf::zeroed(if tp > 1 && ri == 0 { 2 * n_slots * 112 } else { 0 }, s),
				top16_flags: FinegrainedBuf::zeroed(if tp > 1 && ri == 0 { 2 * n_slots } else { 0 }, s),
				top16_seq: DevBuf::zeroed(usize::from(tp > 1), s),
				peer_top16_buf: ptr::null_mut(),
				peer_top16_flags: ptr::null_mut(),
			};

			ranks.push(Df2Rank {
				dev,
				s,
				fc,
				hidden_norm,
				norm,
				layers,
				hot_head,
				kr,
				vr,
				cat5: DevBuf::new(DF2_XS * 10240),
				ax: DevBuf::new(DF2_XS * HIDDEN),
				axn: DevBuf::new(DF2_XS * HIDDEN),
				ck: DevBuf::new(DF2_XS * kv_rows),
				cv: DevBuf::new(DF2_XS * kv_rows),
				ctx_q: QuantScratch {
					xq: DevBuf::new(320 * DF2_XS * 32),
					xd: DevBuf::new(320 * DF2_XS),
					xtot: DevBuf::new(DF2_XS),
				},
				h: DevBuf::new(n_rows * HIDDEN),
				n_buf: DevBuf::new(n_rows * HIDDEN),
				cf: DevBuf::new(n_rows * 512),
				a_buf: DevBuf::new(n_rows * HIDDEN),
				q_buf: DevBuf::new(n_rows * q_rows),
				bk_buf: DevBuf::new(n_rows * kv_rows),
				bv_buf: DevBuf::new(n_rows * kv_rows),
				mg_buf: DevBuf::new(n_rows * ff_local),
				mu_buf: DevBuf::new(n_rows * ff_local),
				h_draft: DevBuf::new(n_drafts * HIDDEN),
				q_scratch: [make_draft_q(), make_draft_q(), make_draft_q()],
				ctx_pos_buf: DevBuf::new(n_slots),
				draft_meta_buf: DevBuf::new(2 * n_slots),
				pos_rows: DevBuf::new(n_rows),
				sel_h: DevBuf::new(n_drafts * 256),
				sel_cand: DevBuf::new(n_drafts * 16),
				sel_unary: DevBuf::new(n_drafts * 16),
				sel_scores: DevBuf::new(n_drafts * 256),
				draft_ids: DevBuf::new(n_drafts),
				top16_cand: DevBuf::new(n_drafts * 16),
				top16_unary: DevBuf::new(n_drafts * 16),
				top16_part_i: DevBuf::new(n_drafts * 256),
				top16_part_v: DevBuf::new(n_drafts * 256),
				host_draft_meta: vec![0i32; 2 * n_slots].into_boxed_slice(),
				host_pos_rows: vec![0i32; n_rows].into_boxed_slice(),
				host_ctx_pos: vec![0i32; n_slots].into_boxed_slice(),
				err: DevBuf::new(1),
				p2p,
			});
		}

		if tp == 2 {
			let s0 = ranks[0].p2p.scratch.ptr();
			let f0 = ranks[0].p2p.flags.ptr();
			let s1 = ranks[1].p2p.scratch.ptr();
			let f1 = ranks[1].p2p.flags.ptr();
			let t0_buf = ranks[0].p2p.top16_buf.ptr();
			let t0_flg = ranks[0].p2p.top16_flags.ptr();
			ranks[0].p2p.peer_scratch = s1;
			ranks[0].p2p.peer_flags = f1;
			ranks[1].p2p.peer_scratch = s0;
			ranks[1].p2p.peer_flags = f0;
			ranks[1].p2p.peer_top16_buf = t0_buf;
			ranks[1].p2p.peer_top16_flags = t0_flg;
		}

		// Candidate selector lives on GPU 0.
		let (dev0, s0) = devs_and_streams[0];
		hip::set_device(dev0);
		let selector = Df2Selector {
			hidden_proj: load_bf16(&fq, "candidate_selector.hidden_projection.weight", s0)?,
			pred_cb: load_bf16(&fq, "candidate_selector.predecessor_codebook", s0)?,
			succ_cb: load_bf16(&fq, "candidate_selector.successor_codebook", s0)?,
		};

		for r in &ranks {
			hip::set_device(r.dev);
			hip::sync(r.s);
		}
		eprintln!("dflash2: loaded 5-layer drafter (TP={tp}) in {:.2}s", t0.elapsed().as_secs_f64());

		Ok(Self { tp, n_slots, hq_local, hkv_local, ff_local, q_rows, kv_rows, ranks, selector })
	}

	pub fn reset_p2p(&self) {
		if self.tp <= 1 {
			return;
		}
		for r in &self.ranks {
			hip::set_device(r.dev);
			r.p2p.flags.zero(r.s);
			r.p2p.seq_ctrs.zero(r.s);
			r.p2p.top16_flags.zero(r.s);
			r.p2p.top16_seq.zero(r.s);
		}
	}

	pub fn h_draft_ptr(&self, rank_idx: usize) -> *const f32 {
		self.ranks[rank_idx].h_draft.ptr()
	}

	pub fn hot_head(&self, rank_idx: usize) -> Option<(&ProjDev, *const i32, usize)> {
		self.ranks[rank_idx].hot_head.as_ref().map(|h| (&h.proj, h.ids.ptr() as *const i32, h.n))
	}

	#[allow(dead_code)]
	pub fn draft_ids_buf(&self) -> &DevBuf<i32> {
		&self.ranks[0].draft_ids
	}

	#[allow(dead_code)]
	pub fn draft_ids_buf_rank(&self, rank_idx: usize) -> &DevBuf<i32> {
		&self.ranks[rank_idx].draft_ids
	}

	/// Upload every slot's `[pos0, anchor]` meta and its per-row absolute positions to every
	/// rank. Slots absent from `pos` keep pos0 0 and anchor 0; their drafts are ignored.
	pub fn upload_draft_inputs(&mut self, pos: &[(usize, (usize, u32))]) {
		let n_slots = self.n_slots;
		let mut pos0_by_slot = vec![0usize; n_slots];
		let mut anchor_by_slot = vec![0u32; n_slots];
		for &(s, (p, a)) in pos {
			if s < n_slots {
				pos0_by_slot[s] = p;
				anchor_by_slot[s] = a;
			}
		}
		for r in &mut self.ranks {
			hip::set_device(r.dev);
			for s in 0..n_slots {
				r.host_draft_meta[2 * s] = i32::try_from(pos0_by_slot[s]).expect("drafter pos0 overflow");
				r.host_draft_meta[2 * s + 1] =
					i32::try_from(anchor_by_slot[s]).expect("drafter anchor overflow");
				for t in 0..DF2_BLOCK {
					r.host_pos_rows[s * DF2_BLOCK + t] =
						i32::try_from(pos0_by_slot[s] + t).expect("drafter row position overflow");
				}
			}
			// SAFETY: the pinned host boxes outlive the queued copies (the draft pass syncs
			// `r.s` before any later call overwrites them).
			unsafe {
				r.draft_meta_buf.upload(&r.host_draft_meta[..], r.s);
				r.pos_rows.upload(&r.host_pos_rows[..], r.s);
			}
		}
	}

	/// Packed GEMM over `n` rows: v1 `t6` tiles or a v2 `fq` code with FP32 row scales.
	#[allow(clippy::too_many_arguments)]
	fn packed_gemm(
		r: &Df2Rank, w: &PackedDev, xq: *const i8, xd: *const f32, xtot: *const f32, xs: i32, b_off: i32,
		y: *mut f32, n: i32,
	) {
		// SAFETY: `xq`/`xd`/`xtot` hold `xs` rows of `[w.cols]`, `y` holds `n` rows of `[w.rows]`,
		// and the weight buffers live on `r.dev`; `n <= 16`.
		unsafe {
			match w.code {
				PackedCode::Fq(id) => hip::fk_packed_code(
					r.s,
					id,
					w.streams.ptr(),
					w.s_row.ptr_f32(),
					w.unit,
					xq,
					xd,
					xtot,
					xs,
					b_off,
					y,
					w.rows as i64,
					w.cols as i32,
					n,
					w.rows as i32,
				),
				PackedCode::LegacyT6 => hip::fk_packed(
					r.s,
					1,
					w.streams.ptr(),
					w.s_row.ptr_u16(),
					w.unit,
					xq,
					xd,
					xtot,
					xs,
					b_off,
					y,
					w.rows as i64,
					w.cols as i32,
					n,
					w.rows as i32,
				),
			}
		}
	}

	fn plain8_gemm(
		r: &Df2Rank, w: &Plain8Dev, xq: *const i8, xd: *const f32, xs: i32, y: *mut f32, rows: usize,
	) {
		// SAFETY: `xq`/`xd` hold `xs` rows of `[w.cols]`, `y` holds `rows` rows of `[w.rows]`,
		// and `w`'s tiled weights and scales live on `r.dev`.
		unsafe {
			if rows <= 16 {
				if w.s_row.is_f32() {
					hip::fk_plain8_tiled_f32(
						r.s,
						w.u8_w.ptr(),
						w.s_row.ptr_f32(),
						xq,
						xd,
						xs,
						0,
						y,
						w.rows as i64,
						w.cols as i32,
						rows as i32,
						w.rows as i32,
					);
				} else {
					hip::fk_plain8_tiled(
						r.s,
						w.u8_w.ptr(),
						w.s_row.ptr_u16(),
						xq,
						xd,
						xs,
						0,
						y,
						w.rows as i64,
						w.cols as i32,
						rows as i32,
						w.rows as i32,
					);
				}
			} else if w.s_row.is_f32() {
				hip::fk_plain8_tiled_m64_f32(
					r.s,
					w.u8_w.ptr(),
					w.s_row.ptr_f32(),
					xq,
					xd,
					xs,
					0,
					y,
					w.rows as i64,
					w.cols as i32,
					rows as i32,
					w.rows as i32,
				);
			} else {
				hip::fk_plain8_tiled_m64(
					r.s,
					w.u8_w.ptr(),
					w.s_row.ptr_u16(),
					xq,
					xd,
					xs,
					0,
					y,
					w.rows as i64,
					w.cols as i32,
					rows as i32,
					w.rows as i32,
				);
			}
		}
	}

	fn run_ctx_linear(r: &Df2Rank, w: &DraftLinear, x: *const f32, y: *mut f32, b: usize) {
		let xs = DF2_XS as i32;
		let cols = match w {
			DraftLinear::Packed(p) => p.cols,
			DraftLinear::Plain8(p) => p.cols,
		};
		let xtot_ptr = match w {
			DraftLinear::Packed(_) => r.ctx_q.xtot.ptr(),
			DraftLinear::Plain8(_) => ptr::null_mut(),
		};
		// SAFETY: all context scratch buffers and weights live on `r.dev`.
		unsafe {
			hip::fk_had_quant(
				r.s,
				x,
				w.sign_ptr(),
				cols as i32,
				w.rot_in() as i32,
				b as i32,
				r.ctx_q.xq.ptr(),
				r.ctx_q.xd.ptr(),
				xtot_ptr,
				xs,
			);
		}
		match w {
			DraftLinear::Packed(p) => {
				let mut b_off = 0usize;
				while b_off < b {
					let n = (b - b_off).min(16);
					// SAFETY: the chunk stays inside the `b`-row quantized scratch and the output bounds.
					unsafe {
						Self::packed_gemm(
							r,
							p,
							r.ctx_q.xq.ptr(),
							r.ctx_q.xd.ptr(),
							r.ctx_q.xtot.ptr(),
							xs,
							b_off as i32,
							y.add(b_off * p.rows),
							n as i32,
						);
					}
					b_off += n;
				}
			}
			DraftLinear::Plain8(p) => Self::plain8_gemm(r, p, r.ctx_q.xq.ptr(), r.ctx_q.xd.ptr(), xs, y, b),
		}
	}

	/// Store `m` newly accepted target tap rows from `taps` (`[5, tap_stride_rows, 2048]`) on
	/// rank `rank_idx` into that rank's per-slot 5-layer sliding context KV rings starting at
	/// `pos0`. Slot 0's rings live at `[layer * n_slots + slot]`; other slots' rings are
	/// untouched.
	#[allow(clippy::too_many_arguments)]
	pub fn store_context_rank(
		&mut self, rank_idx: usize, taps: *const f32, tap_stride_rows: usize, m: usize, pos0: usize,
		slot: usize, sync_before_upload: bool,
	) {
		if m == 0 {
			return;
		}
		assert!(m <= DF2_XS);
		let hkv_local = self.hkv_local;
		let kv_dim = hkv_local * 128;
		let r = &mut self.ranks[rank_idx];
		hip::set_device(r.dev);
		if sync_before_upload {
			hip::sync(r.s);
		}
		r.host_ctx_pos[slot] = i32::try_from(pos0).expect("drafter ctx_pos overflow");
		// SAFETY: each slot owns its own pinned host entry and device entry, so back-to-back
		// stores for different slots never overwrite an in-flight copy; the same slot's next
		// upload is ordered by `sync_before_upload` (stream slices) or the forward sync.
		let ctx_pos_ptr = unsafe { r.ctx_pos_buf.ptr().add(slot) };
		unsafe {
			r.ctx_pos_buf.upload_at(slot, &r.host_ctx_pos[slot..slot + 1], r.s);
			hip::fk_df2_cat5(r.s, taps, tap_stride_rows as i32, r.cat5.ptr(), m as i32);
		}
		Self::run_ctx_linear(r, &r.fc, r.cat5.ptr(), r.ax.ptr(), m);
		// SAFETY: all context scratch buffers and KV rings live on `r.dev`.
		unsafe {
			hip::fk_df2_rms(r.s, r.ax.ptr(), r.hidden_norm.ptr(), r.axn.ptr(), HIDDEN as i32, m as i32, EPS);
		}
		for i in 0..DF2_LAYERS {
			let l = &r.layers[i];
			Self::run_ctx_linear(r, &l.k_proj, r.axn.ptr(), r.ck.ptr(), m);
			Self::run_ctx_linear(r, &l.v_proj, r.axn.ptr(), r.cv.ptr(), m);
			// SAFETY: `ck`/`cv` hold `[m, kv_dim]` and each layer's ring buffer holds
			// `n_slots` rings of `[DF2_WINDOW, kv_dim]`; this slot's rings are at `slot * stride`.
			let ring_off = slot * DF2_WINDOW * kv_dim;
			let kr = unsafe { r.kr[i].ptr().add(ring_off) };
			let vr = unsafe { r.vr[i].ptr().add(ring_off) };
			unsafe {
				hip::fk_df2_hnr(
					r.s,
					r.ck.ptr(),
					kv_dim as i32,
					l.k_norm.ptr(),
					m as i32,
					hkv_local as i32,
					ctx_pos_ptr,
					EPS,
				);
				hip::fk_df2_ring_write(r.s, r.ck.ptr(), kr, m as i32, kv_dim as i32, ctx_pos_ptr);
				hip::fk_df2_ring_write(r.s, r.cv.ptr(), vr, m as i32, kv_dim as i32, ctx_pos_ptr);
			}
		}
	}

	/// Copy `slot`'s five context KV rings of `rank_idx` into snapshot region `region` of `pool`.
	///
	/// Region `region` is laid out `[layer][kr, vr]`, each ring `DF2_WINDOW * kv_rows` fp16 rows.
	pub fn save_slot_rings(
		&self, rank_idx: usize, slot: usize, pool: &DevBuf<u16>, region: usize, s: Stream,
	) {
		self.copy_slot_rings(rank_idx, slot, pool, region, s, true);
	}

	/// Copy snapshot region `region` of `pool` back over `slot`'s context KV rings of `rank_idx`.
	pub fn restore_slot_rings(
		&self, rank_idx: usize, slot: usize, pool: &DevBuf<u16>, region: usize, s: Stream,
	) {
		self.copy_slot_rings(rank_idx, slot, pool, region, s, false);
	}

	fn copy_slot_rings(
		&self, rank_idx: usize, slot: usize, pool: &DevBuf<u16>, region: usize, s: Stream, save: bool,
	) {
		assert!(slot < self.n_slots, "drafter slot {slot} out of range for {} slots", self.n_slots);
		let ring = DF2_WINDOW * self.kv_rows;
		let per_region = DF2_LAYERS * 2 * ring;
		let base = region * per_region;
		assert!(
			base + per_region <= pool.len(),
			"drafter snapshot region {region} exceeds the pool buffer ({} fp16 elements)",
			pool.len()
		);
		let r = &self.ranks[rank_idx];
		hip::set_device(r.dev);
		for i in 0..DF2_LAYERS {
			for (half, live) in [(0usize, &r.kr[i]), (1usize, &r.vr[i])] {
				let pool_off = base + (i * 2 + half) * ring;
				let live_off = slot * ring;
				// SAFETY: both ranges are `ring` fp16 elements inside live allocations on `r.dev`,
				// and `s` orders the copy against the slot's context stores and draft passes.
				unsafe {
					if save {
						hip::copy_d2d(pool.ptr().add(pool_off), live.ptr().add(live_off), ring, s);
					} else {
						hip::copy_d2d(live.ptr().add(live_off), pool.ptr().add(pool_off), ring, s);
					}
				}
			}
		}
	}

	/// Run a draft-block linear over `rows` quantized activation rows.
	#[allow(clippy::too_many_arguments)]
	fn run_linear_rows(
		r: &Df2Rank, w: &DraftLinear, xq: *const i8, xd: *const f32, xtot: *const f32, y: *mut f32,
		rows: usize,
	) {
		let xs = i32::try_from(rows).expect("draft row count overflow");
		match w {
			DraftLinear::Packed(p) => {
				let mut b_off = 0usize;
				while b_off < rows {
					let n = (rows - b_off).min(16);
					// SAFETY: all buffers live on `r.dev` and the chunk stays inside the `rows`-row slice.
					unsafe {
						Self::packed_gemm(r, p, xq, xd, xtot, xs, b_off as i32, y.add(b_off * p.rows), n as i32);
					}
					b_off += n;
				}
			}
			DraftLinear::Plain8(p) => Self::plain8_gemm(r, p, xq, xd, xs, y, rows),
		}
	}

	/// Fused q/k/v projection for one slot; v1 reads `t6` tiles and v2 per-matrix fq codes.
	#[allow(clippy::too_many_arguments)]
	fn qkv_packed(
		r: &Df2Rank, q: &PackedDev, k: &PackedDev, v: &PackedDev, q_rows: i32, kv_rows: i32, xs: i32,
		row_base: i32,
	) {
		// SAFETY: the quantized scratch pads, output buffers and weights all live on `r.dev`;
		// one drafter folder is one container, so q, k and v agree on the decode kind.
		unsafe {
			match (q.code, k.code, v.code) {
				(PackedCode::Fq(qc), PackedCode::Fq(kc), PackedCode::Fq(vc)) => {
					hip::fk_df2_qkv_packed_v2(
						r.s,
						q.streams.ptr(),
						q.s_row.ptr_f32(),
						q.unit,
						qc,
						r.q_scratch[0].xq.ptr(),
						r.q_scratch[0].xd.ptr(),
						r.q_scratch[0].xtot.ptr(),
						r.q_buf.ptr(),
						q_rows,
						k.streams.ptr(),
						k.s_row.ptr_f32(),
						k.unit,
						kc,
						r.q_scratch[1].xq.ptr(),
						r.q_scratch[1].xd.ptr(),
						r.q_scratch[1].xtot.ptr(),
						r.bk_buf.ptr(),
						kv_rows,
						v.streams.ptr(),
						v.s_row.ptr_f32(),
						v.unit,
						vc,
						r.q_scratch[2].xq.ptr(),
						r.q_scratch[2].xd.ptr(),
						r.q_scratch[2].xtot.ptr(),
						r.bv_buf.ptr(),
						xs,
						row_base,
					);
				}
				(PackedCode::LegacyT6, PackedCode::LegacyT6, PackedCode::LegacyT6) => {
					hip::fk_df2_qkv_packed(
						r.s,
						q.streams.ptr(),
						q.s_row.ptr_u16(),
						q.unit,
						r.q_scratch[0].xq.ptr(),
						r.q_scratch[0].xd.ptr(),
						r.q_scratch[0].xtot.ptr(),
						r.q_buf.ptr(),
						q_rows,
						k.streams.ptr(),
						k.s_row.ptr_u16(),
						k.unit,
						r.q_scratch[1].xq.ptr(),
						r.q_scratch[1].xd.ptr(),
						r.q_scratch[1].xtot.ptr(),
						r.bk_buf.ptr(),
						kv_rows,
						v.streams.ptr(),
						v.s_row.ptr_u16(),
						v.unit,
						r.q_scratch[2].xq.ptr(),
						r.q_scratch[2].xd.ptr(),
						r.q_scratch[2].xtot.ptr(),
						r.bv_buf.ptr(),
						xs,
						row_base,
					);
				}
				_ => unreachable!("drafter linears come from one container"),
			}
		}
	}

	/// Fused gate/up projection for one slot.
	#[allow(clippy::too_many_arguments)]
	fn gu_packed(
		r: &Df2Rank, gate: &PackedDev, up: &PackedDev, ff_local: i32, xs: i32, row_base: i32,
	) {
		// SAFETY: as `qkv_packed`.
		unsafe {
			match (gate.code, up.code) {
				(PackedCode::Fq(gc), PackedCode::Fq(uc)) => {
					hip::fk_df2_gu_packed_v2(
						r.s,
						gate.streams.ptr(),
						gate.s_row.ptr_f32(),
						gate.unit,
						gc,
						r.q_scratch[0].xq.ptr(),
						r.q_scratch[0].xd.ptr(),
						r.q_scratch[0].xtot.ptr(),
						r.mg_buf.ptr(),
						up.streams.ptr(),
						up.s_row.ptr_f32(),
						up.unit,
						uc,
						r.q_scratch[1].xq.ptr(),
						r.q_scratch[1].xd.ptr(),
						r.q_scratch[1].xtot.ptr(),
						r.mu_buf.ptr(),
						ff_local,
						xs,
						row_base,
					);
				}
				(PackedCode::LegacyT6, PackedCode::LegacyT6) => {
					hip::fk_df2_gu_packed(
						r.s,
						gate.streams.ptr(),
						gate.s_row.ptr_u16(),
						gate.unit,
						r.q_scratch[0].xq.ptr(),
						r.q_scratch[0].xd.ptr(),
						r.q_scratch[0].xtot.ptr(),
						r.mg_buf.ptr(),
						up.streams.ptr(),
						up.s_row.ptr_u16(),
						up.unit,
						r.q_scratch[1].xq.ptr(),
						r.q_scratch[1].xd.ptr(),
						r.q_scratch[1].xtot.ptr(),
						r.mu_buf.ptr(),
						ff_local,
						xs,
						row_base,
					);
				}
				_ => unreachable!("drafter linears come from one container"),
			}
		}
	}

	/// Record the 5-layer DFlash2 forward kernels for `rank_idx` into its current stream
	/// (suitable for HIP Graph capture), leaving normalized `[n_slots * 7, 2048]` hidden states
	/// in `h_draft`. `n_slots` is the number of draft slots; each slot contributes 8 rows
	/// (1 anchor + 7 drafts). `meta` is the device buffer holding `[pos0_s, anchor_s]` per
	/// slot. `pos0_ptr` is the device buffer holding `pos0_s + t` for each draft row.
	pub fn launch_rank_hidden(
		&self, rank_idx: usize, embed_u8: *const u8, embed_scale: *const u16, err_ptr: *mut i32,
		n_slots: usize,
	) {
		let r = &self.ranks[rank_idx];
		let n_rows = (n_slots * DF2_BLOCK) as i32;
		let q_rows = (self.hq_local * 128) as i32;
		let kv_rows = (self.hkv_local * 128) as i32;
		let ff_local = self.ff_local as i32;
		let meta_ptr = r.draft_meta_buf.ptr();
		let pos0_ptr = r.pos_rows.ptr();

		// SAFETY: all drafter layer weights, scratch buffers, and P2P pointers live on `r.dev`
		// (and peer BAR1 when `tp == 2`) for the lifetime of `self`.
		unsafe {
			hip::fk_df2_embed_block_rows(
				r.s,
				embed_u8,
				embed_scale,
				meta_ptr,
				DF2_MASK_ID,
				r.h.ptr(),
				n_rows,
			);
			for i in 0..DF2_LAYERS {
				let l = &r.layers[i];
				hip::fk_df2_rms(r.s, r.h.ptr(), l.input_ln.ptr(), r.n_buf.ptr(), HIDDEN as i32, n_rows, EPS);
				hip::fk_bf16_gemm(
					r.s,
					l.attn_conv_kp.ptr(),
					r.n_buf.ptr(),
					r.cf.ptr(),
					512,
					HIDDEN as i32,
					n_rows,
					512,
				);
				match l.q_proj.kind() {
					LinearKind::Plain8Unrot => {
						hip::fk_df2_conv_quant_1_unrot_rows(
							r.s,
							r.n_buf.ptr(),
							r.cf.ptr(),
							l.attn_conv_base.ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							n_rows,
							n_rows,
						);
						Self::run_linear_rows(
							r,
							&l.q_proj,
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							ptr::null(),
							r.q_buf.ptr(),
							n_rows as usize,
						);
						Self::run_linear_rows(
							r,
							&l.k_proj,
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							ptr::null(),
							r.bk_buf.ptr(),
							n_rows as usize,
						);
						Self::run_linear_rows(
							r,
							&l.v_proj,
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							ptr::null(),
							r.bv_buf.ptr(),
							n_rows as usize,
						);
					}
					LinearKind::Plain8Rot128 => {
						hip::fk_df2_conv_quant_3_rows(
							r.s,
							r.n_buf.ptr(),
							r.cf.ptr(),
							l.attn_conv_base.ptr(),
							l.q_proj.sign_ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							r.q_scratch[0].xtot.ptr(),
							l.k_proj.sign_ptr(),
							r.q_scratch[1].xq.ptr(),
							r.q_scratch[1].xd.ptr(),
							r.q_scratch[1].xtot.ptr(),
							l.v_proj.sign_ptr(),
							r.q_scratch[2].xq.ptr(),
							r.q_scratch[2].xd.ptr(),
							r.q_scratch[2].xtot.ptr(),
							n_rows,
							n_rows,
						);
						Self::run_linear_rows(
							r,
							&l.q_proj,
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							ptr::null(),
							r.q_buf.ptr(),
							n_rows as usize,
						);
						Self::run_linear_rows(
							r,
							&l.k_proj,
							r.q_scratch[1].xq.ptr(),
							r.q_scratch[1].xd.ptr(),
							ptr::null(),
							r.bk_buf.ptr(),
							n_rows as usize,
						);
						Self::run_linear_rows(
							r,
							&l.v_proj,
							r.q_scratch[2].xq.ptr(),
							r.q_scratch[2].xd.ptr(),
							ptr::null(),
							r.bv_buf.ptr(),
							n_rows as usize,
						);
					}
					LinearKind::LegacyT6 | LinearKind::Fq => {
						let (DraftLinear::Packed(qp), DraftLinear::Packed(kp), DraftLinear::Packed(vp)) =
							(&l.q_proj, &l.k_proj, &l.v_proj)
						else {
							unreachable!("uniform linear mode validated on load");
						};
						hip::fk_df2_conv_quant_3_rows(
							r.s,
							r.n_buf.ptr(),
							r.cf.ptr(),
							l.attn_conv_base.ptr(),
							qp.sign_ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							r.q_scratch[0].xtot.ptr(),
							kp.sign_ptr(),
							r.q_scratch[1].xq.ptr(),
							r.q_scratch[1].xd.ptr(),
							r.q_scratch[1].xtot.ptr(),
							vp.sign_ptr(),
							r.q_scratch[2].xq.ptr(),
							r.q_scratch[2].xd.ptr(),
							r.q_scratch[2].xtot.ptr(),
							n_rows,
							n_rows,
						);
						for s in 0..n_slots {
							Self::qkv_packed(r, qp, kp, vp, q_rows, kv_rows, n_rows, (s * DF2_BLOCK) as i32);
						}
					}
				}
				hip::fk_df2_qk_hnr_rows(
					r.s,
					r.q_buf.ptr(),
					r.bk_buf.ptr(),
					l.q_norm.ptr(),
					l.k_norm.ptr(),
					self.hq_local as i32,
					self.hkv_local as i32,
					n_rows,
					pos0_ptr,
					EPS,
				);
				// Attention over every slot's own context ring; the kernel offsets by row / 8 and
				// the rings for this layer are contiguous over slots.
				{
					let kv_dim = self.hkv_local * 128;
					if l.o_proj.rot_in() == 1 {
						hip::fk_df2_attn_quant_unrot_rows(
							r.s,
							r.q_buf.ptr(),
							r.kr[i].ptr() as *const u16,
							r.vr[i].ptr() as *const u16,
							r.bk_buf.ptr(),
							r.bv_buf.ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							self.hq_local as i32,
							self.hkv_local as i32,
							n_rows,
							n_rows,
							pos0_ptr,
							(DF2_WINDOW * kv_dim) as i32,
						);
					} else {
						hip::fk_df2_attn_quant_rows(
							r.s,
							r.q_buf.ptr(),
							r.kr[i].ptr() as *const u16,
							r.vr[i].ptr() as *const u16,
							r.bk_buf.ptr(),
							r.bv_buf.ptr(),
							l.o_proj.sign_ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							r.q_scratch[0].xtot.ptr(),
							self.hq_local as i32,
							self.hkv_local as i32,
							n_rows,
							n_rows,
							pos0_ptr,
							(DF2_WINDOW * kv_dim) as i32,
						);
					}
				}
				Self::run_linear_rows(
					r,
					&l.o_proj,
					r.q_scratch[0].xq.ptr(),
					r.q_scratch[0].xd.ptr(),
					r.q_scratch[0].xtot.ptr(),
					r.a_buf.ptr(),
					n_rows as usize,
				);
				if self.tp == 2 {
					for s in 0..n_slots {
						let a_off = s * DF2_BLOCK * 2048;
						hip::fk_df2_p2p_allreduce_conv_add(
							r.s,
							r.a_buf.ptr().add(a_off),
							r.cf.ptr().add(s * DF2_BLOCK * 512),
							l.attn_conv_base.ptr(),
							r.h.ptr().add(a_off),
							r.p2p.scratch.ptr(),
							r.p2p.flags.ptr(),
							r.p2p.seq_ctrs.ptr(),
							r.p2p.peer_scratch,
							r.p2p.peer_flags,
							hip::P2P_DEFAULT_SPIN,
							err_ptr,
						);
					}
				} else {
					hip::fk_df2_conv_rows(
						r.s,
						r.a_buf.ptr(),
						r.cf.ptr(),
						l.attn_conv_base.ptr(),
						1,
						n_rows,
						r.h.ptr(),
						1,
					);
				}

				hip::fk_df2_rms(r.s, r.h.ptr(), l.post_ln.ptr(), r.n_buf.ptr(), HIDDEN as i32, n_rows, EPS);
				hip::fk_bf16_gemm(
					r.s,
					l.mlp_conv_kp.ptr(),
					r.n_buf.ptr(),
					r.cf.ptr(),
					512,
					HIDDEN as i32,
					n_rows,
					512,
				);
				match l.gate_proj.kind() {
					LinearKind::Plain8Unrot => {
						hip::fk_df2_conv_quant_1_unrot_rows(
							r.s,
							r.n_buf.ptr(),
							r.cf.ptr(),
							l.mlp_conv_base.ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							n_rows,
							n_rows,
						);
						Self::run_linear_rows(
							r,
							&l.gate_proj,
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							ptr::null(),
							r.mg_buf.ptr(),
							n_rows as usize,
						);
						Self::run_linear_rows(
							r,
							&l.up_proj,
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							ptr::null(),
							r.mu_buf.ptr(),
							n_rows as usize,
						);
					}
					LinearKind::Plain8Rot128 => {
						hip::fk_df2_conv_quant_2_rows(
							r.s,
							r.n_buf.ptr(),
							r.cf.ptr(),
							l.mlp_conv_base.ptr(),
							l.gate_proj.sign_ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							r.q_scratch[0].xtot.ptr(),
							l.up_proj.sign_ptr(),
							r.q_scratch[1].xq.ptr(),
							r.q_scratch[1].xd.ptr(),
							r.q_scratch[1].xtot.ptr(),
							std::ptr::null(),
							std::ptr::null_mut(),
							std::ptr::null_mut(),
							std::ptr::null_mut(),
							n_rows,
							n_rows,
						);
						Self::run_linear_rows(
							r,
							&l.gate_proj,
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							ptr::null(),
							r.mg_buf.ptr(),
							n_rows as usize,
						);
						Self::run_linear_rows(
							r,
							&l.up_proj,
							r.q_scratch[1].xq.ptr(),
							r.q_scratch[1].xd.ptr(),
							ptr::null(),
							r.mu_buf.ptr(),
							n_rows as usize,
						);
					}
					LinearKind::LegacyT6 | LinearKind::Fq => {
						let (DraftLinear::Packed(gp), DraftLinear::Packed(up)) = (&l.gate_proj, &l.up_proj) else {
							unreachable!("uniform linear mode validated on load");
						};
						hip::fk_df2_conv_quant_2_rows(
							r.s,
							r.n_buf.ptr(),
							r.cf.ptr(),
							l.mlp_conv_base.ptr(),
							gp.sign_ptr(),
							r.q_scratch[0].xq.ptr(),
							r.q_scratch[0].xd.ptr(),
							r.q_scratch[0].xtot.ptr(),
							up.sign_ptr(),
							r.q_scratch[1].xq.ptr(),
							r.q_scratch[1].xd.ptr(),
							r.q_scratch[1].xtot.ptr(),
							std::ptr::null(),
							std::ptr::null_mut(),
							std::ptr::null_mut(),
							std::ptr::null_mut(),
							n_rows,
							n_rows,
						);
						for s in 0..n_slots {
							Self::gu_packed(r, gp, up, ff_local, n_rows, (s * DF2_BLOCK) as i32);
						}
					}
				}
				if l.down_proj.rot_in() == 1 {
					hip::fk_df2_swiglu_quant_unrot_rows(
						r.s,
						r.mg_buf.ptr(),
						r.mu_buf.ptr(),
						r.q_scratch[0].xq.ptr(),
						r.q_scratch[0].xd.ptr(),
						ff_local,
						n_rows,
						n_rows,
					);
				} else {
					hip::fk_df2_swiglu_quant_rows(
						r.s,
						r.mg_buf.ptr(),
						r.mu_buf.ptr(),
						l.down_proj.sign_ptr(),
						r.q_scratch[0].xq.ptr(),
						r.q_scratch[0].xd.ptr(),
						r.q_scratch[0].xtot.ptr(),
						ff_local,
						n_rows,
						n_rows,
					);
				}
				Self::run_linear_rows(
					r,
					&l.down_proj,
					r.q_scratch[0].xq.ptr(),
					r.q_scratch[0].xd.ptr(),
					r.q_scratch[0].xtot.ptr(),
					r.a_buf.ptr(),
					n_rows as usize,
				);
				if self.tp == 2 {
					for s in 0..n_slots {
						let a_off = s * DF2_BLOCK * 2048;
						hip::fk_df2_p2p_allreduce_conv_add(
							r.s,
							r.a_buf.ptr().add(a_off),
							r.cf.ptr().add(s * DF2_BLOCK * 512),
							l.mlp_conv_base.ptr(),
							r.h.ptr().add(a_off),
							r.p2p.scratch.ptr(),
							r.p2p.flags.ptr(),
							r.p2p.seq_ctrs.ptr(),
							r.p2p.peer_scratch,
							r.p2p.peer_flags,
							hip::P2P_DEFAULT_SPIN,
							err_ptr,
						);
					}
				} else {
					hip::fk_df2_conv_rows(
						r.s,
						r.a_buf.ptr(),
						r.cf.ptr(),
						l.mlp_conv_base.ptr(),
						1,
						n_rows,
						r.h.ptr(),
						1,
					);
				}
			}
			hip::fk_df2_rms_rows_gather(
				r.s,
				r.h.ptr(),
				r.norm.ptr(),
				r.h_draft.ptr(),
				HIDDEN as i32,
				(n_slots * DF2_DRAFT_K) as i32,
				DF2_BLOCK as i32,
				EPS,
			);
		}
	}

	/// Record on-card BAR1 P2P top-16 merge + candidate selector + walk inside the per-rank
	/// draft HIP graph. On rank 0, writes the `n_slots * 7` chosen draft token IDs into
	/// `ranks[rank_idx].draft_ids`. `n_slots` is the number of draft slots; each slot
	/// contributes 7 drafts. `own_cand`/`own_unary` are the rank-local top-16 candidates
	/// (before p2p merge). `err_ptr` is the error flag.
	pub fn launch_rank_top16_and_select(
		&self, rank_idx: usize, own_cand: *const i32, own_unary: *const f32, err_ptr: *mut i32,
		n_slots: usize,
	) {
		let r = &self.ranks[rank_idx];
		let n_drafts = (n_slots * DF2_DRAFT_K) as i32;
		let slot_stride = DF2_DRAFT_K * 16; // 7 * 16 int32s per slot
		// SAFETY: all selector and P2P buffers live on rank 0 / peer BAR1 for `self`'s lifetime.
		unsafe {
			if self.tp == 2 && rank_idx == 1 {
				for s in 0..n_slots {
					hip::fk_df2_top16_p2p_send_rows(
						r.s,
						own_cand.add(s * slot_stride),
						own_unary.add(s * slot_stride),
						r.p2p.peer_top16_buf,
						r.p2p.peer_top16_flags,
						r.p2p.top16_seq.ptr(),
						(2 * n_slots) as i32,
					);
				}
				return;
			}
			let (cand_ptr, unary_ptr) = if self.tp == 2 {
				for s in 0..n_slots {
					hip::fk_df2_top16_p2p_merge_rows(
						r.s,
						own_cand.add(s * slot_stride),
						own_unary.add(s * slot_stride),
						r.p2p.top16_buf.ptr(),
						r.p2p.top16_flags.ptr(),
						r.p2p.top16_seq.ptr(),
						r.sel_cand.ptr().add(s * slot_stride),
						r.sel_unary.ptr().add(s * slot_stride),
						hip::P2P_DEFAULT_SPIN,
						err_ptr,
						(2 * n_slots) as i32,
					);
				}
				(r.sel_cand.ptr() as *const i32, r.sel_unary.ptr() as *const f32)
			} else {
				(own_cand, own_unary)
			};

			let meta_ptr = r.draft_meta_buf.ptr();
			hip::fk_bf16_gemm(
				r.s,
				self.selector.hidden_proj.ptr(),
				r.h_draft.ptr(),
				r.sel_h.ptr(),
				256,
				HIDDEN as i32,
				n_drafts,
				256,
			);
			hip::fk_df2_selector_score_rows(
				r.s,
				self.selector.pred_cb.ptr(),
				self.selector.succ_cb.ptr(),
				cand_ptr,
				unary_ptr,
				r.sel_h.ptr(),
				meta_ptr,
				r.sel_scores.ptr(),
				n_slots as i32,
			);
			hip::fk_df2_walk_rows(r.s, r.sel_scores.ptr(), cand_ptr, r.draft_ids.ptr(), n_slots as i32);
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn anchor(model_type: &str, config_sha256: &str) -> TargetAnchor {
		TargetAnchor {
			model_type: model_type.into(),
			config_sha256: config_sha256.into(),
			weights_sha256: None,
		}
	}

	fn meta(target: serde_json::Value) -> serde_json::Value {
		serde_json::json!({ "drafter": { "target": target } })
	}

	fn target_pair() -> (serde_json::Value, TargetAnchor) {
		(
			meta(serde_json::json!({
				"model_type": "qwen4_moe",
				"config_sha256": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
			})),
			anchor("qwen4_moe", "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"),
		)
	}

	#[test]
	fn accepts_a_drafter_anchored_to_the_loaded_target() {
		let (m, target) = target_pair();
		let declared = declared_target_anchor(&m, "drafter.fitq").unwrap();
		assert_eq!(declared.model_type, target.model_type);
		require_matching_anchor(&declared, &target).unwrap();
	}

	#[test]
	fn anchor_hex_is_case_insensitive() {
		let (m, _) = target_pair();
		let declared = declared_target_anchor(&m, "drafter.fitq").unwrap();
		let target = anchor("qwen4_moe", &declared.config_sha256.to_uppercase());
		require_matching_anchor(&declared, &target).unwrap();
	}

	#[test]
	fn rejects_a_drafter_built_for_another_model_family() {
		let (m, _) = target_pair();
		let declared = declared_target_anchor(&m, "drafter.fitq").unwrap();
		let err =
			require_matching_anchor(&declared, &anchor("qwen4_exp", &declared.config_sha256)).unwrap_err();
		assert!(err.contains("qwen4_moe") && err.contains("qwen4_exp"), "{err}");
	}

	#[test]
	fn rejects_a_drafter_built_for_another_checkpoint_of_the_same_family() {
		let (m, _) = target_pair();
		let declared = declared_target_anchor(&m, "drafter.fitq").unwrap();
		let err = require_matching_anchor(&declared, &anchor("qwen4_moe", &"0".repeat(64))).unwrap_err();
		assert!(err.contains(&declared.config_sha256) && err.contains(&"0".repeat(64)), "{err}");
	}

	#[test]
	fn rejects_malformed_or_missing_anchors() {
		let missing_everything = serde_json::json!({});
		for (meta, field) in [
			(missing_everything, "model_type"),
			(serde_json::json!({ "drafter": {} }), "model_type"),
			(meta(serde_json::json!({ "model_type": "qwen4_moe" })), "config_sha256"),
			(meta(serde_json::json!({ "model_type": 7, "config_sha256": "aa" })), "model_type"),
		] {
			let err = declared_target_anchor(&meta, "/p/drafter.fitq").unwrap_err();
			assert!(err.contains(field) && err.contains("/p/drafter.fitq"), "{field}: {err}");
		}
	}

	#[test]
	fn resolve_drafter_path_supports_v2_and_v1_folders() {
		let base = std::env::temp_dir().join(format!("df2_resolve_{}", std::process::id()));
		let v2_dir = base.join("v2");
		let v1_dir = base.join("v1");
		let _ = std::fs::remove_dir_all(&base);
		std::fs::create_dir_all(&v2_dir).unwrap();
		std::fs::create_dir_all(&v1_dir).unwrap();
		std::fs::write(v2_dir.join("fitq_manifest.json"), b"{}").unwrap();
		std::fs::write(v1_dir.join("drafter.fitq"), b"").unwrap();

		assert_eq!(resolve_drafter_path(&v2_dir), v2_dir);
		assert_eq!(resolve_drafter_path(&v1_dir), v1_dir.join("drafter.fitq"));
		let direct = v1_dir.join("custom.fitq");
		assert_eq!(resolve_drafter_path(&direct), direct);

		let _ = std::fs::remove_dir_all(&base);
	}

	#[test]
	fn parse_hot_vocab_validates_u32_alignment_uniqueness_and_bounds() {
		use crate::fitq::v2::tests::write_valid_v2_folder;
		use serde_json::json;
		use std::collections::BTreeMap;

		let make_folder = |tag: &str, dtype: &str, ids: &[u32]| -> (Fitq, PathBuf) {
			let dir = std::env::temp_dir().join(format!("df2_hv_{tag}_{}", std::process::id()));
			let _ = std::fs::remove_dir_all(&dir);
			let mut tensors = serde_json::Map::new();
			let mut parts: BTreeMap<String, (String, Vec<usize>, Vec<u8>)> = BTreeMap::new();
			if !dtype.is_empty() {
				let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
				tensors.insert(
					"hot_vocab".into(),
					json!({"kind": "exact", "dtype": dtype, "layer": -1, "role": "drafter",
						"shape": [ids.len()], "shard": 0, "parts": {"data": "hot_vocab"}}),
				);
				parts.insert("hot_vocab".into(), (dtype.into(), vec![ids.len()], bytes));
			}
			write_valid_v2_folder(&dir, &serde_json::Map::new(), tensors, &parts);
			let fq = Fitq::open(&dir).unwrap();
			(fq, dir)
		};

		// Absent hot_vocab returns Ok(None).
		let (fq, dir) = make_folder("none", "", &[]);
		assert_eq!(parse_hot_vocab(&fq, 1024).unwrap(), None);
		let _ = std::fs::remove_dir_all(&dir);

		// Valid 128-entry hot_vocab succeeds.
		let valid: Vec<u32> = (0..128).map(|i| i * 3 + 1).collect();
		let (fq, dir) = make_folder("ok", "U32", &valid);
		assert_eq!(parse_hot_vocab(&fq, 1024).unwrap(), Some(valid.clone()));
		let _ = std::fs::remove_dir_all(&dir);

		// Non-multiple of 128 rejected.
		let (fq, dir) = make_folder("align", "U32", &[0, 1, 2, 3]);
		assert!(parse_hot_vocab(&fq, 1024).unwrap_err().contains("128"));
		let _ = std::fs::remove_dir_all(&dir);

		// Duplicate token ID rejected.
		let mut dup = valid.clone();
		dup[127] = dup[0];
		let (fq, dir) = make_folder("dup", "U32", &dup);
		assert!(parse_hot_vocab(&fq, 1024).unwrap_err().contains("duplicate"));
		let _ = std::fs::remove_dir_all(&dir);

		// Out-of-range token ID rejected.
		let mut oob = valid.clone();
		oob[0] = 1024;
		let (fq, dir) = make_folder("oob", "U32", &oob);
		assert!(parse_hot_vocab(&fq, 1024).unwrap_err().contains("out of range"));
		let _ = std::fs::remove_dir_all(&dir);

		// Wrong dtype rejected.
		let (fq, dir) = make_folder("dtype", "I32", &valid);
		assert!(parse_hot_vocab(&fq, 1024).unwrap_err().contains("U32"));
		let _ = std::fs::remove_dir_all(&dir);
	}

	#[test]
	#[ignore = "requires a ROCm GPU"]
	fn gpu_df2_top16_indexed_and_unrotated_plain8_quant_match_cpu() {
		let n_dev = hip::init();
		assert!(n_dev > 0, "need a ROCm GPU");
		hip::set_device(if n_dev > 2 { 2 } else { 0 });
		let s = hip::stream_create();

		// 1. Verify fk_df2_top16_indexed with small n=64 (exercises gi < n guard when csize=4 < 16)
		//    and arbitrary non-contiguous vocab_ids.
		let n = 64usize;
		let rows = 2usize;
		let vocab_ids: Vec<i32> = (0..n).map(|i| 10_000 + (i as i32) * 37).collect();
		let mut logits = vec![0.0f32; rows * n];
		for r in 0..rows {
			for i in 0..n {
				logits[r * n + i] = ((r * 131 + i * 17) as f32 * 0.19).sin() * 5.0;
			}
		}
		let d_logits = DevBuf::from_slice(&logits, s);
		let d_vids = DevBuf::from_slice(&vocab_ids, s);
		let d_part_i = DevBuf::<i32>::new(rows * 256);
		let d_part_v = DevBuf::<f32>::new(rows * 256);
		let d_cand = DevBuf::<i32>::new(rows * 16);
		let d_unary = DevBuf::<f32>::new(rows * 16);
		// SAFETY: all device buffers live on the selected device until `hip::sync(s)`.
		unsafe {
			hip::fk_df2_top16_indexed(
				s,
				d_logits.ptr(),
				rows as i32,
				n as i32,
				d_vids.ptr(),
				d_part_i.ptr(),
				d_part_v.ptr(),
				d_cand.ptr(),
				d_unary.ptr(),
			);
		}
		let mut got_cand = vec![0i32; rows * 16];
		let mut got_unary = vec![0.0f32; rows * 16];
		// SAFETY: host slices remain live until `hip::sync(s)`.
		unsafe {
			d_cand.download(&mut got_cand, s);
			d_unary.download(&mut got_unary, s);
		}
		hip::sync(s);

		for r in 0..rows {
			let mut pairs: Vec<(f32, i32)> = (0..n).map(|i| (logits[r * n + i], vocab_ids[i])).collect();
			pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
			for k in 0..16 {
				assert_eq!(got_cand[r * 16 + k], pairs[k].1, "row {r} rank {k} id");
				assert_eq!(got_unary[r * 16 + k].to_bits(), pairs[k].0.to_bits(), "row {r} rank {k} val");
			}
		}

		// 2. Verify unrotated fk_had_quant (rot_in=1, K=10240 > 8192) + load_lm_head_hot_rows +
		//    fk_plain8_tiled_f32 against CPU reference.
		let k_in = 10_240usize;
		let b = 2usize;
		let xs = 2usize;
		let x: Vec<f32> = (0..b * k_in).map(|i| ((i as f32) * 0.073).sin() * 1.3).collect();
		let d_x = DevBuf::from_slice(&x, s);
		let d_xq = DevBuf::<i8>::new((k_in / 32) * xs * 32);
		let d_xd = DevBuf::<f32>::new((k_in / 32) * xs);
		let d_xtot = DevBuf::<f32>::new(b);
		// SAFETY: all device buffers live on the selected device until `hip::sync(s)`.
		unsafe {
			hip::fk_had_quant(
				s,
				d_x.ptr(),
				ptr::null(),
				k_in as i32,
				1,
				b as i32,
				d_xq.ptr(),
				d_xd.ptr(),
				d_xtot.ptr(),
				xs as i32,
			);
		}
		let mut got_xq = vec![0i8; (k_in / 32) * xs * 32];
		let mut got_xd = vec![0.0f32; (k_in / 32) * xs];
		let mut got_xtot = vec![0.0f32; b];
		// SAFETY: host buffers remain live until `hip::sync(s)`.
		unsafe {
			d_xq.download(&mut got_xq, s);
			d_xd.download(&mut got_xd, s);
			d_xtot.download(&mut got_xtot, s);
		}
		hip::sync(s);

		for (bi, &xtot_val) in got_xtot.iter().enumerate() {
			let mut cpu_tot = 0.0f32;
			for blk in 0..k_in / 32 {
				let base = bi * k_in + blk * 32;
				let amax = x[base..base + 32].iter().fold(0.0f32, |m, v| m.max(v.abs()));
				let d = amax / 127.0f32;
				let cell = blk * xs + bi;
				assert!((got_xd[cell] - d).abs() <= 1e-6, "xd mismatch at b={bi} blk={blk}");
				let mut qsum = 0i32;
				for l in 0..32 {
					let q =
						if d > 0.0 { (x[base + l] / d).round_ties_even().clamp(-127.0, 127.0) as i8 } else { 0 };
					assert!((got_xq[cell * 32 + l] as i32 - q as i32).abs() <= 1, "xq mismatch");
					qsum += got_xq[cell * 32 + l] as i32;
				}
				cpu_tot += got_xd[cell] * (qsum as f32);
			}
			assert!((xtot_val - cpu_tot).abs() <= 1e-2, "xtot mismatch: {xtot_val} vs {cpu_tot}");
		}

		// 3. Verify load_lm_head_hot_rows on a v2 plain8 lm_head.weight gathers the exact hot rows.
		let dir = std::env::temp_dir().join(format!("df2_hot_head_gpu_{}", std::process::id()));
		let _ = std::fs::remove_dir_all(&dir);
		let full_vocab = 256usize;
		let cols = 128usize;
		let mut u8_all = vec![0u8; full_vocab * cols];
		for r in 0..full_vocab {
			for c in 0..cols {
				u8_all[r * cols + c] = ((r * 31 + c * 7) % 255) as u8;
			}
		}
		let sr_all: Vec<f32> = (0..full_vocab).map(|r| 0.01 + (r as f32) * 0.001).collect();
		let mut tensors = serde_json::Map::new();
		tensors.insert(
			"lm_head.weight".into(),
			serde_json::json!({
				"kind": "plain8", "layer": -1, "role": "head", "shape": [full_vocab, cols],
				"rot_in": 1, "rot_out": 1, "sign_in": null, "shard": 0,
				"parts": {"s_row": "lm_head.weight.s_row", "u8": "lm_head.weight.q"}
			}),
		);
		let mut parts = std::collections::BTreeMap::new();
		parts.insert(
			"lm_head.weight.s_row".into(),
			("F32".into(), vec![full_vocab], sr_all.iter().flat_map(|v| v.to_le_bytes()).collect()),
		);
		parts.insert("lm_head.weight.q".into(), ("U8".into(), vec![full_vocab, cols], u8_all.clone()));
		crate::fitq::v2::tests::write_valid_v2_folder(&dir, &serde_json::Map::new(), tensors, &parts);

		let tfq = Fitq::open(&dir).unwrap();
		let hot_ids: Vec<u32> = (0..64).map(|i| ((i * 3 + 5) % full_vocab) as u32).collect();
		let ProjDev::Plain8(hot_p8) =
			load_lm_head_hot_rows(&tfq, "lm_head.weight", &hot_ids, cols, s).unwrap()
		else {
			panic!("expected Plain8 hot head");
		};
		let x_h: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.13).cos()).collect();
		let d_xh = DevBuf::from_slice(&x_h, s);
		let d_xqh = DevBuf::<i8>::new((cols / 32) * 32);
		let d_xdh = DevBuf::<f32>::new(cols / 32);
		let d_y = DevBuf::<f32>::new(hot_ids.len());
		// SAFETY: all device buffers live on the selected device until `hip::sync(s)`.
		unsafe {
			hip::fk_had_quant(
				s,
				d_xh.ptr(),
				ptr::null(),
				cols as i32,
				1,
				1,
				d_xqh.ptr(),
				d_xdh.ptr(),
				ptr::null_mut(),
				1,
			);
			hip::fk_plain8_tiled_f32(
				s,
				hot_p8.u8_w.ptr(),
				hot_p8.s_row.ptr_f32(),
				d_xqh.ptr(),
				d_xdh.ptr(),
				1,
				0,
				d_y.ptr(),
				hot_p8.rows as i64,
				hot_p8.cols as i32,
				1,
				hot_p8.rows as i32,
			);
		}
		let mut got_y = vec![0.0f32; hot_ids.len()];
		let mut xqh_host = vec![0i8; cols];
		let mut xdh_host = vec![0.0f32; cols / 32];
		// SAFETY: host buffers remain live until `hip::sync(s)`.
		unsafe {
			d_y.download(&mut got_y, s);
			d_xqh.download(&mut xqh_host, s);
			d_xdh.download(&mut xdh_host, s);
		}
		hip::sync(s);

		for (idx, &tid) in hot_ids.iter().enumerate() {
			let r = tid as usize;
			let mut acc = 0.0f32;
			for blk in 0..cols / 32 {
				let mut bdot = 0i32;
				for l in 0..32 {
					bdot += ((u8_all[r * cols + blk * 32 + l] as i32) - 128) * (xqh_host[blk * 32 + l] as i32);
				}
				acc += (bdot as f32) * xdh_host[blk];
			}
			let want = acc * sr_all[r];
			assert!(
				(got_y[idx] - want).abs() <= 1e-4,
				"hot row {idx} (tok {tid}): got {} want {want}",
				got_y[idx]
			);
		}

		let _ = std::fs::remove_dir_all(&dir);
		// SAFETY: `s` was drained by `hip::sync(s)` above.
		unsafe { hip::stream_destroy(s) };
	}

	#[test]
	#[ignore = "requires local Qwen4-35B-A3B-FITQ target and DFlash2 drafter on disk"]
	fn served_drafter_is_anchored_to_the_served_target() {
		let target_dir =
			crate::testsupport::require_fixture("QWEN4_MODEL_DIR", "the Qwen4-35B-A3B-FITQ directory");
		let target_fq = Fitq::open(&target_dir).unwrap();
		let geom =
			QwenGeom::from_config_and_fitq(&target_dir, &target_fq, crate::qwen::geom::PlePlacement::Vram)
				.unwrap();
		let target = geom.target_anchor.expect("target anchor");

		let drafter_path = resolve_drafter_path(&crate::testsupport::require_fixture(
			"DFLASH_DIR",
			"the Qwen4-35B-A3B-DFlash2-FITQ-t6 directory",
		));
		let drafter = Fitq::open(&drafter_path).unwrap();
		let declared =
			declared_target_anchor(&drafter.meta, &drafter_path.display().to_string()).unwrap();
		require_matching_anchor(&declared, &target).unwrap();
	}
}

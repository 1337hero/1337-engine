//! Qwen-family FITQ GPU inference engine: load, state, and shared helpers.

use std::collections::HashMap;
use std::mem::size_of;
use std::path::Path;
use std::ptr;
use std::time::Instant;

use crate::fitq::Fitq;
use crate::hip::{self, CapturedGraph, DevBuf, Event, FinegrainedBuf, Stream};
use crate::qwen::PleHasher;
use crate::qwen::dflash::{DF2_LAYERS, DF2_WINDOW, DF2_XS, DFlash2Drafter, drafter_kv_rows};
use crate::qwen::forward::{GraphKey, HeadMode};
use crate::qwen::geom::{
	AttnKind, FfnKind, IDX_SEL_STRIDE, MoeShardMode, PlePlacement, QwenGeom, ResidualKind, ShardPlan,
};
use crate::qwen::weights::{
	HcWeights, MoeWeights, PairedProj, Plain8Dev, ProjDev, QwenRankWeights, ResidualWeights,
	SharedExpertWeights, load_all_ranks, load_ple_hash_meta_at,
};
use crate::sampler::{Rng, SampleParams, sample_from_top_candidates};
use crate::sched::{Error, RowOut, SampleTopK, ServeBackend, StepMode};

pub(crate) const MAX_BATCH: usize = 512;
/// Rows one sequence's verify block may carry (single-slot speculative decode).
pub(crate) const VERIFY_MAX_BATCH: usize = 16;
/// Verify rows across all slots in one forward: MAX_SLOTS slots x (1 anchor + 7 drafts).
/// Must cover the scheduler's per-step row cap (`BMAX` in sched.rs).
pub(crate) const MAX_VERIFY_ROWS: usize = 64;
/// Concurrent sequence slots the engine can hold. Decode batches one row per slot.
pub(crate) const MAX_SLOTS: usize = 8;
/// Tokens per KV cache page.
const KV_PAGE_TOKENS: usize = 16;

/// One row of a forward batch: a token, the sequence slot that owns it, and its absolute position.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
	pub(super) token: u32,
	pub(super) slot: usize,
	pub(super) pos: usize,
}

/// One slot's rows from the last verify forward, kept until each slot's accept arrives.
pub(super) struct VerifySlot {
	pub(super) slot: usize,
	pub(super) pos0: usize,
	/// First index of this slot's rows in the verify snapshot buffers.
	pub(super) row_base: usize,
	pub(super) tokens: Vec<u32>,
}

/// Host allocator for the shared 16-token KV page pool and each slot's page table.
///
/// A single slot maps page `i` to `i`, so its KV layout is the flat position-indexed buffer the
/// QSA indexer kernels address directly. With several slots, pages are handed out from the pool
/// and attention kernels translate through the per-slot page table.
///
/// Every page carries a hold count: one per slot whose page list contains it, plus one per
/// snapshot pinning it. A page returns to `free` only when its last hold is released, so a
/// snapshot keeps its KV prefix without copying those pages.
pub(super) struct KvPool {
	pub(super) pages_per_slot: usize,
	pages_total: usize,
	free: Vec<i32>,
	pub(super) slot_pages: Vec<Vec<i32>>,
	/// Pages already uploaded to the device page tables, per slot.
	uploaded: Vec<usize>,
	/// Holds on each page: slot ownership plus snapshot pins.
	holds: Vec<u32>,
	/// Snapshot pins on each page, a subset of `holds`.
	pins: Vec<u32>,
}

impl KvPool {
	fn new(n_slots: usize, max_ctx: usize) -> Self {
		let pages_per_slot = max_ctx.div_ceil(KV_PAGE_TOKENS) + 1;
		// The scheduler counts tokens; a slot's pages can exceed them by a partial page plus the
		// rows of a rejected draft (15 + 7 tokens), so each shared slot gets two spare pages.
		let spare_pages = if n_slots == 1 { 1 } else { 2 * n_slots };
		let pages_total = max_ctx.div_ceil(KV_PAGE_TOKENS) + spare_pages;
		let mut slot_pages = vec![Vec::new(); n_slots];
		let mut free: Vec<i32> = Vec::new();
		let mut holds = vec![0u32; pages_total];
		if n_slots == 1 {
			slot_pages[0] = (0..pages_total as i32).collect();
			holds.fill(1);
		} else {
			free = (0..pages_total as i32).rev().collect();
		}
		Self {
			pages_per_slot,
			pages_total,
			free,
			slot_pages,
			uploaded: vec![0; n_slots],
			holds,
			pins: vec![0; pages_total],
		}
	}

	/// Make `slot` hold pages covering positions `0..end` (exclusive). Returns the page range added
	/// since the last upload.
	pub(super) fn prepare(
		&mut self, slot: usize, end: usize,
	) -> Result<Option<(usize, usize)>, String> {
		let need = end.div_ceil(KV_PAGE_TOKENS);
		if need > self.pages_per_slot {
			return Err(format!(
				"slot {slot} position {end} exceeds the {} token context",
				self.pages_per_slot * KV_PAGE_TOKENS
			));
		}
		while self.slot_pages[slot].len() < need {
			let Some(p) = self.free.pop() else {
				return Err(format!("KV cache pool exhausted ({} pages)", self.pages_total));
			};
			self.holds[p as usize] = 1;
			self.slot_pages[slot].push(p);
		}
		let uploaded = &mut self.uploaded[slot];
		let pages_len = self.slot_pages[slot].len();
		if *uploaded == pages_len {
			return Ok(None);
		}
		let range = (*uploaded, pages_len);
		*uploaded = pages_len;
		Ok(Some(range))
	}

	fn reset_slot(&mut self, slot: usize) {
		if self.slot_pages.len() == 1 {
			return;
		}
		for p in std::mem::take(&mut self.slot_pages[slot]) {
			self.release(p);
		}
		self.uploaded[slot] = 0;
	}

	/// Add one hold on page `p`.
	fn hold(&mut self, p: i32) {
		self.holds[p as usize] += 1;
	}

	/// Release one hold on page `p`; the last release returns it to the free list.
	fn release(&mut self, p: i32) {
		let idx = p as usize;
		let h = &mut self.holds[idx];
		*h = h.checked_sub(1).expect("KV page released with no hold");
		if *h == 0 {
			self.free.push(p);
		}
	}

	/// Pin `slot`'s first `n` pages and return them as a snapshot's page list.
	fn pin_pages(&mut self, slot: usize, n: usize) -> Vec<i32> {
		assert!(self.slot_pages.len() > 1, "single-slot engines keep an identity page map");
		let pages = self.slot_pages[slot][..n].to_vec();
		for &p in &pages {
			let idx = p as usize;
			self.pins[idx] += 1;
			self.holds[idx] += 1;
		}
		pages
	}

	/// Drop the pins a snapshot held; pinned-only pages return to `free`.
	fn unpin(&mut self, pages: &[i32]) {
		for &p in pages {
			let idx = p as usize;
			self.pins[idx] = self.pins[idx].checked_sub(1).expect("KV page unpinned with no pin");
			self.release(p);
		}
	}

	/// Pages snapshots pin that no slot's page list also holds, so only the snapshot keeps
	/// them out of the free list. A page shared with a live slot is already covered by that
	/// slot's cached tokens and must not be charged to the scheduler a second time.
	fn pinned_only_pages(&self) -> usize {
		self.pins.iter().zip(&self.holds).filter(|&(&pin, &hold)| pin > 0 && hold == pin).count()
	}

	/// Pages of one snapshot that unpinning it would return to the free list: no slot holds them
	/// and no other snapshot pins them.
	fn pages_freed_by_one_unpin(&self, pages: &[i32]) -> usize {
		pages
			.iter()
			.filter(|&&p| {
				let idx = p as usize;
				self.pins[idx] == 1 && self.holds[idx] == 1
			})
			.count()
	}

	fn pages_share_pins(&self, pages: &[i32]) -> bool {
		pages.iter().any(|&p| {
			let idx = p as usize;
			self.pins[idx] > 1 && self.holds[idx] == self.pins[idx]
		})
	}

	fn slot_would_free_a_page(&self, slot: usize) -> bool {
		self.slot_pages[slot].iter().any(|&p| self.holds[p as usize] == 1)
	}

	/// Take one page from the pool for a snapshot's stored tail page.
	fn take_page(&mut self) -> Option<i32> {
		let p = self.free.pop()?;
		self.holds[p as usize] = 1;
		Some(p)
	}

	/// Give `slot` the snapshot's pinned pages plus a fresh tail page when `need_tail` is set,
	/// releasing whatever `slot` held first so its own unpinned pages can supply that tail page.
	fn restore_slot(&mut self, slot: usize, pages: &[i32], need_tail: bool) -> Option<i32> {
		assert!(self.slot_pages.len() > 1, "single-slot engines keep an identity page map");
		for p in std::mem::take(&mut self.slot_pages[slot]) {
			self.release(p);
		}
		for &p in pages {
			self.hold(p);
		}
		let fresh = if need_tail {
			Some(self.take_page().expect("caller verified a free or releasable tail page"))
		} else {
			None
		};
		let mut list = pages.to_vec();
		if let Some(p) = fresh {
			list.push(p);
		}
		// The caller rewrites the whole page-table row, so every entry is uploaded at once.
		self.uploaded[slot] = list.len();
		self.slot_pages[slot] = list;
		fresh
	}
}

/// Snapshot pool entries the engine keeps. Each entry holds one slot's full flat decode state,
/// so the pool costs [`SNAPSHOT_SLOTS`] x one slot's state on every rank.
const SNAPSHOT_SLOTS: usize = 4;

/// Where one slot's snapshot bookkeeping lives in [`SnapshotPool`].
struct SnapshotEntry {
	/// Tokens whose effects the snapshot restores.
	pos: usize,
	/// `idx_kc` groups copied per QSA layer (`ceil(pos / idx_group)`, capped at the layer's count).
	idx_groups: usize,
	/// KV pages the snapshot pins: the whole pages covering `0..pos`.
	pages: Vec<i32>,
	/// PLE n-gram history at snapshot time.
	ple_history: Option<(i64, i64)>,
	/// Whether the drafter context rings were copied.
	drafter: bool,
}

/// One rank's copy regions, `SNAPSHOT_SLOTS` entries each: the flat per-slot state a snapshot
/// holds plus the KV rows of the partial tail page.
struct SnapRank {
	conv: DevBuf<f32>,
	gdn: DevBuf<u16>,
	idx_tail: DevBuf<f32>,
	idx_kc: DevBuf<u16>,
	ple_conv: DevBuf<f32>,
	drafter: DevBuf<u16>,
	/// Per snapshot and full-attention layer, the K and V rows of the 16-token page that holds
	/// the last partial group of positions before `pos`.
	kv_tail: DevBuf<u16>,
}

impl SnapRank {
	fn bytes(&self) -> usize {
		(self.conv.len() + self.ple_conv.len()) * size_of::<f32>()
			+ (self.gdn.len() + self.idx_kc.len() + self.drafter.len() + self.kv_tail.len())
				* size_of::<u16>()
			+ self.idx_tail.len() * size_of::<f32>()
	}
}

/// Bounded pool of per-slot decode-state snapshots.
///
/// A snapshot copies the slot's flat recurrent state (GDN conv ring and state, QSA indexer tail
/// and committed key groups, PLE conv ring, drafter context rings) device-to-device, and pins
/// the KV pages that hold its prefix instead of copying them. Pinned pages cover whole 16-token
/// pages only and are never written while pinned: a restoring slot's next row lands in the page
/// after them, or in the fresh page it gets for the partial tail page the snapshot stores
/// separately. That lets several slots branch from one snapshot's prefix concurrently.
///
/// Regions are fixed size — one slot's worst case at `max_ctx` state — so every snapshot
/// reserves the same number of bytes and the pool's byte budget divides exactly into
/// `SNAPSHOT_SLOTS` equal snapshots across the ranks, which [`SnapshotPool::new`] asserts at
/// load.
pub(super) struct SnapshotPool {
	/// Device bytes one snapshot reserves across every rank; 0 disables snapshots.
	bytes_per_snapshot: usize,
	/// Device bytes the whole pool allocates: `entries.len()` x `bytes_per_snapshot`.
	budget_bytes: usize,
	entries: Vec<Option<SnapshotEntry>>,
	ranks: Vec<SnapRank>,
}

impl SnapshotPool {
	fn new(ranks: Vec<SnapRank>, n_snapshots: usize) -> Self {
		let budget_bytes: usize = ranks.iter().map(SnapRank::bytes).sum();
		let bytes_per_snapshot = if n_snapshots == 0 {
			0
		} else {
			assert!(
				budget_bytes.is_multiple_of(n_snapshots),
				"snapshot pool of {budget_bytes} bytes does not split into {n_snapshots} equal snapshots"
			);
			budget_bytes / n_snapshots
		};
		Self {
			bytes_per_snapshot,
			budget_bytes,
			entries: (0..n_snapshots).map(|_| None).collect(),
			ranks,
		}
	}
}

/// Per-model layer counts that size the per-rank state and its snapshot regions.
///
/// Every full-attention layer owns KV pages (`qsa_kc`/`qsa_vc`) and contributes a tail page to
/// a snapshot; only QSA layers own the indexer state (`idx_kc`/`idx_k_tail`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LayerCounts {
	pub(super) gdn: usize,
	pub(super) full: usize,
	pub(super) idx: usize,
}

impl LayerCounts {
	pub(super) fn new(geom: &QwenGeom) -> Self {
		let has_idx = matches!(geom.attn, AttnKind::Qsa { .. });
		let mut counts = Self { gdn: 0, full: 0, idx: 0 };
		for l in 0..geom.n_layers {
			if geom.is_full_attn(l) {
				counts.full += 1;
				if has_idx {
					counts.idx += 1;
				}
			} else {
				counts.gdn += 1;
			}
		}
		counts
	}
}

/// Copy regions of one full-attention layer's partial KV page in a snapshot.
///
/// A snapshot stores the K and V rows of the 16-token page holding the last partial group of
/// positions before `pos`, for every full-attention layer. This is sized from the
/// full-attention layer count, not the QSA layer count: a DenseGqa family such as qwen3_5 has
/// KV pages on every full-attention layer with no indexer state at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KvTailPlan {
	n_layers: usize,
	page_elems: usize,
}

impl KvTailPlan {
	pub(super) fn for_rank(geom: &QwenGeom, hkv_local: usize) -> Self {
		Self {
			n_layers: LayerCounts::new(geom).full,
			page_elems: KV_PAGE_TOKENS * hkv_local * geom.head_dim,
		}
	}

	/// Element count the snapshot pool allocates for `n_snapshots` entries.
	pub(super) fn pool_elems(&self, n_snapshots: usize) -> usize {
		n_snapshots * self.n_layers * 2 * self.page_elems
	}

	/// Full-attention layer indices whose tail page a snapshot copies.
	pub(super) fn layers(&self) -> std::ops::Range<usize> {
		0..self.n_layers
	}

	pub(super) fn page_elems(&self) -> usize {
		self.page_elems
	}

	/// Snapshot region offsets `(k, v)` for entry `id` and layer `l`.
	pub(super) fn offsets(&self, id: usize, l: usize) -> (usize, usize) {
		assert!(l < self.n_layers, "KV tail layer {l} out of range ({} layers)", self.n_layers);
		let base = (id * self.n_layers + l) * 2 * self.page_elems;
		(base, base + self.page_elems)
	}
}
/// Per-tile wait counters of the fused HC norm+quant+`w_down` launch are indexed
/// `token * HC_DOWN_MAX_TILES + tile`; must match `HC_DOWN_MAX_TILES` in `kernels/fitq.cpp`.
pub(crate) const HC_DOWN_MAX_TILES: usize = 64;
/// Batch ceiling of the fused routed-MoE launches (`k_fitq_moe_back_half` and
/// `k_fitq_moe_grouped_gu_swiglu`). Both index their release counters by pair `p < b * top_k`
/// and the reduce ack by token `tok < b`, so the counters below are sized from this constant.
/// Must equal `MOE_FUSE_MAX_BATCH` in `kernels/fitq.cpp`.
pub(crate) const MOE_FUSE_MAX_BATCH: usize = 64;
const SAMPLE_PARTS: usize = 64;
pub(super) const SAMPLE_K_MAX: usize = 256;
pub(super) const SAMPLE_ROWS_MAX: usize = MAX_VERIFY_ROWS;

/// Per-rank top-K candidates downloaded alongside `best` after each scored forward.
pub(super) struct RankTopK {
	pub(super) ids: Vec<i32>,
	pub(super) vals: Vec<f32>,
	pub(super) stats: Vec<f32>,
	pub(super) k_shard: usize,
}

pub(super) struct P2pRank {
	pub(super) scratch: FinegrainedBuf<f32>,
	pub(super) flags: FinegrainedBuf<u64>,
	pub(super) seq_ctrs: DevBuf<u32>,
	pub(super) peer_scratch: [*mut f32; 2],
	pub(super) peer_flags: [*mut u64; 2],
	pub(super) bf16_scratch: FinegrainedBuf<u64>,
	pub(super) bf16_flags: FinegrainedBuf<u64>,
	pub(super) bf16_push_seq: DevBuf<u32>,
	pub(super) bf16_recv_seq: DevBuf<u32>,
	pub(super) bf16_arrival: DevBuf<u32>,
	pub(super) bf16_row_hash: DevBuf<u32>,
	pub(super) peer_bf16_scratch: [*mut u64; 2],
	pub(super) peer_bf16_flags: [*mut u64; 2],
}

/// The 2048-point rotated quant the next projection would otherwise launch on its own: the last
/// block of each token's row in the HC up-combine launch runs it when it is the `had_quant_2048`
/// form.
/// The residual bf16 push the attention launch would make on its own, deferred into the next
/// layer's HC mix launch (which folds it into its producer blocks).
pub(super) struct PushSide {
	pub out_signs: *const u32,
	pub do_had_out128: bool,
}

pub(super) struct NextQuant {
	pub sign_in: *const u32,
	pub with_xtot: bool,
	/// `xs` the consumer's GEMM reads the quantized rows with.
	pub xs: i32,
}

pub(super) struct RankState {
	pub(super) dev: usize,
	pub(super) s: Stream,
	pub(super) w: QwenRankWeights,
	pub(super) xs: i32,
	pub(super) n_gdn_layers: usize,
	pub(super) n_qsa_layers: usize,
	/// Full-attention layers this rank holds KV pages for (`qsa_kc`/`qsa_vc` length).
	pub(super) n_full_layers: usize,
	/// Full-attention KV heads this rank holds; a KV page is `KV_PAGE_TOKENS` rows of them.
	pub(super) hkv_local: usize,
	pub(super) gdn_hk_local: usize,
	pub(super) gdn_hv_local: usize,
	pub(super) gdn_conv_dim: usize,
	pub(super) gdn_state_elems: usize,
	pub(super) idx_tail_elems: usize,
	pub(super) ple_conv_state: DevBuf<f32>,
	pub(super) gdn_conv_states: DevBuf<f32>,
	pub(super) gdn_states: DevBuf<u16>,
	pub(super) qsa_kc: Vec<DevBuf<u16>>,
	pub(super) qsa_vc: Vec<DevBuf<u16>>,
	pub(super) idx_kc: Vec<DevBuf<u16>>,
	pub(super) idx_k_tail: DevBuf<f32>,
	pub(super) verify_idx_tail_steps: DevBuf<f32>,
	pub(super) tok_buf: DevBuf<i32>,
	/// Per-row absolute positions, KV page table, slot ids, and verbatim prompt tokens.
	pub(super) pos_buf: DevBuf<i32>,
	pub(super) slot_buf: DevBuf<i32>,
	pub(super) kv_page_table: DevBuf<i32>,
	pub(super) commit_meta_buf: DevBuf<i32>,
	pub(super) host_commit_meta: Box<[i32; 4 * MAX_SLOTS]>,
	pub(super) ple_row_ids: DevBuf<i64>,
	pub(super) h4: DevBuf<f32>,
	pub(super) hc_normed: DevBuf<f32>,
	pub(super) hc_scaled: DevBuf<f32>,
	pub(super) hc_lora: DevBuf<f32>,
	pub(super) hc_mix_w: DevBuf<f32>,
	pub(super) hc_inj: DevBuf<f32>,
	/// Release counters of the fused HC norm+quant+`w_down` launch: `hc_down_ready` publishes one
	/// token's quantized row, `hc_down_produced` is the producer's own sequence and
	/// `hc_down_consumed` each tile's own, so a varying batch cannot desynchronise them.
	pub(super) hc_down_ready: DevBuf<u32>,
	pub(super) hc_down_produced: DevBuf<u32>,
	pub(super) hc_down_consumed: DevBuf<u32>,
	/// `hc_lora_done` counts the `w_down` tiles of a token that have landed, `hc_lora_ack` the
	/// `w_up` tiles that read them; the last ack clears both.
	pub(super) hc_lora_done: DevBuf<u32>,
	pub(super) hc_lora_ack: DevBuf<u32>,
	/// Per-token arrival counters of the rotated quants that ride a producer's epilogue (the HC
	/// up-combine and the GDN norm/gate launches), strided by 32 `u32` and cleared by the worker
	/// of each token.
	pub(super) quant_done: DevBuf<u32>,
	pub(super) mixed: DevBuf<f32>,
	pub(super) ple_emb: DevBuf<f32>,
	pub(super) ple_key: DevBuf<f32>,
	pub(super) ple_val: DevBuf<f32>,
	pub(super) ple_gv: DevBuf<f32>,
	pub(super) ple_gvn: DevBuf<f32>,
	pub(super) qkv_in: DevBuf<f32>,
	pub(super) qkv_out: DevBuf<f32>,
	pub(super) q_rot: DevBuf<f32>,
	pub(super) ab_buf: DevBuf<f32>,
	pub(super) kv_buf: DevBuf<f32>,
	pub(super) idx_qk: DevBuf<f32>,
	pub(super) idx_q: DevBuf<f32>,
	pub(super) idx_k_raw: DevBuf<f32>,
	pub(super) idx_scores: DevBuf<f32>,
	pub(super) idx_sel: Vec<DevBuf<i32>>,
	pub(super) idx_sel_n: Vec<DevBuf<i32>>,
	pub(super) idx_pm: DevBuf<f32>,
	pub(super) idx_pl: DevBuf<f32>,
	pub(super) idx_pacc: DevBuf<f32>,
	pub(super) idx_score_stride: usize,
	pub(super) idx_groups: usize,
	pub(super) attn_core: DevBuf<f32>,
	pub(super) own_out: DevBuf<f32>,
	pub(super) p2p: P2pRank,
	pub(super) xq: DevBuf<i8>,
	pub(super) xd: DevBuf<f32>,
	pub(super) xtot: DevBuf<f32>,
	pub(super) router_logits: DevBuf<f32>,
	pub(super) moe_tok_idx: DevBuf<i32>,
	pub(super) moe_pair_idx: DevBuf<i32>,
	pub(super) moe_exp_ids: DevBuf<i32>,
	pub(super) moe_weights: DevBuf<f32>,
	pub(super) moe_n_groups: DevBuf<i32>,
	pub(super) moe_grp_exp: DevBuf<i32>,
	pub(super) moe_grp_cnt: DevBuf<i32>,
	pub(super) moe_grp_pairs: DevBuf<i32>,
	pub(super) moe_grp_toks: DevBuf<i32>,
	/// Handoff counters of the fused MoE back half, one per pair / group / token, strided by 32
	/// `u32` (must match `MOE_PAIR_DONE_STRIDE` in `kernels/fitq.cpp`), each cleared by its own
	/// last consumer; `moe_pair_grp` maps a pair to its expert group. `moe_sw_*` are the swiglu
	/// epilogue's quantized activations, which must not alias the gate_up's input rows while other
	/// blocks still read them.
	pub(super) moe_pair_grp: DevBuf<i32>,
	pub(super) moe_pair_gu_done: DevBuf<u32>,
	pub(super) moe_grp_sw_done: DevBuf<u32>,
	pub(super) moe_grp_sw_ack: DevBuf<u32>,
	pub(super) moe_pair_dn_done: DevBuf<u32>,
	pub(super) moe_tok_dn_ack: DevBuf<u32>,
	pub(super) moe_sw_xq: DevBuf<i8>,
	pub(super) moe_sw_xd: DevBuf<f32>,
	pub(super) moe_sw_xtot: DevBuf<f32>,
	pub(super) moe_gu_y: DevBuf<f32>,
	pub(super) moe_dn_y: DevBuf<f32>,
	pub(super) sh_act: DevBuf<f32>,
	pub(super) sh_gsc: DevBuf<f32>,
	pub(super) dense_gu: DevBuf<f32>,
	pub(super) dense_act: DevBuf<f32>,
	pub(super) logits: DevBuf<f32>,
	pub(super) best: DevBuf<i32>,
	pub(super) err: DevBuf<i32>,
	pub(super) verify_ple_gvn: DevBuf<f32>,
	pub(super) verify_gdn_conv_in: DevBuf<f32>,
	pub(super) verify_gdn_k: DevBuf<f32>,
	pub(super) verify_gdn_v: DevBuf<f32>,
	pub(super) verify_gdn_db: DevBuf<f32>,
	pub(super) tap_buf: DevBuf<f32>,
	#[allow(dead_code)]
	pub(super) top16_part_i: DevBuf<i32>,
	#[allow(dead_code)]
	pub(super) top16_part_v: DevBuf<f32>,
	#[allow(dead_code)]
	pub(super) top16_cand: DevBuf<i32>,
	#[allow(dead_code)]
	pub(super) top16_unary: DevBuf<f32>,
	pub(super) sample_part_i: DevBuf<i32>,
	pub(super) sample_part_v: DevBuf<f32>,
	pub(super) sample_part_stats: DevBuf<f32>,
	pub(super) sample_out_i: DevBuf<i32>,
	pub(super) sample_out_v: DevBuf<f32>,
	pub(super) sample_out_stats: DevBuf<f32>,
	pub(super) sdma_send_f16: DevBuf<u16>,
	pub(super) sdma_recv_f16: [DevBuf<u16>; 2],
	pub(super) sdma_own_ready: Event,
	pub(super) sdma_recv_done: Event,
	pub(super) gdn_wy_w: DevBuf<u16>,
	pub(super) gdn_wy_u: DevBuf<f32>,
	pub(super) gdn_wy_q: DevBuf<u16>,
	pub(super) gdn_wy_k: DevBuf<u16>,
	pub(super) gdn_wy_qk: DevBuf<u16>,
	pub(super) gdn_wy_g_end: DevBuf<f32>,
}

impl Drop for QwenEngine {
	fn drop(&mut self) {
		self.sync_all();
		self.graphs.clear();
		self.commit_graphs.clear();
		self.draft_graphs.clear();
		self.drafter = None;
		for r in &self.ranks {
			hip::set_device(r.dev);
			hip::event_destroy(r.sdma_own_ready);
			hip::event_destroy(r.sdma_recv_done);
			// SAFETY: `self.sync_all()` above drained `r.s`, `self.graphs` are already destroyed,
			// and remaining field drops only call `hipFree`.
			unsafe { hip::stream_destroy(r.s) };
		}
	}
}

pub struct QwenEngine {
	pub(super) graphs: HashMap<GraphKey, Vec<CapturedGraph>>,
	/// Lazily captured commit-verify graphs, one per slot and rank (each slot's graph reads its
	/// own commit-meta region so back-to-back accepts for different slots never race).
	pub(super) commit_graphs: Vec<Vec<CapturedGraph>>,
	pub(super) draft_graphs: Vec<CapturedGraph>,
	pub(super) ranks: Vec<RankState>,
	pub(super) model_dir: std::path::PathBuf,
	pub(super) geom: QwenGeom,
	pub(super) ple_hasher: Option<Vec<PleHasher>>,
	pub(super) drafter: Option<DFlash2Drafter>,
	pub(super) last_verify: Vec<VerifySlot>,
	pub(super) last_scored_rows: usize,
	pub(super) n_slots: usize,
	/// Tokens whose effects are in each slot's state.
	pub(super) slot_pos: Vec<usize>,
	pub(super) kv: KvPool,
	/// Per-slot decode-state snapshots; empty for a single-slot engine.
	pub(super) snap: SnapshotPool,
	pub(super) max_ctx: usize,
	pub(super) prompt_len: Option<usize>,
	/// `(slot, row_off, rows, pos0)` of taps captured by the previous forward.
	pub(super) pending_taps: Option<(usize, usize, usize, usize)>,
	pub(super) sample_cache: Vec<RankTopK>,
}

impl QwenEngine {
	pub fn load(
		model_dir: &Path, max_ctx: usize, tp: usize, ple_placement: PlePlacement,
	) -> Result<Self, String> {
		Self::load_config(model_dir, max_ctx, tp, ple_placement, None, 1)
	}

	#[cfg(test)]
	pub fn load_with_moe_override(
		model_dir: &Path, max_ctx: usize, tp: usize, ple_placement: PlePlacement,
		moe_override: Option<MoeShardMode>,
	) -> Result<Self, String> {
		Self::load_config(model_dir, max_ctx, tp, ple_placement, moe_override, 1)
	}

	pub fn load_with_slots(
		model_dir: &Path, max_ctx: usize, tp: usize, ple_placement: PlePlacement, n_slots: usize,
	) -> Result<Self, String> {
		Self::load_config(model_dir, max_ctx, tp, ple_placement, None, n_slots)
	}

	fn load_config(
		model_dir: &Path, max_ctx: usize, tp: usize, ple_placement: PlePlacement,
		moe_override: Option<MoeShardMode>, n_slots: usize,
	) -> Result<Self, String> {
		let t0 = Instant::now();
		if !(1..=MAX_SLOTS).contains(&n_slots) {
			return Err(format!("--slots {n_slots} out of range (expected 1..={MAX_SLOTS})"));
		}
		let n_dev = hip::init();
		if !(1..=3).contains(&tp) {
			return Err(format!("TP={tp} unsupported (expected 1, 2, or 3)"));
		}
		if n_dev < tp {
			return Err(format!("requested TP={tp} but only {n_dev} GPUs visible"));
		}
		let devs: Vec<usize> = (0..tp).collect();
		hip::enable_peer_mesh(&devs)?;

		let fq = Fitq::open(model_dir)?;
		let geom = QwenGeom::from_config_and_fitq(model_dir, &fq, ple_placement)?;
		let kv = KvPool::new(n_slots, max_ctx);
		let kv_pool_tokens = kv.pages_total * KV_PAGE_TOKENS;
		let plans: Vec<ShardPlan> = (0..tp)
			.map(|rank| match moe_override {
				Some(mode) => ShardPlan::with_moe_mode(&geom, tp, rank, mode),
				None => ShardPlan::new(&geom, tp, rank),
			})
			.collect::<Result<_, _>>()?;
		let moe_mode = plans[0].moe_mode;
		let ple_hasher = match geom.ple {
			Some(ple) => {
				let m = load_ple_hash_meta_at(&fq, &geom.tensor_prefix, ple.layer)?;
				let eos = geom.eos_token_id as i64;
				Some((0..n_slots).map(|_| PleHasher::new(m.mult, m.sizes, m.offs, eos)).collect())
			}
			None => None,
		};
		let loaded = load_all_ranks(&fq, &geom, &plans, &devs)?;

		let (n_experts, top_k, moe_inter, shared_inter) = match geom.ffn {
			FfnKind::Moe { n_experts, top_k, moe_inter, shared_inter } => {
				(n_experts, top_k, moe_inter, shared_inter)
			}
			FfnKind::DenseSwiGlu { .. } => (0, 0, 0, 0),
		};
		let xs = MAX_BATCH * top_k.max(1);
		// Pairs the fused back half can see: MOE_FUSE_MAX_BATCH tokens x top_k, matching the batch
		// gate in fk_moe_back_half.
		let fuse_pairs = MOE_FUSE_MAX_BATCH * top_k.max(1);
		let pair_iota: Vec<i32> = (0..xs as i32).collect();

		let hidden = geom.hidden;
		let hc_dim = geom.hc_dim();
		let hc_rank = geom.hc_rank();
		let has_hc = matches!(geom.residual, ResidualKind::HyperConn4 { .. });
		let has_ple = geom.ple.is_some();
		let ple_heads = geom.ple.map_or(0, |p| p.n_heads);
		let ple_embed = geom.ple.map_or(0, |p| p.embed_dim);
		let (idx_hq, idx_dim, idx_group, has_idx) = match geom.attn {
			AttnKind::Qsa { idx_hq, idx_dim, idx_group, .. } => (idx_hq, idx_dim, idx_group, true),
			AttnKind::DenseGqa => (0, 0, 1, false),
		};
		let idx_qk_out = (idx_hq + 1) * idx_dim;
		let max_groups = if has_idx { max_ctx.div_ceil(idx_group) } else { 0 };
		// A single slot keeps an identity page map, so only multi-slot engines hold snapshots.
		let n_snapshots = if n_slots > 1 { SNAPSHOT_SLOTS } else { 0 };
		let snap_drafter_elems = n_snapshots * DF2_LAYERS * 2 * DF2_WINDOW * drafter_kv_rows(tp);

		let layers = LayerCounts::new(&geom);
		let mut ranks = Vec::with_capacity(tp);
		let mut snap_ranks = Vec::with_capacity(tp);
		for (rank, (dev, s, w)) in loaded.into_iter().enumerate() {
			hip::set_device(dev);
			let plan = &plans[rank];
			let mut qsa_kc = Vec::new();
			let mut qsa_vc = Vec::new();
			let mut idx_kc = Vec::new();
			let mut idx_sel = Vec::new();
			let mut idx_sel_n = Vec::new();
			for l in 0..geom.n_layers {
				if geom.is_full_attn(l) {
					qsa_kc.push(DevBuf::zeroed(kv_pool_tokens * plan.hkv_local * geom.head_dim, s));
					qsa_vc.push(DevBuf::zeroed(kv_pool_tokens * plan.hkv_local * geom.head_dim, s));
					if has_idx {
						idx_kc.push(DevBuf::zeroed(n_slots * max_groups * idx_dim, s));
						idx_sel.push(DevBuf::new(MAX_BATCH * IDX_SEL_STRIDE));
						idx_sel_n.push(DevBuf::new(MAX_BATCH));
					}
				}
			}
			assert_eq!(qsa_kc.len(), layers.full, "every full-attention layer must own a KV buffer");
			assert_eq!(idx_kc.len(), layers.idx, "every QSA layer must own indexer buffers");
			let n_gdn_layers = layers.gdn;
			let n_qsa_layers = layers.idx;
			let n_full_layers = layers.full;
			let gdn_conv_dim = plan.gdn_conv_dim(&geom);
			let gdn_state_elems = plan.gdn_hv_local * geom.gdn_d * geom.gdn_d;
			let idx_tail_elems = if has_idx { idx_group * idx_dim } else { 0 };
			let gdn_conv_states =
				DevBuf::zeroed(n_gdn_layers * n_slots * (geom.gdn_conv_k - 1) * gdn_conv_dim, s);
			let gdn_states = DevBuf::zeroed(n_gdn_layers * n_slots * gdn_state_elems, s);
			let verify_gdn_conv_in = DevBuf::new(n_gdn_layers * MAX_VERIFY_ROWS * gdn_conv_dim);
			let verify_gdn_k = DevBuf::new(n_gdn_layers * MAX_VERIFY_ROWS * plan.gdn_hk_local * geom.gdn_d);
			let verify_gdn_v = DevBuf::new(n_gdn_layers * MAX_VERIFY_ROWS * plan.gdn_hv_local * geom.gdn_d);
			let verify_gdn_db = DevBuf::new(n_gdn_layers * MAX_VERIFY_ROWS * 2 * plan.gdn_hv_local);
			let idx_k_tail = DevBuf::zeroed(n_qsa_layers * n_slots * idx_tail_elems, s);
			let verify_idx_tail_steps = DevBuf::new(n_qsa_layers * MAX_VERIFY_ROWS * idx_tail_elems);
			// Snapshot regions sized for one slot's worst case at `max_ctx`, next to the state
			// they copy: KV pages are pinned by reference, only the flat buffers appear here.
			let kv_tail_plan = KvTailPlan::for_rank(&geom, plan.hkv_local);
			if n_snapshots > 0 {
				snap_ranks.push(SnapRank {
					conv: DevBuf::zeroed(n_snapshots * n_gdn_layers * (geom.gdn_conv_k - 1) * gdn_conv_dim, s),
					gdn: DevBuf::zeroed(n_snapshots * n_gdn_layers * gdn_state_elems, s),
					idx_tail: DevBuf::zeroed(n_snapshots * n_qsa_layers * idx_tail_elems, s),
					idx_kc: DevBuf::zeroed(n_snapshots * n_qsa_layers * max_groups * idx_dim, s),
					ple_conv: DevBuf::zeroed(n_snapshots * if has_ple { 9 * hc_dim } else { 0 }, s),
					drafter: DevBuf::zeroed(snap_drafter_elems, s),
					kv_tail: DevBuf::zeroed(kv_tail_plan.pool_elems(n_snapshots), s),
				});
			}
			let moe_inter_local = if n_experts == 0 {
				0
			} else if plan.moe_mode == MoeShardMode::OwnedExperts {
				moe_inter
			} else {
				moe_inter / tp
			};
			let dense_inter_local = plan.dense_inter_len();
			let max_k = hc_dim
				.max(hidden)
				.max(plan.gdn_hv_local * geom.gdn_d)
				.max(plan.hq_local * geom.head_dim)
				.max(moe_inter_local)
				.max(dense_inter_local);
			let max_k_blks = max_k.div_ceil(32);
			let vocab_n = w.vocab_n;
			let rs = RankState {
				dev,
				s,
				w,
				xs: xs as i32,
				n_gdn_layers,
				n_qsa_layers,
				n_full_layers,
				hkv_local: plan.hkv_local,
				gdn_hk_local: plan.gdn_hk_local,
				gdn_hv_local: plan.gdn_hv_local,
				gdn_conv_dim,
				gdn_state_elems,
				idx_tail_elems,
				ple_conv_state: DevBuf::zeroed(if has_ple { n_slots * 9 * hc_dim } else { 0 }, s),
				gdn_conv_states,
				gdn_states,
				qsa_kc,
				qsa_vc,
				idx_kc,
				idx_k_tail,
				verify_idx_tail_steps,
				tok_buf: DevBuf::new(MAX_BATCH),
				pos_buf: DevBuf::new(MAX_BATCH),
				slot_buf: DevBuf::new(MAX_BATCH),
				kv_page_table: DevBuf::new(n_slots * kv.pages_per_slot),
				commit_meta_buf: DevBuf::new(4 * n_slots),
				host_commit_meta: Box::new([0; 4 * MAX_SLOTS]),
				ple_row_ids: DevBuf::new(MAX_BATCH * ple_heads),
				h4: DevBuf::new(MAX_BATCH * hc_dim),
				hc_normed: DevBuf::new(if has_hc { MAX_BATCH * hc_dim } else { 0 }),
				hc_scaled: DevBuf::new(if has_hc { MAX_BATCH * hc_dim } else { 0 }),
				hc_lora: DevBuf::new(MAX_BATCH * hc_rank),
				hc_mix_w: DevBuf::new(if has_hc { MAX_BATCH * hc_dim } else { 0 }),
				hc_inj: DevBuf::new(if has_hc { MAX_BATCH * 4 } else { 0 }),
				hc_down_ready: DevBuf::zeroed(if has_hc && tp > 1 { MAX_BATCH } else { 0 }, s),
				hc_down_produced: DevBuf::zeroed(if has_hc && tp > 1 { MAX_BATCH } else { 0 }, s),
				hc_down_consumed: DevBuf::zeroed(
					if has_hc && tp > 1 { MAX_BATCH * HC_DOWN_MAX_TILES } else { 0 },
					s,
				),
				hc_lora_done: DevBuf::zeroed(if has_hc && tp > 1 { MAX_BATCH } else { 0 }, s),
				hc_lora_ack: DevBuf::zeroed(if has_hc && tp > 1 { MAX_BATCH } else { 0 }, s),
				quant_done: DevBuf::zeroed(if has_hc { VERIFY_MAX_BATCH * 32 } else { 0 }, s),
				mixed: DevBuf::new(MAX_BATCH * hidden),
				ple_emb: DevBuf::new(MAX_BATCH * ple_embed),
				ple_key: DevBuf::new(if has_ple { MAX_BATCH * hc_dim } else { 0 }),
				ple_val: DevBuf::new(if has_ple { MAX_BATCH * hidden } else { 0 }),
				ple_gv: DevBuf::new(if has_ple { MAX_BATCH * hc_dim } else { 0 }),
				ple_gvn: DevBuf::new(if has_ple { MAX_BATCH * hc_dim } else { 0 }),
				qkv_in: DevBuf::new(
					MAX_BATCH * plan.gdn_qkvz_dim(&geom).max(plan.hq_local * 2 * geom.head_dim),
				),
				qkv_out: DevBuf::new(MAX_BATCH * plan.gdn_conv_dim(&geom)),
				q_rot: DevBuf::new(MAX_BATCH * plan.hq_local * geom.head_dim),
				ab_buf: DevBuf::new(MAX_BATCH * 2 * plan.gdn_hv_local),
				kv_buf: DevBuf::new(MAX_BATCH * 2 * plan.hkv_local * geom.head_dim),
				idx_qk: DevBuf::new(if has_idx { MAX_BATCH * idx_qk_out } else { 0 }),
				idx_q: DevBuf::new(if has_idx { MAX_BATCH * idx_hq * idx_dim } else { 0 }),
				idx_k_raw: DevBuf::new(if has_idx { MAX_BATCH * idx_dim } else { 0 }),
				idx_scores: DevBuf::new(MAX_BATCH * max_groups),
				idx_sel,
				idx_sel_n,
				idx_pm: DevBuf::new(if has_idx { MAX_BATCH * plan.hq_local * 8 } else { 0 }),
				idx_pl: DevBuf::new(if has_idx { MAX_BATCH * plan.hq_local * 8 } else { 0 }),
				idx_pacc: DevBuf::new(if has_idx { MAX_BATCH * plan.hq_local * 8 * geom.head_dim } else { 0 }),
				idx_score_stride: max_groups,
				idx_groups: max_groups,
				attn_core: DevBuf::new(
					MAX_BATCH * (plan.hq_local * geom.head_dim).max(plan.gdn_hv_local * geom.gdn_d),
				),
				own_out: DevBuf::new(MAX_BATCH * hidden),
				p2p: P2pRank {
					scratch: FinegrainedBuf::zeroed(hip::p2p_scratch_len(tp), s),
					flags: FinegrainedBuf::zeroed(hip::p2p_flags_len(tp), s),
					seq_ctrs: DevBuf::zeroed(hip::P2P_MAX_BLOCKS, s),
					peer_scratch: [ptr::null_mut(); 2],
					peer_flags: [ptr::null_mut(); 2],
					bf16_scratch: FinegrainedBuf::zeroed(
						if tp > 1 { 2 * tp * MAX_VERIFY_ROWS * (hidden / 4) } else { 0 },
						s,
					),
					bf16_flags: FinegrainedBuf::zeroed(if tp > 1 { 2 * tp * MAX_VERIFY_ROWS } else { 0 }, s),
					bf16_push_seq: DevBuf::zeroed(usize::from(tp > 1), s),
					bf16_recv_seq: DevBuf::zeroed(if tp > 1 { MAX_VERIFY_ROWS } else { 0 }, s),
					bf16_arrival: DevBuf::zeroed(usize::from(tp > 1), s),
					bf16_row_hash: DevBuf::zeroed(if tp > 1 { 2 * MAX_VERIFY_ROWS } else { 0 }, s),
					peer_bf16_scratch: [ptr::null_mut(); 2],
					peer_bf16_flags: [ptr::null_mut(); 2],
				},
				xq: DevBuf::new(max_k_blks * xs * 32),
				xd: DevBuf::new(max_k_blks * xs),
				xtot: DevBuf::new(xs),
				router_logits: DevBuf::new(MAX_BATCH * n_experts),
				moe_tok_idx: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
				moe_pair_idx: DevBuf::from_slice(if n_experts > 0 { &pair_iota } else { &[] }, s),
				moe_exp_ids: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
				moe_weights: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
				moe_n_groups: DevBuf::new(usize::from(n_experts > 0)),
				moe_grp_exp: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
				moe_grp_cnt: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
				moe_grp_pairs: DevBuf::new(if n_experts > 0 { xs * 16 } else { 0 }),
				moe_grp_toks: DevBuf::new(if n_experts > 0 { xs * 16 } else { 0 }),
				moe_pair_grp: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
				moe_pair_gu_done: DevBuf::zeroed(if n_experts > 0 { fuse_pairs * 32 } else { 0 }, s),
				moe_grp_sw_done: DevBuf::zeroed(if n_experts > 0 { fuse_pairs * 32 } else { 0 }, s),
				moe_grp_sw_ack: DevBuf::zeroed(if n_experts > 0 { fuse_pairs * 32 } else { 0 }, s),
				moe_pair_dn_done: DevBuf::zeroed(if n_experts > 0 { fuse_pairs * 32 } else { 0 }, s),
				moe_tok_dn_ack: DevBuf::zeroed(if n_experts > 0 { MOE_FUSE_MAX_BATCH * 32 } else { 0 }, s),
				moe_sw_xq: DevBuf::new(if n_experts > 0 { moe_inter_local.div_ceil(32) * xs * 32 } else { 0 }),
				moe_sw_xd: DevBuf::new(if n_experts > 0 { moe_inter_local.div_ceil(32) * xs } else { 0 }),
				moe_sw_xtot: DevBuf::new(if n_experts > 0 { xs } else { 0 }),
				moe_gu_y: DevBuf::new(xs * 2 * moe_inter_local.max(shared_inter)),
				moe_dn_y: DevBuf::new(if n_experts > 0 { xs * hidden } else { 0 }),
				sh_act: DevBuf::new(MAX_BATCH * shared_inter),
				sh_gsc: DevBuf::new(if shared_inter > 0 { MAX_BATCH } else { 0 }),
				dense_gu: DevBuf::new(MAX_BATCH * 2 * dense_inter_local),
				dense_act: DevBuf::new(MAX_BATCH * dense_inter_local),
				logits: DevBuf::new(MAX_BATCH * vocab_n),
				best: DevBuf::new(MAX_BATCH * 2),
				err: DevBuf::zeroed(1, s),
				verify_ple_gvn: DevBuf::new(if has_ple { MAX_VERIFY_ROWS * hc_dim } else { 0 }),
				verify_gdn_conv_in,
				verify_gdn_k,
				verify_gdn_v,
				verify_gdn_db,
				tap_buf: DevBuf::new(5 * MAX_BATCH * hidden),
				top16_part_i: DevBuf::new(MAX_VERIFY_ROWS * 256),
				top16_part_v: DevBuf::new(MAX_VERIFY_ROWS * 256),
				top16_cand: DevBuf::new(MAX_VERIFY_ROWS * 16),
				top16_unary: DevBuf::new(MAX_VERIFY_ROWS * 16),
				sample_part_i: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_PARTS * SAMPLE_K_MAX),
				sample_part_v: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_PARTS * SAMPLE_K_MAX),
				sample_part_stats: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_PARTS * 2),
				sample_out_i: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_K_MAX),
				sample_out_v: DevBuf::new(SAMPLE_ROWS_MAX * SAMPLE_K_MAX),
				sample_out_stats: DevBuf::new(SAMPLE_ROWS_MAX * 2),
				sdma_send_f16: DevBuf::new(if tp > 1 { MAX_BATCH * hidden } else { 0 }),
				sdma_recv_f16: [
					DevBuf::new(if tp > 1 { MAX_BATCH * hidden } else { 0 }),
					DevBuf::new(if tp > 2 { MAX_BATCH * hidden } else { 0 }),
				],
				sdma_own_ready: hip::event_create_notiming(),
				sdma_recv_done: hip::event_create_notiming(),
				gdn_wy_w: DevBuf::new(if plan.gdn_hv_local > 0 {
					MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
				} else {
					0
				}),
				gdn_wy_u: DevBuf::new(if plan.gdn_hv_local > 0 {
					MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
				} else {
					0
				}),
				gdn_wy_q: DevBuf::new(if plan.gdn_hv_local > 0 {
					MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
				} else {
					0
				}),
				gdn_wy_k: DevBuf::new(if plan.gdn_hv_local > 0 {
					MAX_BATCH.div_ceil(64) * 64 * plan.gdn_hv_local * geom.gdn_d
				} else {
					0
				}),
				gdn_wy_qk: DevBuf::new(if plan.gdn_hv_local > 0 {
					MAX_BATCH.div_ceil(64) * plan.gdn_hv_local * 64 * 64
				} else {
					0
				}),
				gdn_wy_g_end: DevBuf::new(if plan.gdn_hv_local > 0 {
					MAX_BATCH.div_ceil(64) * plan.gdn_hv_local
				} else {
					0
				}),
			};
			hip::sync(s);
			ranks.push(rs);
		}

		let scratch_ptrs: Vec<*mut f32> = ranks.iter().map(|r| r.p2p.scratch.ptr()).collect();
		let flag_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.p2p.flags.ptr()).collect();
		let bf16_scratch_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.p2p.bf16_scratch.ptr()).collect();
		let bf16_flag_ptrs: Vec<*mut u64> = ranks.iter().map(|r| r.p2p.bf16_flags.ptr()).collect();
		for (i, r) in ranks.iter_mut().enumerate() {
			let mut slot = 0;
			for peer in 0..tp {
				if peer != i {
					r.p2p.peer_scratch[slot] = scratch_ptrs[peer];
					r.p2p.peer_flags[slot] = flag_ptrs[peer];
					r.p2p.peer_bf16_scratch[slot] = bf16_scratch_ptrs[peer];
					r.p2p.peer_bf16_flags[slot] = bf16_flag_ptrs[peer];
					slot += 1;
				}
			}
		}

		hip::set_device(0);
		let (free0, tot0) = hip::mem_info();
		let mut mem_msg = format!(
			"qwen ({}, TP={tp}, moe={moe_mode:?}): loaded in {:.2}s (GPU0 {:.2}/{:.2} GiB free",
			geom.model_type,
			t0.elapsed().as_secs_f64(),
			free0 as f64 / (1u64 << 30) as f64,
			tot0 as f64 / (1u64 << 30) as f64,
		);
		for dev in 1..tp {
			hip::set_device(dev);
			let (free, tot) = hip::mem_info();
			mem_msg.push_str(&format!(
				", GPU{dev} {:.2}/{:.2} GiB free",
				free as f64 / (1u64 << 30) as f64,
				tot as f64 / (1u64 << 30) as f64
			));
		}
		mem_msg.push(')');
		eprintln!("{mem_msg}");
		let snap = SnapshotPool::new(snap_ranks, n_snapshots);
		if snap.budget_bytes > 0 {
			eprintln!(
				"snapshots: {n_snapshots} x {:.1} MiB = {:.1} MiB of device state across {tp} ranks \
				 (KV pages pinned by reference, not copied)",
				snap.bytes_per_snapshot as f64 / (1u64 << 20) as f64,
				snap.budget_bytes as f64 / (1u64 << 20) as f64,
			);
		}

		Ok(Self {
			graphs: HashMap::new(),
			commit_graphs: Vec::new(),
			draft_graphs: Vec::new(),
			ranks,
			model_dir: model_dir.to_path_buf(),
			geom,
			ple_hasher,
			drafter: None,
			last_verify: Vec::new(),
			last_scored_rows: 0,
			n_slots,
			slot_pos: vec![0; n_slots],
			kv,
			snap,
			max_ctx,
			prompt_len: None,
			pending_taps: None,
			sample_cache: Vec::new(),
		})
	}

	pub fn geom(&self) -> &QwenGeom {
		&self.geom
	}

	pub fn tp(&self) -> usize {
		self.ranks.len()
	}

	pub fn load_drafter(&mut self, drafter_path: &Path) -> Result<(), String> {
		self.draft_graphs.clear();
		let devs_and_streams: Vec<(usize, Stream)> = self.ranks.iter().map(|r| (r.dev, r.s)).collect();
		let dr = DFlash2Drafter::load(
			drafter_path,
			&self.model_dir,
			&devs_and_streams,
			&self.geom,
			self.n_slots,
		)?;
		self.drafter = Some(dr);
		Ok(())
	}

	pub fn has_drafter(&self) -> bool {
		self.drafter.is_some()
	}

	/// Reset every slot and discard all snapshots; snapshot ids handed out before the reset
	/// become stale and are ignored by [`QwenEngine::restore_snapshot`] and
	/// [`QwenEngine::release_snapshot`].
	pub fn reset(&mut self) {
		self.sync_all();
		for r in &self.ranks {
			hip::set_device(r.dev);
			r.ple_conv_state.zero(r.s);
			r.gdn_conv_states.zero(r.s);
			r.gdn_states.zero(r.s);
			r.idx_k_tail.zero(r.s);
			r.p2p.flags.zero(r.s);
			r.p2p.seq_ctrs.zero(r.s);
			r.p2p.bf16_flags.zero(r.s);
			r.p2p.bf16_push_seq.zero(r.s);
			r.p2p.bf16_recv_seq.zero(r.s);
			r.hc_down_ready.zero(r.s);
			r.hc_down_produced.zero(r.s);
			r.hc_down_consumed.zero(r.s);
			r.hc_lora_done.zero(r.s);
			r.hc_lora_ack.zero(r.s);
			r.quant_done.zero(r.s);
			r.moe_pair_gu_done.zero(r.s);
			r.moe_grp_sw_done.zero(r.s);
			r.moe_grp_sw_ack.zero(r.s);
			r.moe_pair_dn_done.zero(r.s);
			r.moe_tok_dn_ack.zero(r.s);
			r.p2p.bf16_arrival.zero(r.s);
			r.p2p.bf16_row_hash.zero(r.s);
			r.err.zero(r.s);
		}
		if let Some(dr) = &self.drafter {
			dr.reset_p2p();
		}
		self.sync_all();
		if let Some(hashers) = &mut self.ple_hasher {
			for h in hashers {
				h.reset();
			}
		}
		self.pending_taps = None;
		self.prompt_len = None;
		self.sample_cache.clear();
		self.last_scored_rows = 0;
		// A full reset discards every snapshot too, releasing the KV pages they pinned.
		for k in 0..self.snap.entries.len() {
			if let Some(entry) = self.snap.entries[k].take() {
				self.kv.unpin(&entry.pages);
			}
		}
		for slot in 0..self.n_slots {
			self.kv.reset_slot(slot);
			self.slot_pos[slot] = 0;
		}
	}

	/// Clear one slot's sequence state so a new request can reuse it, leaving other slots live.
	fn reset_slot_state(&mut self, slot: usize) {
		assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
		self.sync_all();
		let conv_ring = self.geom.gdn_conv_k - 1;
		let hc_dim = self.geom.hc_dim();
		for r in &self.ranks {
			hip::set_device(r.dev);
			let conv_slot = conv_ring * r.gdn_conv_dim;
			for l in 0..r.n_gdn_layers {
				r.gdn_conv_states.zero_at((l * self.n_slots + slot) * conv_slot, conv_slot, r.s);
				r.gdn_states.zero_at((l * self.n_slots + slot) * r.gdn_state_elems, r.gdn_state_elems, r.s);
			}
			if self.geom.ple.is_some() {
				r.ple_conv_state.zero_at(slot * 9 * hc_dim, 9 * hc_dim, r.s);
			}
			for l in 0..r.n_qsa_layers {
				if r.idx_tail_elems > 0 {
					r.idx_k_tail.zero_at((l * self.n_slots + slot) * r.idx_tail_elems, r.idx_tail_elems, r.s);
				}
			}
		}
		if let Some(hashers) = &mut self.ple_hasher {
			hashers[slot].reset();
		}
		if slot == 0 {
			self.pending_taps = None;
			self.prompt_len = None;
		}
		self.kv.reset_slot(slot);
		self.slot_pos[slot] = 0;
		self.sample_cache.clear();
		self.last_scored_rows = 0;
		self.sync_all();
	}

	/// KV tokens snapshots monopolise: pages they pin that no slot's page list also covers, so
	/// subtracting them from the scheduler's free KV does not charge a live slot's pages twice.
	pub fn pinned_kv_tokens(&self) -> usize {
		self.kv.pinned_only_pages() * KV_PAGE_TOKENS
	}

	/// KV tokens dropping snapshot `id` would return to the pool right now.
	pub fn snapshot_free_tokens(&self, id: usize) -> usize {
		let Some(entry) = self.snap.entries.get(id).and_then(Option::as_ref) else {
			return 0;
		};
		self.kv.pages_freed_by_one_unpin(&entry.pages) * KV_PAGE_TOKENS
	}

	/// Whether snapshot `id` shares a pinned-only page with another snapshot.
	pub fn snapshot_shares(&self, id: usize) -> bool {
		let Some(entry) = self.snap.entries.get(id).and_then(Option::as_ref) else {
			return false;
		};
		self.kv.pages_share_pins(&entry.pages)
	}

	/// Snapshot `slot`'s decode state into a free pool entry and return the entry id.
	///
	/// `pos` is the committed prefix length the scheduler expects the slot to hold; it must match
	/// `slot_pos[slot]` so the entry records exactly what the engine has committed. The flat
	/// per-slot state is copied device-to-device. The KV pages covering the whole 16-token pages
	/// of `pos` are pinned instead, and the rows of the partial tail page are copied into the
	/// entry: a restoring slot needs its own page to write its next row into while the snapshot
	/// keeps sharing the full pages with every branch.
	pub fn snapshot_slot(&mut self, slot: usize, pos: usize) -> Option<usize> {
		self.flush_pending_taps();
		assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
		assert_eq!(
			self.slot_pos[slot], pos,
			"scheduler and engine disagree on slot {slot}'s committed length"
		);
		let full_pages = pos / KV_PAGE_TOKENS;
		let partial = !pos.is_multiple_of(KV_PAGE_TOKENS);
		// Entries are indexed per QSA layer for indexer state and per full-attention layer for
		// the KV tail page. A model whose indexer covered only some full-attention layers would
		// break that pairing, so refuse rather than copy a mis-sized region. DenseGqa has no
		// indexer state (`n_qsa_layers == 0`) and copies its KV tail pages per full layer.
		let has_idx = matches!(self.geom.attn, AttnKind::Qsa { .. });
		if partial
			&& self.ranks.iter().any(|r| {
				r.qsa_kc.len() != r.n_full_layers
					|| r.qsa_vc.len() != r.n_full_layers
					|| (has_idx && r.n_qsa_layers != r.n_full_layers)
			})
		{
			return None;
		}
		// The slot wrote the rows below `pos`, so it already owns the page covering row `pos`.
		let tail_page = if partial {
			let &p = self.kv.slot_pages[slot].get(full_pages)?;
			usize::try_from(p).ok()?
		} else {
			0
		};
		let id = self.snap.entries.iter().position(Option::is_none)?;
		let (idx_group, idx_dim) = match self.geom.attn {
			AttnKind::Qsa { idx_group, idx_dim, .. } => (idx_group, idx_dim),
			AttnKind::DenseGqa => (1, 0),
		};
		let max_groups = self.ranks[0].idx_groups;
		let idx_groups = if idx_dim > 0 { pos.div_ceil(idx_group).min(max_groups) } else { 0 };
		let conv_ring = self.geom.gdn_conv_k - 1;
		let hc_dim = self.geom.hc_dim();
		self.sync_all();
		for (ri, r) in self.ranks.iter().enumerate() {
			hip::set_device(r.dev);
			let sn = &self.snap.ranks[ri];
			let conv_slot = conv_ring * r.gdn_conv_dim;
			let kv_tail = KvTailPlan {
				n_layers: r.n_full_layers,
				page_elems: KV_PAGE_TOKENS * r.hkv_local * self.geom.head_dim,
			};
			let page_elems = kv_tail.page_elems();
			// SAFETY: every range lies inside the slot's own block of a per-slot buffer and inside
			// snapshot region `id`; `sync_all` above and below orders these copies against the
			// slot's kernels and any later reuse of the region.
			unsafe {
				for l in 0..r.n_gdn_layers {
					hip::copy_d2d(
						sn.conv.ptr().add((id * r.n_gdn_layers + l) * conv_slot),
						r.gdn_conv_states.ptr().add((l * self.n_slots + slot) * conv_slot),
						conv_slot,
						r.s,
					);
					hip::copy_d2d(
						sn.gdn.ptr().add((id * r.n_gdn_layers + l) * r.gdn_state_elems),
						r.gdn_states.ptr().add((l * self.n_slots + slot) * r.gdn_state_elems),
						r.gdn_state_elems,
						r.s,
					);
				}
				if self.geom.ple.is_some() {
					hip::copy_d2d(
						sn.ple_conv.ptr().add(id * 9 * hc_dim),
						r.ple_conv_state.ptr().add(slot * 9 * hc_dim),
						9 * hc_dim,
						r.s,
					);
				}
				for l in 0..r.n_qsa_layers {
					if r.idx_tail_elems > 0 {
						hip::copy_d2d(
							sn.idx_tail.ptr().add((id * r.n_qsa_layers + l) * r.idx_tail_elems),
							r.idx_k_tail.ptr().add((l * self.n_slots + slot) * r.idx_tail_elems),
							r.idx_tail_elems,
							r.s,
						);
					}
					if idx_groups > 0 {
						hip::copy_d2d(
							sn.idx_kc.ptr().add((id * r.n_qsa_layers + l) * max_groups * idx_dim),
							r.idx_kc[l].ptr().add(slot * max_groups * idx_dim),
							idx_groups * idx_dim,
							r.s,
						);
					}
				}
				if partial {
					for l in kv_tail.layers() {
						let (k, v) = kv_tail.offsets(id, l);
						hip::copy_d2d(
							sn.kv_tail.ptr().add(k),
							r.qsa_kc[l].ptr().add(tail_page * page_elems),
							page_elems,
							r.s,
						);
						hip::copy_d2d(
							sn.kv_tail.ptr().add(v),
							r.qsa_vc[l].ptr().add(tail_page * page_elems),
							page_elems,
							r.s,
						);
					}
				}
			}
			if let Some(dr) = &self.drafter {
				dr.save_slot_rings(ri, slot, &sn.drafter, id, r.s);
			}
		}
		self.sync_all();
		let pages = self.kv.pin_pages(slot, full_pages);
		self.snap.entries[id] = Some(SnapshotEntry {
			pos,
			idx_groups,
			pages,
			ple_history: self.ple_hasher.as_ref().map(|h| h[slot].history()),
			drafter: self.drafter.is_some(),
		});
		Some(id)
	}

	/// Restore `slot` from snapshot entry `id`: give the slot the snapshot's pinned KV pages plus
	/// a fresh page for the tail page the snapshot stores, rewrite the slot's page-table row,
	/// copy back the flat state, and rewind its position and n-gram history.
	///
	/// Returns `false`, leaving `slot` untouched, when `id` is stale (for example after a full
	/// reset) or the KV pool has no page left for the tail page. Pending drafter taps for `slot`
	/// are discarded so a later flush cannot write pre-restore rows into the restored rings;
	/// `prompt_len` belongs to whichever forward ran last, so it is cleared only for slot 0,
	/// exactly as [`QwenEngine::reset_slot_state`] does.
	pub fn restore_snapshot(&mut self, slot: usize, id: usize) -> bool {
		assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
		let Some(snap) = self.snap.entries.get(id).and_then(Option::as_ref) else {
			return false;
		};
		let partial = !snap.pos.is_multiple_of(KV_PAGE_TOKENS);
		if partial && self.kv.free.is_empty() && !self.kv.slot_would_free_a_page(slot) {
			return false;
		}
		self.sync_all();
		let fresh = self.kv.restore_slot(slot, &snap.pages, partial);
		let pages_per_slot = self.kv.pages_per_slot;
		// Rewrite the whole row: entries past the snapshot's pages stay zero so a stale position
		// index can never reach a page another slot owns.
		let mut row = vec![0i32; pages_per_slot];
		row[..self.kv.slot_pages[slot].len()].copy_from_slice(&self.kv.slot_pages[slot]);
		let (idx_dim, max_groups) = match self.geom.attn {
			AttnKind::Qsa { idx_dim, .. } => (idx_dim, self.ranks[0].idx_groups),
			AttnKind::DenseGqa => (0, 0),
		};
		let idx_groups = snap.idx_groups;
		let conv_ring = self.geom.gdn_conv_k - 1;
		let hc_dim = self.geom.hc_dim();
		for (ri, r) in self.ranks.iter().enumerate() {
			hip::set_device(r.dev);
			let sn = &self.snap.ranks[ri];
			let conv_slot = conv_ring * r.gdn_conv_dim;
			let kv_tail = KvTailPlan {
				n_layers: r.n_full_layers,
				page_elems: KV_PAGE_TOKENS * r.hkv_local * self.geom.head_dim,
			};
			let page_elems = kv_tail.page_elems();
			// SAFETY: every range lies inside the slot's own block of a per-slot buffer, inside
			// snapshot region `id`, and inside the page table row; `row` stays live and unmodified
			// until the `sync_all` at the end of this function, which also orders these copies
			// against the slot's kernels.
			unsafe {
				r.kv_page_table.upload_at(slot * pages_per_slot, &row, r.s);
				for l in 0..r.n_gdn_layers {
					hip::copy_d2d(
						r.gdn_conv_states.ptr().add((l * self.n_slots + slot) * conv_slot),
						sn.conv.ptr().add((id * r.n_gdn_layers + l) * conv_slot),
						conv_slot,
						r.s,
					);
					hip::copy_d2d(
						r.gdn_states.ptr().add((l * self.n_slots + slot) * r.gdn_state_elems),
						sn.gdn.ptr().add((id * r.n_gdn_layers + l) * r.gdn_state_elems),
						r.gdn_state_elems,
						r.s,
					);
				}
				if self.geom.ple.is_some() {
					hip::copy_d2d(
						r.ple_conv_state.ptr().add(slot * 9 * hc_dim),
						sn.ple_conv.ptr().add(id * 9 * hc_dim),
						9 * hc_dim,
						r.s,
					);
				}
				for l in 0..r.n_qsa_layers {
					if r.idx_tail_elems > 0 {
						hip::copy_d2d(
							r.idx_k_tail.ptr().add((l * self.n_slots + slot) * r.idx_tail_elems),
							sn.idx_tail.ptr().add((id * r.n_qsa_layers + l) * r.idx_tail_elems),
							r.idx_tail_elems,
							r.s,
						);
					}
					if idx_groups > 0 {
						hip::copy_d2d(
							r.idx_kc[l].ptr().add(slot * max_groups * idx_dim),
							sn.idx_kc.ptr().add((id * r.n_qsa_layers + l) * max_groups * idx_dim),
							idx_groups * idx_dim,
							r.s,
						);
					}
				}
				if let Some(p) = fresh {
					let page = usize::try_from(p).expect("KV page id overflow");
					for l in kv_tail.layers() {
						let (k, v) = kv_tail.offsets(id, l);
						hip::copy_d2d(
							r.qsa_kc[l].ptr().add(page * page_elems),
							sn.kv_tail.ptr().add(k),
							page_elems,
							r.s,
						);
						hip::copy_d2d(
							r.qsa_vc[l].ptr().add(page * page_elems),
							sn.kv_tail.ptr().add(v),
							page_elems,
							r.s,
						);
					}
				}
			}
			// Rings are only restored when the snapshot captured them; a snapshot taken without a
			// drafter leaves the slot's rings stale, which costs draft acceptance, not target output.
			if snap.drafter
				&& let Some(dr) = &self.drafter
			{
				dr.restore_slot_rings(ri, slot, &sn.drafter, id, r.s);
			}
		}
		self.slot_pos[slot] = snap.pos;
		if let (Some(hashers), Some((prev1, prev2))) = (&mut self.ple_hasher, snap.ple_history) {
			hashers[slot].set_history(prev1, prev2);
		}
		if self.pending_taps.is_some_and(|(tapped, _, _, _)| tapped == slot) {
			self.pending_taps = None;
		}
		if slot == 0 {
			self.prompt_len = None;
		}
		self.sample_cache.clear();
		self.last_scored_rows = 0;
		self.sync_all();
		true
	}

	/// Release snapshot entry `id`; the KV pages it was the last holder of return to the pool.
	/// A stale id, such as one from before [`QwenEngine::reset`], is a no-op.
	pub fn release_snapshot(&mut self, id: usize) {
		let Some(entry) = self.snap.entries.get_mut(id).and_then(Option::take) else {
			return;
		};
		self.kv.unpin(&entry.pages);
	}

	/// Tokens whose effects are in slot 0's state (the single-slot position).
	#[cfg(test)]
	pub fn pos(&self) -> usize {
		self.slot_pos[0]
	}

	pub(super) fn sync_all(&self) {
		for r in &self.ranks {
			hip::set_device(r.dev);
			hip::sync(r.s);
		}
	}

	pub(super) fn reset_p2p_state(&self) {
		self.sync_all();
		for r in &self.ranks {
			hip::set_device(r.dev);
			r.p2p.flags.zero(r.s);
			r.p2p.seq_ctrs.zero(r.s);
			r.p2p.bf16_flags.zero(r.s);
			r.p2p.bf16_push_seq.zero(r.s);
			r.p2p.bf16_recv_seq.zero(r.s);
			r.hc_down_ready.zero(r.s);
			r.hc_down_produced.zero(r.s);
			r.hc_down_consumed.zero(r.s);
			r.hc_lora_done.zero(r.s);
			r.hc_lora_ack.zero(r.s);
			r.quant_done.zero(r.s);
			r.moe_pair_gu_done.zero(r.s);
			r.moe_grp_sw_done.zero(r.s);
			r.moe_grp_sw_ack.zero(r.s);
			r.moe_pair_dn_done.zero(r.s);
			r.moe_tok_dn_ack.zero(r.s);
			r.p2p.bf16_arrival.zero(r.s);
			r.p2p.bf16_row_hash.zero(r.s);
			r.err.zero(r.s);
		}
		if let Some(dr) = &self.drafter {
			dr.reset_p2p();
		}
		self.sync_all();
	}

	/// The bf16 push path carries up to MAX_VERIFY_ROWS rows for a verify forward; committed
	/// prefill/decode keeps its 16-row window so chunk numerics stay unchanged, and wider
	/// prefill chunks keep the FP16 SDMA exchange.
	pub(super) fn can_use_p2p_bf16(&self, b: usize, commit: bool) -> bool {
		let cap = if commit { VERIFY_MAX_BATCH } else { MAX_VERIFY_ROWS };
		self.ranks.len() > 1 && b <= cap && self.geom.hidden.is_multiple_of(128)
	}

	pub(super) fn can_fuse_hc_recv(&self, b: usize, commit: bool) -> bool {
		self.can_use_p2p_bf16(b, commit)
			&& matches!(self.geom.residual, ResidualKind::HyperConn4 { .. })
			&& self.geom.hidden == 2048
	}

	pub(super) fn push_residual_bf16_rank(
		&self, rank_idx: usize, b: usize, out_signs: *const u32, do_had_out128: bool,
	) {
		let r = &self.ranks[rank_idx];
		hip::set_device(r.dev);
		// SAFETY: peer BAR1 BF16 scratch/flag pointers remain valid for `self.ranks`' lifetime.
		unsafe {
			hip::fk_p2p_push_bf16(
				r.s,
				r.own_out.ptr(),
				out_signs,
				i32::from(do_had_out128),
				r.p2p.bf16_push_seq.ptr(),
				r.p2p.bf16_arrival.ptr(),
				r.p2p.bf16_row_hash.ptr(),
				r.p2p.peer_bf16_scratch[0],
				r.p2p.peer_bf16_flags[0],
				r.p2p.peer_bf16_scratch[1],
				r.p2p.peer_bf16_flags[1],
				self.geom.hidden as i32,
				b as i32,
				rank_idx as i32,
				self.ranks.len() as i32,
			);
		}
	}

	pub(super) fn recv_residual_bf16_rank(&self, rank_idx: usize, b: usize) {
		let r = &self.ranks[rank_idx];
		let hc_inject = matches!(self.geom.residual, ResidualKind::HyperConn4 { .. });
		hip::set_device(r.dev);
		// SAFETY: local BAR1 BF16 scratch/flags and `r.h4` live on `r.dev` for `self`'s lifetime.
		unsafe {
			hip::fk_p2p_recv_bf16(
				r.s,
				r.own_out.ptr(),
				r.h4.ptr(),
				if hc_inject { r.hc_inj.ptr() } else { ptr::null() },
				r.p2p.bf16_scratch.ptr(),
				r.p2p.bf16_flags.ptr(),
				r.p2p.bf16_recv_seq.ptr(),
				self.geom.hidden as i32,
				b as i32,
				rank_idx as i32,
				self.ranks.len() as i32,
				i32::from(hc_inject),
				hip::P2P_DEFAULT_SPIN,
				r.err.ptr(),
			);
		}
	}

	pub(super) fn allreduce_ple_inplace_rank(&self, rank_idx: usize, b: usize) {
		assert!(b <= MAX_BATCH);
		let embed_dim = self.geom.ple.map_or(self.geom.hidden, |p| p.embed_dim);
		let elems = b * embed_dim;
		assert!(elems.is_multiple_of(4), "PLE allreduce element count {elems} must be a multiple of 4");
		let n_elems = i32::try_from(elems).expect("PLE allreduce size overflow");
		let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
		let r = &self.ranks[rank_idx];
		hip::set_device(r.dev);
		// SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime.
		unsafe {
			hip::fk_p2p_allreduce(
				r.s,
				r.ple_emb.ptr(),
				ptr::null(),
				r.ple_emb.ptr(),
				r.p2p.scratch.ptr(),
				r.p2p.flags.ptr(),
				r.p2p.seq_ctrs.ptr(),
				r.p2p.peer_scratch[0],
				r.p2p.peer_flags[0],
				r.p2p.peer_scratch[1],
				r.p2p.peer_flags[1],
				n_elems,
				i32::try_from(rank_idx).expect("rank index overflow"),
				tp,
				hip::P2P_DEFAULT_SPIN,
				r.err.ptr(),
			);
		}
	}

	pub(super) fn allreduce_ple_inplace(&self, b: usize) {
		for i in 0..self.ranks.len() {
			self.allreduce_ple_inplace_rank(i, b);
		}
	}

	pub(super) fn exchange_and_inject_rank(&self, rank_idx: usize, b: usize) {
		let hidden = self.geom.hidden;
		assert!(
			hidden.is_multiple_of(4) && (4..=hip::P2P_CHUNK_ELEMS).contains(&hidden),
			"hidden {hidden} must be a 4-aligned vector width fitting in P2P_CHUNK_ELEMS"
		);
		assert!(b <= MAX_BATCH);
		let b_i32 = i32::try_from(b).expect("batch size overflow");
		let hidden_i32 = i32::try_from(hidden).expect("hidden size overflow");
		let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
		let r = &self.ranks[rank_idx];
		hip::set_device(r.dev);
		// SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime.
		unsafe {
			hip::fk_p2p_allreduce_hc_inject(
				r.s,
				r.own_out.ptr(),
				r.h4.ptr(),
				r.hc_inj.ptr(),
				r.p2p.scratch.ptr(),
				r.p2p.flags.ptr(),
				r.p2p.seq_ctrs.ptr(),
				r.p2p.peer_scratch[0],
				r.p2p.peer_flags[0],
				r.p2p.peer_scratch[1],
				r.p2p.peer_flags[1],
				b_i32,
				hidden_i32,
				i32::try_from(rank_idx).expect("rank index overflow"),
				tp,
				hip::P2P_DEFAULT_SPIN,
				r.err.ptr(),
			);
		}
	}

	pub(super) fn exchange_and_add_residual_rank(&self, rank_idx: usize, b: usize) {
		let elems = b * self.geom.hidden;
		assert!(b <= MAX_BATCH && elems.is_multiple_of(4));
		let n_elems = i32::try_from(elems).expect("allreduce size overflow");
		let tp = i32::try_from(self.ranks.len()).expect("TP rank count overflow");
		let r = &self.ranks[rank_idx];
		hip::set_device(r.dev);
		// SAFETY: peer BAR1 scratch/flag pointers remain valid for `self.ranks`' lifetime.
		unsafe {
			hip::fk_p2p_allreduce(
				r.s,
				r.own_out.ptr(),
				r.h4.ptr(),
				r.h4.ptr(),
				r.p2p.scratch.ptr(),
				r.p2p.flags.ptr(),
				r.p2p.seq_ctrs.ptr(),
				r.p2p.peer_scratch[0],
				r.p2p.peer_flags[0],
				r.p2p.peer_scratch[1],
				r.p2p.peer_flags[1],
				n_elems,
				i32::try_from(rank_idx).expect("rank index overflow"),
				tp,
				hip::P2P_DEFAULT_SPIN,
				r.err.ptr(),
			);
		}
	}

	pub(super) fn exchange_residual_rank(&self, rank_idx: usize, b: usize) {
		match self.geom.residual {
			ResidualKind::HyperConn4 { .. } => self.exchange_and_inject_rank(rank_idx, b),
			ResidualKind::RmsNorm => self.exchange_and_add_residual_rank(rank_idx, b),
		}
	}

	pub(super) fn exchange_residual(&self, b: usize) {
		let tp = self.ranks.len();
		if tp > 1 && b >= 64 {
			let hidden = self.geom.hidden;
			let elems = b * hidden;
			let elems_i32 = i32::try_from(elems).expect("allreduce size overflow");
			for r in &self.ranks {
				hip::set_device(r.dev);
				// SAFETY: `own_out` and `sdma_send_f16` hold `MAX_BATCH * hidden` elements on `r.dev`.
				unsafe {
					hip::fk_f32_to_f16_clamp(r.s, r.own_out.ptr(), r.sdma_send_f16.ptr(), elems_i32);
				}
				hip::event_record(r.sdma_own_ready, r.s);
			}
			for (i, r) in self.ranks.iter().enumerate() {
				hip::set_device(r.dev);
				let mut slot = 0usize;
				for (p, peer) in self.ranks.iter().enumerate() {
					if p == i {
						continue;
					}
					hip::stream_wait_event(r.s, peer.sdma_own_ready);
					// SAFETY: `peer.sdma_send_f16` and `r.sdma_recv_f16[slot]` hold `MAX_BATCH * hidden` u16s.
					unsafe {
						hip::copy_peer(
							r.sdma_recv_f16[slot].ptr(),
							r.dev,
							peer.sdma_send_f16.ptr(),
							peer.dev,
							elems,
							r.s,
						);
					}
					slot += 1;
				}
				hip::event_record(r.sdma_recv_done, r.s);
			}
			let tp_i32 = i32::try_from(tp).expect("TP rank count overflow");
			let b_i32 = i32::try_from(b).expect("batch size overflow");
			let hidden_i32 = i32::try_from(hidden).expect("hidden size overflow");
			for (i, r) in self.ranks.iter().enumerate() {
				hip::set_device(r.dev);
				for (p, peer) in self.ranks.iter().enumerate() {
					if p != i {
						hip::stream_wait_event(r.s, peer.sdma_recv_done);
					}
				}
				let p0 = r.sdma_recv_f16[0].ptr();
				let p1 = if tp > 2 { r.sdma_recv_f16[1].ptr() } else { std::ptr::null() };
				// SAFETY: `sdma_recv_f16` holds peer contributions completed on `r.s` above.
				unsafe {
					match self.geom.residual {
						ResidualKind::HyperConn4 { .. } => hip::fk_sdma_reduce_hc_inject_f16(
							r.s,
							r.own_out.ptr(),
							p0,
							p1,
							r.h4.ptr(),
							r.hc_inj.ptr(),
							b_i32,
							hidden_i32,
							tp_i32,
						),
						ResidualKind::RmsNorm => hip::fk_sdma_reduce_add_f16(
							r.s,
							r.own_out.ptr(),
							p0,
							p1,
							r.h4.ptr(),
							r.h4.ptr(),
							elems_i32,
							tp_i32,
						),
					}
				}
			}
			return;
		}
		for i in 0..tp {
			self.exchange_residual_rank(i, b);
		}
	}

	pub(super) fn run_plain8(
		r: &RankState, w: &Plain8Dev, x: *const f32, y: *mut f32, b: usize, quantize: bool,
	) {
		Self::run_plain8_strided(r, w, x, y, w.rows, b, quantize);
	}

	pub(super) fn run_plain8_strided(
		r: &RankState, w: &Plain8Dev, x: *const f32, y: *mut f32, y_stride: usize, b: usize,
		quantize: bool,
	) {
		Self::run_plain8_strided_opt(r, w, x, y, y_stride, b, quantize, false);
	}

	#[allow(clippy::too_many_arguments)]
	pub(super) fn run_plain8_strided_opt(
		r: &RankState, w: &Plain8Dev, x: *const f32, y: *mut f32, y_stride: usize, b: usize,
		quantize: bool, skip_had_out128: bool,
	) {
		debug_assert!(y_stride >= w.rows);
		let xs = i32::try_from(b).expect("batch size overflow");
		// SAFETY: `x`, `y`, `w`, and rank scratch buffers are allocated on `r.dev` for `MAX_BATCH`.
		unsafe {
			if quantize && w.rot_in == 128 && b <= 16 {
				let sptr = w.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
				w.s_row.plain8_tiled_had128(
					r.s,
					w.u8_w.ptr(),
					x,
					sptr,
					y,
					w.rows as i64,
					w.cols as i32,
					b as i32,
					y_stride as i32,
				);
			} else {
				if quantize {
					let sptr = w.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
					hip::fk_had_quant(
						r.s,
						x,
						sptr,
						w.cols as i32,
						w.rot_in as i32,
						b as i32,
						r.xq.ptr(),
						r.xd.ptr(),
						std::ptr::null_mut(),
						xs,
					);
				}
				if b <= 16 {
					w.s_row.plain8_tiled(
						r.s,
						w.u8_w.ptr(),
						r.xq.ptr(),
						r.xd.ptr(),
						xs,
						0,
						y,
						w.rows as i64,
						w.cols as i32,
						b as i32,
						y_stride as i32,
					);
				} else {
					w.s_row.plain8_tiled_m64(
						r.s,
						w.u8_w.ptr(),
						r.xq.ptr(),
						r.xd.ptr(),
						xs,
						0,
						y,
						w.rows as i64,
						w.cols as i32,
						b as i32,
						y_stride as i32,
					);
				}
			}
			if w.rot_out == 128 && !skip_had_out128 {
				let optr = w.out_signs.as_ref().map_or(std::ptr::null(), |b| b.ptr());
				hip::fk_had_out128(r.s, y, optr, w.rows as i32, b as i32, y_stride as i32);
			}
		}
	}

	/// Run an output projection whose `rot_out=128` unrotation can be deferred into a posted
	/// BF16 BAR1 push. Returns `Some(out_signs_ptr)` if `had_out128` was deferred.
	pub(super) fn run_out_proj_maybe_defer_had(
		r: &RankState, w: &ProjDev, x: *const f32, y: *mut f32, b: usize, defer_had: bool, quantize: bool,
	) -> Option<*const u32> {
		if defer_had
			&& let ProjDev::Plain8(p) = w
			&& p.rot_out == 128
		{
			Self::run_plain8_strided_opt(r, p, x, y, p.rows, b, quantize, true);
			return Some(p.out_signs.as_ref().map_or(std::ptr::null(), |s| s.ptr()));
		}
		Self::run_proj(r, w, x, y, b, quantize);
		None
	}

	pub(super) fn run_proj(
		r: &RankState, w: &ProjDev, x: *const f32, y: *mut f32, b: usize, quantize: bool,
	) {
		Self::run_proj_strided(r, w, x, y, w.rows(), b, quantize);
	}

	pub(super) fn run_proj_strided(
		r: &RankState, w: &ProjDev, x: *const f32, y: *mut f32, y_stride: usize, b: usize, quantize: bool,
	) {
		debug_assert!(y_stride >= w.rows());
		match w {
			// SAFETY: `x`, `y`, and `e.w` live on `r.dev` and hold `[b, e.cols]` / `[b, y_stride]`.
			ProjDev::Exact(e) => unsafe {
				hip::fk_bf16_gemm(
					r.s,
					e.w.ptr(),
					x,
					y,
					e.rows as i32,
					e.cols as i32,
					b as i32,
					y_stride as i32,
				);
			},
			ProjDev::Plain8(p) => Self::run_plain8_strided(r, p, x, y, y_stride, b, quantize),
			ProjDev::Packed(p) => {
				let xs = i32::try_from(b).expect("batch size overflow");
				// SAFETY: `x`, `y`, `p`, and rank scratch buffers live on `r.dev` for `MAX_BATCH`.
				unsafe {
					if quantize {
						let sptr = p.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
						hip::fk_had_quant(
							r.s,
							x,
							sptr,
							p.cols as i32,
							p.rot_in as i32,
							b as i32,
							r.xq.ptr(),
							r.xd.ptr(),
							r.xtot.ptr(),
							xs,
						);
					}
					let mut b_off = 0usize;
					while b_off < b {
						let n = (b - b_off).min(16);
						if let Some(code) = p.fq_id {
							hip::fk_packed_code(
								r.s,
								code,
								p.streams.ptr(),
								p.s_row.ptr_f32(),
								p.unit,
								r.xq.ptr(),
								r.xd.ptr(),
								r.xtot.ptr(),
								xs,
								b_off as i32,
								y.add(b_off * y_stride),
								p.rows as i64,
								p.cols as i32,
								n as i32,
								y_stride as i32,
							);
						} else {
							hip::fk_packed(
								r.s,
								i32::from(p.is_t6),
								p.streams.ptr(),
								p.s_row.ptr_u16(),
								p.unit,
								r.xq.ptr(),
								r.xd.ptr(),
								r.xtot.ptr(),
								xs,
								b_off as i32,
								y.add(b_off * y_stride),
								p.rows as i64,
								p.cols as i32,
								n as i32,
								y_stride as i32,
							);
						}
						b_off += n;
					}
					if p.rot_out == 128 {
						let optr = p.out_signs.as_ref().map_or(std::ptr::null(), |b| b.ptr());
						hip::fk_had_out128(r.s, y, optr, p.rows as i32, b as i32, y_stride as i32);
					}
				}
			}
		}
	}

	pub(super) fn run_paired_proj(
		r: &RankState, w: &PairedProj, x: *const f32, y: *mut f32, half_rows: usize, b: usize,
	) {
		let stride = 2 * half_rows;
		match w {
			PairedProj::Concat(p) => {
				assert_eq!(p.rows(), stride, "concat proj writes {} rows into a {stride}-row buffer", p.rows());
				Self::run_proj_strided(r, p, x, y, stride, b, true);
			}
			PairedProj::Split { first, second } => {
				// The kernels index `y[row * y_stride + col]`, so a mismatch here
				// walks into the neighbouring batch row instead of faulting.
				assert_eq!(
					first.rows(),
					half_rows,
					"split proj first half has {} rows, buffer holds {half_rows}",
					first.rows()
				);
				assert_eq!(
					second.rows(),
					half_rows,
					"split proj second half has {} rows, buffer holds {half_rows}",
					second.rows()
				);
				// Both halves share `x`, so the trailing Hadamard transform runs
				// twice. k_proj and v_proj differ in `rot_out`, so their quantized
				// inputs differ and the second pass cannot reuse the first.
				Self::run_proj_strided(r, first, x, y, stride, b, true);
				// SAFETY: `y` holds `[b, 2 * half_rows]`, so `y.add(half_rows)` is in-bounds for every row.
				let y_second = unsafe { y.add(half_rows) };
				Self::run_proj_strided(r, second, x, y_second, stride, b, true);
			}
		}
	}

	/// `Some` when `run_proj(..., quantize = true)` on `w` would launch `k_fitq_had_quant_2048`
	/// (a 2048-wide rotated plain8 projection), `None` otherwise.
	pub(super) fn next_quant_for(w: &ProjDev, b: usize) -> Option<NextQuant> {
		match w {
			ProjDev::Plain8(p) if p.rot_in == 2048 && p.cols == 2048 => Some(NextQuant {
				sign_in: p.sign_in.as_ref().map_or(std::ptr::null(), |s| s.ptr()),
				with_xtot: false,
				xs: i32::try_from(b).ok()?,
			}),
			_ => None,
		}
	}

	/// Returns whether the next projection's quant was already run by the HC up-combine epilogue
	/// (the caller then passes `quantize = false`).
	pub(super) fn run_residual_norm(
		r: &RankState, res: &ResidualWeights, b: usize, geom: &QwenGeom,
		p2p_recv: Option<(usize, usize)>, next_quant: Option<NextQuant>, push: Option<PushSide>,
	) -> bool {
		match res {
			ResidualWeights::HyperConn(hc) => Self::run_hc_mix(r, hc, b, geom, p2p_recv, next_quant, push),
			// SAFETY: `r.h4`, `nw`, and `r.mixed` are allocated on `r.dev` for `MAX_BATCH * hidden`.
			ResidualWeights::RmsNorm(nw) => unsafe {
				debug_assert!(p2p_recv.is_none());
				hip::fk_rmsnorm(
					r.s,
					r.h4.ptr(),
					nw.ptr(),
					r.mixed.ptr(),
					geom.hidden as i32,
					b as i32,
					geom.rms_norm_eps,
					1,
				);
				false
			},
		}
	}

	/// Diagnostic switch: `LEET_HC_DU=0` keeps the separate HC launches so the fused side can be
	/// A/B'd against the path it replaces in the same binary.
	fn hc_du_enabled() -> bool {
		static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
		*ON.get_or_init(|| std::env::var("LEET_HC_DU").map_or(true, |v| v != "0"))
	}

	pub(super) fn run_hc_mix(
		r: &RankState, hc: &HcWeights, b: usize, geom: &QwenGeom, p2p_recv: Option<(usize, usize)>,
		next_quant: Option<NextQuant>, push: Option<PushSide>,
	) -> bool {
		let xs = i32::try_from(b).expect("batch size overflow");
		let h = geom.hidden as i32;
		let hc_dim = geom.hc_dim() as i32;
		let hc_rank = geom.hc_rank() as i32;
		unsafe {
			let down_sin = hc.w_down.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
			let down_sout = hc.w_down.out_signs.as_ref().map_or(std::ptr::null(), |b| b.ptr());
			let up_sin = hc.w_up.sign_in.as_ref().map_or(std::ptr::null(), |b| b.ptr());
			let up_sout = hc.w_up.out_signs.as_ref().map_or(std::ptr::null(), |b| b.ptr());
			let hc_p2p_shape = h == 2048 && hc.w_down.rot_in == 8192;
			let fused_down = p2p_recv.is_some() && hc_p2p_shape && b < 64;
			let can_fuse_lora =
				b <= 16 && hc_rank == 256 && hc.w_down.rot_out == 128 && hc.w_up.rot_in == 256;
			let next_q = match &next_quant {
				Some(nq) => (
					nq.sign_in,
					r.xq.ptr(),
					r.xd.ptr(),
					if nq.with_xtot { r.xtot.ptr() } else { std::ptr::null_mut() },
					nq.xs,
				),
				None => (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0),
			};
			if let Some((rank_idx, tp)) = p2p_recv
				&& hc_p2p_shape
				&& fused_down
				&& can_fuse_lora
				&& b <= 8
				&& Self::hc_du_enabled()
			{
				let (p_sout, p_had, p_on) = match &push {
					Some(ps) => (ps.out_signs, i32::from(ps.do_had_out128), 1),
					None => (std::ptr::null(), 0, 0),
				};
				let (q_sign, q_xq, q_xd, q_xtot, q_xs) = next_q;
				let ret = hc.w_down.s_row.hc_du_combine(
					&hc.w_up.s_row,
					r.s,
					r.h4.ptr(),
					hc.hc_norm.ptr(),
					hc.w_inject.ptr(),
					down_sin,
					r.hc_normed.ptr(),
					r.hc_inj.ptr(),
					r.xq.ptr(),
					r.xd.ptr(),
					xs,
					r.own_out.ptr(),
					r.p2p.bf16_scratch.ptr(),
					r.p2p.bf16_flags.ptr(),
					r.p2p.bf16_recv_seq.ptr(),
					rank_idx as i32,
					tp as i32,
					b as i32,
					hip::P2P_DEFAULT_SPIN,
					r.err.ptr(),
					hc.w_down.u8_w.ptr(),
					r.hc_lora.ptr(),
					hc_rank,
					hc_dim,
					r.hc_down_ready.ptr(),
					r.hc_down_produced.ptr(),
					r.hc_down_consumed.ptr(),
					r.hc_lora_done.ptr(),
					r.hc_lora_ack.ptr(),
					hc.w_up.u8_w.ptr(),
					up_sout,
					down_sout,
					up_sin,
					p_sout,
					p_had,
					r.own_out.ptr(),
					r.p2p.bf16_push_seq.ptr(),
					r.p2p.bf16_arrival.ptr(),
					r.p2p.bf16_row_hash.ptr(),
					r.p2p.peer_bf16_scratch[0],
					r.p2p.peer_bf16_flags[0],
					r.p2p.peer_bf16_scratch[1],
					r.p2p.peer_bf16_flags[1],
					p_on,
					r.mixed.ptr(),
					h,
					q_sign,
					q_xq,
					q_xd,
					q_xtot,
					q_xs,
					r.quant_done.ptr(),
				);
				if ret >= 0 {
					return ret != 0;
				}
			}
			if let Some((rank_idx, tp)) = p2p_recv
				&& hc_p2p_shape
			{
				if fused_down {
					// The fused launch's fallback for the shapes it does not cover: the same push,
					// norm/quant/inject and `w_down` launches it replaced.
					if let Some(ps) = &push {
						hip::fk_p2p_push_bf16(
							r.s,
							r.own_out.ptr(),
							ps.out_signs,
							i32::from(ps.do_had_out128),
							r.p2p.bf16_push_seq.ptr(),
							r.p2p.bf16_arrival.ptr(),
							r.p2p.bf16_row_hash.ptr(),
							r.p2p.peer_bf16_scratch[0],
							r.p2p.peer_bf16_flags[0],
							r.p2p.peer_bf16_scratch[1],
							r.p2p.peer_bf16_flags[1],
							h,
							b as i32,
							rank_idx as i32,
							tp as i32,
						);
					}
					hip::fk_hc_norm_quant_inject_p2p_bf16(
						r.s,
						r.h4.ptr(),
						hc.hc_norm.ptr(),
						hc.w_inject.ptr(),
						down_sin,
						r.hc_normed.ptr(),
						r.hc_inj.ptr(),
						r.xq.ptr(),
						r.xd.ptr(),
						std::ptr::null_mut(),
						xs,
						r.own_out.ptr(),
						r.p2p.bf16_scratch.ptr(),
						r.p2p.bf16_flags.ptr(),
						r.p2p.bf16_recv_seq.ptr(),
						rank_idx as i32,
						tp as i32,
						b as i32,
						hip::P2P_DEFAULT_SPIN,
						r.err.ptr(),
					);
				} else {
					debug_assert!(push.is_none(), "deferred push needs the fused HC mix");
					hip::fk_hc_norm_quant_inject_p2p_bf16(
						r.s,
						r.h4.ptr(),
						hc.hc_norm.ptr(),
						hc.w_inject.ptr(),
						down_sin,
						r.hc_normed.ptr(),
						r.hc_inj.ptr(),
						r.xq.ptr(),
						r.xd.ptr(),
						std::ptr::null_mut(),
						xs,
						r.own_out.ptr(),
						r.p2p.bf16_scratch.ptr(),
						r.p2p.bf16_flags.ptr(),
						r.p2p.bf16_recv_seq.ptr(),
						rank_idx as i32,
						tp as i32,
						b as i32,
						hip::P2P_DEFAULT_SPIN,
						r.err.ptr(),
					);
				}
			} else {
				Self::launch_hc_norm_quant_inject(
					r,
					hc,
					down_sin,
					std::ptr::null_mut(),
					xs,
					h,
					b as i32,
					geom.rms_norm_eps,
				);
			}
			if b >= 64 {
				hc.w_down.s_row.plain8_tiled_m64(
					r.s,
					hc.w_down_tiled.ptr(),
					r.xq.ptr(),
					r.xd.ptr(),
					xs,
					0,
					r.hc_lora.ptr(),
					hc_rank as i64,
					hc_dim,
					b as i32,
					hc_rank,
				);
			} else {
				Self::launch_hc_w_down_sdot4(r, hc, xs, hc_rank, hc_dim, b as i32);
			}
			let mut q_on = false;
			if can_fuse_lora {
				let (q_sign, q_xq, q_xd, q_xtot, q_xs) = next_q;
				q_on = hc.w_up.s_row.hc_lora_up_combine(
					r.s,
					hc.w_up.u8_w.ptr(),
					up_sout,
					r.hc_lora.ptr(),
					down_sout,
					up_sin,
					r.hc_normed.ptr(),
					r.mixed.ptr(),
					h,
					hc_rank,
					b as i32,
					q_sign,
					q_xq,
					q_xd,
					q_xtot,
					q_xs,
					r.quant_done.ptr(),
					hip::P2P_DEFAULT_SPIN,
					r.err.ptr(),
				) != 0;
			} else {
				Self::launch_hc_lora_act_quant(r, hc, down_sout, up_sin, xs, hc_rank, b as i32);
				if b >= 64 {
					hc.w_up.s_row.plain8_tiled_m64(
						r.s,
						hc.w_up_tiled.ptr(),
						r.xq.ptr(),
						r.xd.ptr(),
						xs,
						0,
						r.hc_mix_w.ptr(),
						hc_dim as i64,
						hc_rank,
						b as i32,
						hc_dim,
					);
					if hc.w_up.rot_out == 128 {
						hip::fk_had_out128(r.s, r.hc_mix_w.ptr(), up_sout, hc_dim, b as i32, hc_dim);
					}
					hip::fk_hc_mix_combine(r.s, r.hc_mix_w.ptr(), r.hc_normed.ptr(), r.mixed.ptr(), h, b as i32);
				} else {
					Self::launch_hc_up_combine(r, hc, up_sout, xs, h, hc_rank, b as i32);
				}
			}
			q_on
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `hc` must live on `r.dev` and match `h`/`b`.
	#[allow(clippy::too_many_arguments)]
	pub(super) unsafe fn launch_hc_norm_quant_inject(
		r: &RankState, hc: &HcWeights, down_sin: *const u32, xtot: *mut f32, xs: i32, h: i32, b: i32,
		eps: f32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev` match `h` and `b`.
		unsafe {
			hip::fk_hc_norm_quant_inject(
				r.s,
				r.h4.ptr(),
				hc.hc_norm.ptr(),
				hc.w_inject.ptr(),
				down_sin,
				r.hc_normed.ptr(),
				r.hc_inj.ptr(),
				r.xq.ptr(),
				r.xd.ptr(),
				xtot,
				xs,
				h,
				hc.w_down.rot_in as i32,
				b,
				eps,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `hc` must live on `r.dev` and match `hc_rank`/`hc_dim`/`b`.
	pub(super) unsafe fn launch_hc_w_down_sdot4(
		r: &RankState, hc: &HcWeights, xs: i32, hc_rank: i32, hc_dim: i32, b: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev` match `hc_rank`, `hc_dim`, and `b`.
		unsafe {
			hc.w_down.s_row.plain8_sdot4(
				r.s,
				hc.w_down.u8_w.ptr(),
				r.xq.ptr(),
				r.xd.ptr(),
				xs,
				r.hc_lora.ptr(),
				hc_rank,
				hc_dim,
				b,
				hc_rank,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `hc` must live on `r.dev` and match `hc_rank`/`b`.
	pub(super) unsafe fn launch_hc_lora_act_quant(
		r: &RankState, hc: &HcWeights, down_sout: *const u32, up_sin: *const u32, xs: i32, hc_rank: i32,
		b: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev` match `hc_rank` and `b`.
		unsafe {
			hip::fk_hc_lora_act_quant(
				r.s,
				r.hc_lora.ptr(),
				down_sout,
				up_sin,
				r.xq.ptr(),
				r.xd.ptr(),
				r.xtot.ptr(),
				xs,
				hc_rank,
				hc.w_down.rot_out as i32,
				hc.w_up.rot_in as i32,
				b,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `hc` must live on `r.dev` and match `h`/`hc_rank`/`b`.
	pub(super) unsafe fn launch_hc_up_combine(
		r: &RankState, hc: &HcWeights, up_sout: *const u32, xs: i32, h: i32, hc_rank: i32, b: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev` match `h`, `hc_rank`, and `b`.
		unsafe {
			hc.w_up.s_row.hc_up_combine(
				r.s,
				hc.w_up.u8_w.ptr(),
				up_sout,
				r.xq.ptr(),
				r.xd.ptr(),
				xs,
				r.hc_normed.ptr(),
				r.mixed.ptr(),
				h,
				hc_rank,
				b,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `moe` must live on `r.dev` and match the MoE dimensions.
	pub(super) unsafe fn launch_moe_router(
		r: &RankState, moe: &MoeWeights, hidden: i32, n_experts: i32, b: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev`.
		unsafe {
			hip::fk_bf16_gemm(
				r.s,
				moe.router.ptr(),
				r.mixed.ptr(),
				r.router_logits.ptr(),
				n_experts,
				hidden,
				b,
				n_experts,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `moe` must live on `r.dev` and match the MoE dimensions.
	pub(super) unsafe fn launch_moe_route(
		r: &RankState, moe: &MoeWeights, n_experts: i32, top_k: i32, b: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev`.
		unsafe {
			hip::fk_moe_route(
				r.s,
				r.router_logits.ptr(),
				r.moe_tok_idx.ptr(),
				r.moe_exp_ids.ptr(),
				r.moe_weights.ptr(),
				b,
				n_experts,
				top_k,
				moe.expert_offset as i32,
				(moe.expert_offset + moe.n_local_experts) as i32,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `moe` must live on `r.dev` and match the MoE dimensions.
	pub(super) unsafe fn launch_moe_pairs_gu(
		r: &RankState, moe: &MoeWeights, gu_rows: i32, hidden: i32, n_pairs: i32, xs: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev`.
		unsafe {
			hip::fk_moe_pairs(
				r.s,
				moe.gu_streams.ptr(),
				moe.gu_word_off.ptr(),
				moe.gu_is_t6.ptr(),
				moe.gu_srow.ptr(),
				moe.gu_units.ptr(),
				gu_rows,
				hidden,
				n_pairs,
				r.moe_tok_idx.ptr(),
				r.moe_exp_ids.ptr(),
				r.xq.ptr(),
				r.xd.ptr(),
				r.xtot.ptr(),
				xs,
				r.moe_gu_y.ptr(),
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `moe` must live on `r.dev` and match the MoE dimensions.
	pub(super) unsafe fn launch_moe_swiglu_had_quant(
		r: &RankState, moe: &MoeWeights, n_pairs: i32, xs: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev`.
		unsafe {
			hip::fk_moe_swiglu_had_quant(
				r.s,
				r.moe_gu_y.ptr(),
				moe.gu_out_signs.ptr(),
				moe.down_in_signs.ptr(),
				r.moe_exp_ids.ptr(),
				r.xq.ptr(),
				r.xd.ptr(),
				r.xtot.ptr(),
				xs,
				n_pairs,
				moe.inter_local as i32,
				moe.down_rot_in as i32,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `moe` must live on `r.dev` and match the MoE dimensions.
	pub(super) unsafe fn launch_moe_pairs_down(
		r: &RankState, moe: &MoeWeights, hidden: i32, n_pairs: i32, xs: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev`.
		unsafe {
			hip::fk_moe_pairs(
				r.s,
				moe.down_streams.ptr(),
				moe.down_word_off.ptr(),
				moe.down_is_t6.ptr(),
				moe.down_srow.ptr(),
				moe.down_units.ptr(),
				hidden,
				moe.inter_local as i32,
				n_pairs,
				r.moe_pair_idx.ptr(),
				r.moe_exp_ids.ptr(),
				r.xq.ptr(),
				r.xd.ptr(),
				r.xtot.ptr(),
				xs,
				r.moe_dn_y.ptr(),
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `moe` must live on `r.dev` and match the MoE dimensions.
	pub(super) unsafe fn launch_moe_down_unrot_reduce(
		r: &RankState, moe: &MoeWeights, hidden: i32, top_k: i32, b: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev`.
		unsafe {
			hip::fk_moe_down_unrot_reduce(
				r.s,
				r.moe_dn_y.ptr(),
				moe.down_out_signs.ptr(),
				r.moe_exp_ids.ptr(),
				r.moe_weights.ptr(),
				r.own_out.ptr(),
				hidden,
				top_k,
				b,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `sh` must live on `r.dev` and match `hidden`/`b`.
	pub(super) unsafe fn launch_shared_gate_up_p8(
		r: &RankState, sh: &SharedExpertWeights, hidden: i32, xs: i32, b: i32,
	) {
		// SAFETY: caller guarantees device buffers on `r.dev`.
		unsafe {
			hip::fk_shared_gate_up_swiglu_plain8(
				r.s,
				sh.gate_u8.ptr(),
				sh.gate_srow.ptr(),
				sh.up_u8.ptr(),
				sh.up_srow.ptr(),
				sh.gate_proj.ptr(),
				r.mixed.ptr(),
				r.xq.ptr(),
				r.xd.ptr(),
				xs,
				r.sh_act.ptr(),
				r.sh_gsc.ptr(),
				sh.inter_local as i32,
				hidden,
				b,
			);
		}
	}

	/// # Safety
	/// All buffers referenced on `r` and `sh` must live on `r.dev` and match `hidden`/`b`.
	pub(super) unsafe fn launch_shared_down_add_p8(
		r: &RankState, sh: &SharedExpertWeights, hidden: i32, b: i32, push_tp: i32, rank_idx: i32,
	) {
		let (push_seq, arrival, row_hash, p0_s, p0_f, p1_s, p1_f) = if push_tp > 1 {
			(
				r.p2p.bf16_push_seq.ptr(),
				r.p2p.bf16_arrival.ptr(),
				r.p2p.bf16_row_hash.ptr(),
				r.p2p.peer_bf16_scratch[0],
				r.p2p.peer_bf16_flags[0],
				r.p2p.peer_bf16_scratch[1],
				r.p2p.peer_bf16_flags[1],
			)
		} else {
			(
				std::ptr::null_mut(),
				std::ptr::null_mut(),
				std::ptr::null_mut(),
				std::ptr::null_mut(),
				std::ptr::null_mut(),
				std::ptr::null_mut(),
				std::ptr::null_mut(),
			)
		};
		// SAFETY: caller guarantees device buffers on `r.dev` (and peers when `push_tp > 1`).
		unsafe {
			hip::fk_shared_down_add_plain8(
				r.s,
				sh.down_u8.ptr(),
				sh.down_srow.ptr(),
				r.sh_act.ptr(),
				r.sh_gsc.ptr(),
				r.own_out.ptr(),
				hidden,
				sh.inter_local as i32,
				b,
				i32::from(sh.down_rot_in_128),
				push_tp,
				rank_idx,
				push_seq,
				arrival,
				row_hash,
				p0_s,
				p0_f,
				p1_s,
				p1_f,
			);
		}
	}

	pub(super) fn dump_buf(r: &RankState, buf: &DevBuf<f32>, len: usize) -> Vec<f32> {
		hip::set_device(r.dev);
		let mut v = vec![0.0f32; len];
		unsafe { buf.download(&mut v, r.s) };
		hip::sync(r.s);
		v
	}

	#[cfg(test)]
	pub fn qsa_sel_debug(&self, l: usize, row: usize) -> (Vec<i32>, i32) {
		let AttnKind::Qsa { budget, idx_group, .. } = self.geom.attn else {
			panic!("qsa_sel_debug called on non-QSA model");
		};
		let idx_ngroups = budget / idx_group;
		let slot = (0..l).filter(|&i| self.geom.is_full_attn(i)).count();
		let r = &self.ranks[0];
		hip::set_device(r.dev);
		let mut sel = vec![0i32; MAX_BATCH * idx_ngroups];
		let mut n = vec![0i32; MAX_BATCH];
		// SAFETY: idx_sel and idx_sel_n are sized for MAX_BATCH * idx_ngroups and MAX_BATCH on r.dev.
		unsafe {
			r.idx_sel[slot].download(&mut sel, r.s);
			r.idx_sel_n[slot].download(&mut n, r.s);
		}
		hip::sync(r.s);
		let start = row * idx_ngroups;
		(sel[start..start + idx_ngroups].to_vec(), n[row])
	}

	#[cfg(test)]
	pub fn qsa_idx_kc_debug(&self, l: usize, n_groups: usize) -> Vec<u16> {
		let AttnKind::Qsa { idx_dim, .. } = self.geom.attn else {
			panic!("qsa_idx_kc_debug called on non-QSA model");
		};
		let slot = (0..l).filter(|&i| self.geom.is_full_attn(i)).count();
		let r = &self.ranks[0];
		hip::set_device(r.dev);
		let mut v = vec![0u16; n_groups * idx_dim];
		unsafe { r.idx_kc[slot].download(&mut v, r.s) };
		hip::sync(r.s);
		v
	}

	/// Rows of a `b`-token chunk whose taps belong in the drafter's sliding context window,
	/// as `(row_offset, row_count)` relative to the chunk. `None` when the chunk lies entirely
	/// before the window (or no prompt is in flight, in which case every row counts).
	pub(super) fn tap_window(&self, slot: usize, b: usize) -> Option<(usize, usize)> {
		let Some(p) = self.prompt_len else {
			return Some((0, b));
		};
		let pos = self.slot_pos[slot];
		let end = pos + b;
		let start = p.saturating_sub(DF2_WINDOW);
		if end <= start {
			return None;
		}
		let row_off = start.saturating_sub(pos);
		Some((row_off, end - start.max(pos)))
	}

	/// Store the taps captured by the previous committed forward into the drafter's context
	/// rings, in `DF2_XS`-row slices. Called at the start of the next forward so the store
	/// lands after the caller has had its chance to stream tokens.
	pub(super) fn flush_pending_taps(&mut self) {
		let Some((slot, row_off, rows, pos0)) = self.pending_taps.take() else {
			return;
		};
		let Some(dr) = self.drafter.as_mut() else {
			return;
		};
		let hidden = self.geom.hidden;
		let mut done = 0;
		while done < rows {
			let n = (rows - done).min(DF2_XS);
			let need_sync = done > 0;
			for (ri, r) in self.ranks.iter().enumerate() {
				// SAFETY: `tap_buf` holds `5 * MAX_BATCH * hidden` floats on each rank; the
				// window rows were captured by the previous forward on `r.s`.
				let base = unsafe { r.tap_buf.ptr().add((row_off + done) * hidden) };
				dr.store_context_rank(ri, base, MAX_BATCH, n, pos0 + done, slot, need_sync);
			}
			done += n;
		}
	}

	fn prefill_chunks(
		&mut self, slot: usize, tokens: &[u32], score_last: bool, sample_k: SampleTopK,
	) -> Result<Vec<u32>, String> {
		if tokens.is_empty() {
			return Err("prefill requires at least 1 token".into());
		}
		let n_chunks = tokens.len().div_ceil(MAX_BATCH);
		let mut last_am = Vec::new();
		for (ci, chunk) in tokens.chunks(MAX_BATCH).enumerate() {
			let head =
				if score_last && ci + 1 == n_chunks { HeadMode::LastRow { sample_k } } else { HeadMode::None };
			let (am, _) = self.forward_chunk_slot(slot, chunk, head, None)?;
			if score_last && ci + 1 == n_chunks {
				last_am = am;
			}
		}
		if score_last && slot == 0 {
			self.prompt_len = None;
		}
		Ok(last_am)
	}

	pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, String> {
		self.prompt_len = Some(tokens.len());
		let am = self.prefill_chunks(0, tokens, true, SampleTopK::None)?;
		am.last().copied().ok_or_else(|| "empty argmax from final prefill chunk".into())
	}

	pub fn score(&mut self, tokens: &[u32]) -> Result<(f64, usize), String> {
		if tokens.len() < 2 {
			return Err("score requires at least 2 tokens".into());
		}
		self.reset();
		self.prompt_len = Some(tokens.len());
		let vocab = self.geom.vocab;
		let mut total_nll = 0.0f64;
		let mut count = 0usize;
		let mut off = 0usize;
		while off < tokens.len() {
			let end = (off + MAX_BATCH).min(tokens.len());
			let (_, logits) = self.forward_chunk(&tokens[off..end], true, None)?;
			for t in 0..(end - off) {
				let global_t = off + t;
				if global_t + 1 >= tokens.len() {
					break;
				}
				let row = &logits[t * vocab..(t + 1) * vocab];
				let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
				let sum_exp: f64 = row.iter().map(|&v| ((v - max_l) as f64).exp()).sum();
				let target = tokens[global_t + 1] as usize;
				let lp = (row[target] - max_l) as f64 - sum_exp.ln();
				total_nll -= lp;
				count += 1;
			}
			off = end;
		}
		Ok((total_nll / count as f64, count))
	}

	/// B=1 decode step with in-kernel state commit: no verify snapshots, no rollback pass.
	fn decode_one(&mut self, token: u32, sample_k: SampleTopK) -> Result<u32, String> {
		let (am, _) = self.forward_chunk_with_head(&[token], HeadMode::LastRow { sample_k }, None)?;
		am.first().copied().ok_or_else(|| "decode step scored no rows".to_string())
	}

	/// Batched decode: one row per slot, committed in-kernel, returning the argmax per row.
	fn decode_rows(&mut self, rows: &[Row], sample_k: SampleTopK) -> Result<Vec<u32>, String> {
		let (am, _) = self.forward_rows(
			rows,
			HeadMode::AllRows { want_logits: false, sample_k },
			true,
			false,
			None,
		)?;
		for r in rows {
			self.slot_pos[r.slot] += 1;
		}
		Ok(am)
	}

	/// Sample one token for `row` from the per-rank top-K candidates downloaded with the last
	/// scored forward (or a single-row GPU reduction when the last forward ran without
	/// pre-batched sampling). Returns `None` without advancing `rng` when `top_k > 256` or when
	/// `top_k == 0` with neither `top_p` nor `min_p` bounded by top-256.
	pub fn sample_row_gpu(&self, row: usize, params: &SampleParams, rng: &mut Rng) -> Option<u32> {
		assert!(
			row < self.last_scored_rows,
			"sample_row_gpu({row}) out of bounds (last_scored_rows={})",
			self.last_scored_rows
		);
		if params.top_k > SAMPLE_K_MAX {
			return None;
		}
		let k_req = if params.top_k > 0 {
			params.top_k.min(self.geom.vocab)
		} else {
			SAMPLE_K_MAX.min(self.geom.vocab)
		};
		if k_req == 0 {
			return None;
		}

		let mut merged: Vec<(u32, f32)> = Vec::with_capacity(self.ranks.len() * k_req);
		let mut shard_stats: Vec<(f64, f64)> = Vec::with_capacity(self.ranks.len());

		let cache_ready = self.sample_cache.len() == self.ranks.len()
			&& self.sample_cache.iter().zip(&self.ranks).all(|(c, r)| {
				c.k_shard >= k_req.min(r.w.vocab_n)
					&& (row + 1) * c.k_shard <= c.ids.len()
					&& (row + 1) * 2 <= c.stats.len()
			});

		if cache_ready {
			for c in &self.sample_cache {
				let k = c.k_shard;
				for j in 0..k {
					let id = c.ids[row * k + j];
					if id >= 0 && (id as usize) < self.geom.vocab {
						merged.push((id as u32, c.vals[row * k + j]));
					}
				}
				shard_stats.push((c.stats[2 * row] as f64, c.stats[2 * row + 1] as f64));
			}
		} else {
			for r in &self.ranks {
				let k_shard = k_req.min(r.w.vocab_n);
				hip::set_device(r.dev);
				// SAFETY: `row < self.last_scored_rows <= MAX_BATCH` and `r.logits` holds
				// `MAX_BATCH * r.w.vocab_n` floats; all `sample_*` buffers live on `r.dev`.
				unsafe {
					let row_ptr = r.logits.ptr().add(row * r.w.vocab_n);
					hip::fk_sample_topk_shard(
						r.s,
						row_ptr,
						r.w.vocab_n as i32,
						r.w.vocab0 as i32,
						k_shard as i32,
						r.sample_part_i.ptr(),
						r.sample_part_v.ptr(),
						r.sample_part_stats.ptr(),
						r.sample_out_i.ptr(),
						r.sample_out_v.ptr(),
						r.sample_out_stats.ptr(),
						1,
					);
				}
			}
			for r in &self.ranks {
				let k_shard = k_req.min(r.w.vocab_n);
				hip::set_device(r.dev);
				let mut ids = vec![0i32; k_shard];
				let mut vals = vec![0.0f32; k_shard];
				let mut stats = [0.0f32; 2];
				// SAFETY: host buffers remain live and unaccessed until `hip::sync(r.s)` below.
				unsafe {
					r.sample_out_i.download(&mut ids, r.s);
					r.sample_out_v.download(&mut vals, r.s);
					r.sample_out_stats.download(&mut stats, r.s);
				}
				hip::sync(r.s);
				shard_stats.push((stats[0] as f64, stats[1] as f64));
				for (&id, &v) in ids.iter().zip(&vals) {
					if id >= 0 && (id as usize) < self.geom.vocab {
						merged.push((id as u32, v));
					}
				}
			}
		}

		merged.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
		merged.truncate(k_req);

		let mut global_max = f64::NEG_INFINITY;
		for &(m, _) in &shard_stats {
			if m > global_max {
				global_max = m;
			}
		}
		let mut global_sum_exp = 0.0f64;
		if global_max.is_finite() {
			for &(m, l) in &shard_stats {
				if m.is_finite() {
					global_sum_exp += l * (m - global_max).exp();
				}
			}
		}

		sample_from_top_candidates(&merged, global_max, global_sum_exp, params, rng)
	}
}

impl ServeBackend for QwenEngine {
	fn reset(&mut self, slot: usize) {
		self.reset_slot_state(slot);
	}

	fn snapshot_bytes(&self) -> usize {
		self.snap.bytes_per_snapshot
	}

	fn snapshot_budget(&self) -> usize {
		self.snap.budget_bytes
	}

	fn pinned_tokens(&self) -> usize {
		self.pinned_kv_tokens()
	}

	fn snapshot_free_tokens(&self, id: usize) -> usize {
		QwenEngine::snapshot_free_tokens(self, id)
	}

	fn snapshot_shares(&self, id: usize) -> bool {
		QwenEngine::snapshot_shares(self, id)
	}

	fn snapshot(&mut self, slot: usize, pos: usize) -> Option<usize> {
		self.snapshot_slot(slot, pos)
	}

	fn restore(&mut self, slot: usize, id: usize) -> bool {
		self.restore_snapshot(slot, id)
	}

	fn drop_snapshot(&mut self, id: usize) {
		self.release_snapshot(id);
	}

	fn prefill_len(&mut self, prompt_len: usize) {
		self.prompt_len = Some(prompt_len);
	}

	fn step(&mut self, groups: &[(usize, &[u32], StepMode)]) -> Result<Vec<RowOut>, Error> {
		if groups.is_empty() {
			return Ok(Vec::new());
		}
		let mode = groups[0].2;
		if groups.len() > 1 && !matches!(mode, StepMode::DecodeOne(_) | StepMode::VerifyAll(_)) {
			return Err(Error::Device(format!(
				"batched step supports DecodeOne and VerifyAll only, got {mode:?}"
			)));
		}
		match mode {
			StepMode::PrefillOnly => {
				assert_eq!(groups.len(), 1, "PrefillOnly runs one slot at a time");
				let (slot, tokens, _) = groups[0];
				assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
				self.prefill_chunks(slot, tokens, false, SampleTopK::None).map_err(Error::Device)?;
				Ok(Vec::new())
			}
			StepMode::PrefillLast(sample_k) => {
				assert_eq!(groups.len(), 1, "PrefillLast runs one slot at a time");
				let (slot, tokens, _) = groups[0];
				assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
				Ok(
					self
						.prefill_chunks(slot, tokens, true, sample_k)
						.map_err(Error::Device)?
						.into_iter()
						.map(|token| RowOut { token })
						.collect(),
				)
			}
			StepMode::VerifyAll(sample_k) => {
				let mut verifies: Vec<(usize, &[u32])> = Vec::with_capacity(groups.len());
				let mut total = 0usize;
				for &(slot, tokens, _) in groups {
					assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
					total += tokens.len();
					verifies.push((slot, tokens));
				}
				if total > MAX_VERIFY_ROWS {
					return Err(Error::Device(format!(
						"verify step has {total} rows across {} slots (max {MAX_VERIFY_ROWS})",
						groups.len()
					)));
				}
				let am = self.run_verify(&verifies, sample_k).map_err(Error::Device)?;
				Ok(am.into_iter().map(|token| RowOut { token }).collect())
			}
			StepMode::DecodeOne(sample_k) => {
				let (slot, tokens, _) = groups[0];
				if groups.len() == 1 && tokens.len() == 1 {
					assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
					let token = if slot == 0 {
						self.decode_one(tokens[0], sample_k).map_err(Error::Device)?
					} else {
						self
							.decode_rows(&[Row { token: tokens[0], slot, pos: self.slot_pos[slot] }], sample_k)
							.map_err(Error::Device)?[0]
					};
					return Ok(vec![RowOut { token }]);
				}
				let mut rows = Vec::with_capacity(groups.len());
				let mut total = 0usize;
				for &(slot, tokens, _) in groups {
					assert!(slot < self.n_slots, "slot {slot} out of range for {} slots", self.n_slots);
					if tokens.len() != 1 {
						return Err(Error::Device(format!(
							"DecodeOne row for slot {slot} has {} tokens (expected 1)",
							tokens.len()
						)));
					}
					rows.push(Row { token: tokens[0], slot, pos: self.slot_pos[slot] });
					total += 1;
				}
				let am = self.decode_rows(&rows, sample_k).map_err(Error::Device)?;
				assert_eq!(am.len(), total, "decode scored {} rows for {total} groups", am.len());
				Ok(am.into_iter().map(|token| RowOut { token }).collect())
			}
		}
	}

	fn draft(&mut self, lasts: &[(usize, u32)], n: usize) -> Result<Vec<Vec<u32>>, Error> {
		// One batched DFlash2 pass across all slots with a per-row slot map; the per-slot
		// top-16 seam (launch_rank_top16_and_select) picks each slot's drafts.
		Ok(self.draft_tokens_slots(lasts.to_vec().as_slice(), n))
	}

	fn accept(&mut self, slot: usize, n: usize) {
		self.accept_verify(slot, n);
	}

	fn logits(&self, row: usize) -> Vec<f32> {
		self.row_logits(row)
	}

	fn sample_row(&self, row: usize, params: &SampleParams, rng: &mut Rng) -> Option<u32> {
		self.sample_row_gpu(row, params, rng)
	}
}

#[cfg(test)]
mod kv_pool_tests {
	use super::*;

	#[test]
	fn pinned_pages_shared_with_a_slot_are_not_charged_twice() {
		// Two slots and a 32-token context: pages_per_slot 3, pages_total 6.
		let mut kv = KvPool::new(2, 32);
		kv.prepare(0, 17).unwrap();
		let pinned = kv.pin_pages(0, 1);
		assert_eq!(pinned, vec![0]);
		// Slot 0 still holds the pinned page, so its cached tokens already account for it.
		assert_eq!(kv.pinned_only_pages(), 0);

		// The snapshot's page outlives the slot that produced it: only the pin holds it now.
		kv.reset_slot(0);
		assert_eq!(kv.pinned_only_pages(), 1);
		assert!(!kv.free.contains(&0), "a pinned-only page must stay out of the free list");

		// Restoring the snapshot into another slot shares the page with that slot again.
		assert!(kv.restore_slot(1, &pinned, true).is_some());
		assert_eq!(kv.pinned_only_pages(), 0);

		// Dropping the restored slot and then the snapshot returns the page once.
		kv.reset_slot(1);
		assert_eq!(kv.pinned_only_pages(), 1);
		kv.unpin(&pinned);
		assert_eq!(kv.pinned_only_pages(), 0);
		assert!(kv.free.contains(&0), "the unpinned page returns to the free list");
	}

	#[test]
	fn pages_pinned_by_two_snapshots_stay_monopolised_until_the_last_pin() {
		let mut kv = KvPool::new(2, 32);
		kv.prepare(0, 16).unwrap();
		let first = kv.pin_pages(0, 1);
		let second = kv.pin_pages(0, 1);
		assert_eq!(first, second);
		kv.reset_slot(0);
		assert_eq!(kv.pinned_only_pages(), 1, "one page, not one charge per snapshot");
		assert_eq!(kv.pages_freed_by_one_unpin(&first), 0);
		assert!(kv.pages_share_pins(&first));
		assert!(kv.pages_share_pins(&second));
		kv.unpin(&first);
		assert_eq!(kv.pinned_only_pages(), 1);
		assert_eq!(kv.pages_freed_by_one_unpin(&second), 1);
		assert!(!kv.pages_share_pins(&second));
		kv.unpin(&second);
		assert_eq!(kv.pinned_only_pages(), 0);
	}

	#[test]
	fn restore_slot_reuses_slots_own_unpinned_page_when_free_list_is_empty() {
		// Two slots and a 32-token context: pages_total = 6.
		let mut kv = KvPool::new(2, 32);
		kv.prepare(0, 48).unwrap(); // 3 pages held by slot 0
		let pinned = kv.pin_pages(0, 1);
		kv.prepare(1, 48).unwrap(); // 3 pages held by slot 1 -> free list is now empty
		assert!(kv.free.is_empty());
		assert!(kv.slot_would_free_a_page(0));

		// Restoring a partial-tail snapshot into slot 0 releases slot 0's unpinned page first,
		// supplying the tail page without failing.
		let tail = kv.restore_slot(0, &pinned, true);
		assert!(tail.is_some());
		assert_eq!(kv.slot_pages[0].len(), 2);
	}

	#[test]
	fn kv_pool_covers_rows_stranded_by_rejected_drafts() {
		let mut kv = KvPool::new(4, 256);
		for slot in 0..3 {
			assert!(kv.prepare(slot, 17).unwrap().is_some());
		}
		assert!(kv.prepare(3, 225).unwrap().is_some());
	}
}

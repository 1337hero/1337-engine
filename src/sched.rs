//! The driver: owns the engine, multiplexes requests onto sequence slots, runs the
//! draft → verify → accept loop, and streams text back. All GPU work happens on this thread.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::time::Instant;

use crate::sampler::{Rng, SampleParams, TokenLogprob, sample, token_logprob};
use crate::tokenizer::{TokenKind, Tokenizer};

const BMAX: usize = 64;

/// Argmax token produced for one forward row.
#[derive(Clone, Copy, Debug)]
pub struct RowOut {
	pub token: u32,
}

/// Device top-K sampling width computed alongside argmax.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SampleTopK {
	/// Greedy (`T == 0` / `top_k == 1`), logprobs, or `top_k > 256` (full-logit host fallback).
	#[default]
	None,
	/// Bounded `1 < top_k <= 32` (`2 KB/rank` DtoH, 4-pass shard merge).
	Top32,
	/// `top_k > 32` or `top_k == 0` (`top_p` / `min_p` bounded inside top-256).
	Top256,
}

impl SampleTopK {
	pub fn for_job(sampling: &SampleParams, logprobs: Option<usize>) -> Self {
		if sampling.greedy() || logprobs.is_some() || sampling.top_k > 256 {
			Self::None
		} else if sampling.top_k > 0 && sampling.top_k <= 32 {
			Self::Top32
		} else {
			Self::Top256
		}
	}

	pub fn k_req(self) -> usize {
		match self {
			Self::None => 0,
			Self::Top32 => 32,
			Self::Top256 => 256,
		}
	}
}

/// What `ServeBackend::step` should commit and score for a token group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepMode {
	/// Commit recurrent/KV state and skip final norm, `lm_head`, and argmax.
	PrefillOnly,
	/// Commit recurrent/KV state and score only the last token into logit row 0.
	PrefillLast(SampleTopK),
	/// Speculative verify without committing state; score every token into rows `0..tokens.len()`.
	VerifyAll(SampleTopK),
	/// Single-row decode that commits state in-kernel: no verify snapshots, no rollback pass.
	DecodeOne(SampleTopK),
}

/// Inference engine interface consumed by [`Driver`].
///
/// `step`/`draft` return `Error::Device` when the device refuses a launch or sync. The driver
/// then fails every active job with that error, rejects queued jobs as `Stopped`, and returns;
/// later requests find the job channel disconnected and get 503.
pub trait ServeBackend {
	fn reset(&mut self, slot: usize);
	fn step(&mut self, groups: &[(usize, &[u32], StepMode)]) -> Result<Vec<RowOut>, Error>;
	fn draft(&mut self, lasts: &[(usize, u32)], n: usize) -> Result<Vec<Vec<u32>>, Error>;
	fn accept(&mut self, slot: usize, n: usize);
	/// Announce the total token count of the prompt being prefilled so the backend can skip
	/// drafter context work for tokens outside its sliding window. The driver passes the same
	/// value before every prefill step of a job.
	fn prefill_len(&mut self, _prompt_len: usize) {}
	fn logits(&self, row: usize) -> Vec<f32>;

	/// Sample one token directly from `row`'s device logits without downloading the full
	/// vocabulary. Returns `None` without consuming `rng` to fall back to `logits(row)`.
	fn sample_row(&self, _row: usize, _params: &SampleParams, _rng: &mut Rng) -> Option<u32> {
		None
	}

	/// Bytes one snapshot reserves in the backend's snapshot pool; 0 disables snapshots.
	fn snapshot_bytes(&self) -> usize {
		0
	}

	/// Total bytes the snapshot pool may hold across every snapshot.
	fn snapshot_budget(&self) -> usize {
		0
	}

	/// KV tokens snapshots monopolise: pages they pin that no live slot's page list also covers,
	/// so a slot's own cached tokens do not already account for them.
	fn pinned_tokens(&self) -> usize {
		0
	}

	/// KV tokens dropping pool entry `id` would return right now. Zero when a live slot still
	/// holds every page that entry pins or another entry pins them too: losing such a snapshot
	/// costs a re-prefill and frees nothing.
	fn snapshot_free_tokens(&self, _id: usize) -> usize {
		0
	}

	/// Whether pool entry `id` shares a pinned-only page with another snapshot, so dropping it
	/// alone frees nothing yet but helps release a shared pinned group.
	fn snapshot_shares(&self, _id: usize) -> bool {
		false
	}

	/// Capture `slot`'s decode state into a free pool entry and return its id.
	///
	/// `pos` is the committed prefix length the scheduler expects the slot to hold; the backend
	/// asserts it matches its own position before recording the snapshot. Entry ids are valid
	/// only until the backend's next full reset.
	fn snapshot(&mut self, _slot: usize, _pos: usize) -> Option<usize> {
		None
	}

	/// Restore `slot` from pool entry `id`. Returns `false`, leaving the slot untouched, when the
	/// backend cannot materialise the snapshot or `id` is stale (for example after a full reset).
	fn restore(&mut self, _slot: usize, _id: usize) -> bool {
		false
	}

	/// Release pool entry `id` and the resources it pinned. A stale `id` is a no-op.
	fn drop_snapshot(&mut self, _id: usize) {}
}

#[derive(Default, Clone, Copy)]
pub struct StepTiming {
	pub steps: u64,
	pub rows: u64,
	pub draft_s: f64,
	pub verify_s: f64,
}

impl StepTiming {
	pub fn add(&mut self, rows: usize, draft_s: f64, verify_s: f64) {
		self.steps += 1;
		self.rows += rows as u64;
		self.draft_s += draft_s;
		self.verify_s += verify_s;
	}

	pub fn report(&self, drafted: usize, accepted: usize, tokens: usize, decode_s: f64) {
		let s = self.steps.max(1) as f64;
		eprintln!(
			"[step] {:.0} steps  rows/step {:.2}  draft {:.0} us/step  verify {:.0} us/step  \
             accept {:.2}/{:.2} ({:.1}%)  tok/step {:.2}  {} tok in {:.0} ms = {:.1} tok/s",
			s,
			self.rows as f64 / s,
			self.draft_s * 1e6 / s,
			self.verify_s * 1e6 / s,
			accepted as f64 / s,
			drafted as f64 / s,
			100.0 * accepted as f64 / drafted.max(1) as f64,
			(accepted + self.steps as usize) as f64 / s,
			tokens,
			decode_s * 1e3,
			tokens as f64 / decode_s.max(1e-9),
		);
	}
}

pub struct Job {
	pub prompt: Vec<u32>,
	pub max_tokens: usize,
	pub sampling: SampleParams,
	pub stop: Vec<String>,
	/// Report every generated token's log-probability with this many alternatives.
	pub logprobs: Option<usize>,
	pub tx: Sender<Event>,
}

/// Raised by a request's HTTP side once nobody is waiting for the answer. The driver checks it
/// before every engine step.
#[derive(Clone, Debug, Default)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
	pub fn cancel(&self) {
		self.0.store(true, Ordering::Relaxed);
	}

	fn is_cancelled(&self) -> bool {
		self.0.load(Ordering::Relaxed)
	}
}

/// A job waiting for a slot, holding its place in the bounded queue.
pub struct Queued {
	job: Job,
	cancel: CancelFlag,
	place: QueuePlace,
}

/// One taken place in the queue, given back on drop so that every way out of it counts.
struct QueuePlace(Arc<AtomicUsize>);

impl Drop for QueuePlace {
	fn drop(&mut self) {
		self.0.fetch_sub(1, Ordering::Relaxed);
	}
}

/// Submitting side of the job queue.
pub struct JobSender {
	tx: Sender<Queued>,
	waiting: Arc<AtomicUsize>,
	capacity: usize,
}

/// A queue holding at most `capacity` jobs that have not reached a slot yet.
pub fn job_queue(capacity: usize) -> (JobSender, Receiver<Queued>) {
	let (tx, rx) = channel();
	(JobSender { tx, waiting: Arc::default(), capacity }, rx)
}

impl JobSender {
	/// Queue `job` and return the flag that cancels it.
	///
	/// # Errors
	///
	/// `QueueFull` when every place is taken, `Stopped` when the driver is gone.
	pub fn send(&self, job: Job) -> Result<CancelFlag, Error> {
		// Claim the place first: a failed send drops it again.
		let taken = self.waiting.fetch_add(1, Ordering::Relaxed);
		let place = QueuePlace(self.waiting.clone());
		if taken >= self.capacity {
			return Err(Error::QueueFull);
		}
		let cancel = CancelFlag::default();
		self.tx.send(Queued { job, cancel: cancel.clone(), place }).map_err(|_| Error::Stopped)?;
		Ok(cancel)
	}
}

pub enum Event {
	Text(String),
	/// A single added/protocol token emitted by the model. Carries both its vocab ID
	/// and decoded text so parsers can match genuine delimiters by ID while raw
	/// completion endpoints can emit `text` verbatim.
	Special {
		id: u32,
		text: String,
	},
	/// Tokens behind text that is being sent, in generation order. Sent only when the job asked
	/// for log-probabilities, always before the `Text`/`Special` that carries those tokens' first bytes.
	Logprobs(Vec<TokenLogprob>),
	Done(Done),
	Error(Error),
}

pub struct Done {
	pub finish_reason: &'static str,
	pub prompt_tokens: usize,
	pub cached_tokens: usize,
	pub completion_tokens: usize,
	pub prefill_s: f64,
	pub decode_s: f64,
	pub drafted: usize,
	pub accepted: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
	Invalid { param: Option<&'static str>, message: String },
	Unsupported { param: &'static str, message: String },
	PromptTooLong { got: usize, max: usize },
	BodyTooLarge { got: u64, max: u64 },
	Device(String),
	AtCapacity,
	QueueFull,
	Stopped,
}

impl Error {
	pub fn status(&self) -> u16 {
		match self {
			Error::Invalid { .. } | Error::Unsupported { .. } | Error::PromptTooLong { .. } => 400,
			Error::BodyTooLarge { .. } => 413,
			Error::QueueFull => 429,
			Error::Device(_) => 500,
			Error::AtCapacity | Error::Stopped => 503,
		}
	}
}

impl std::fmt::Display for Error {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self {
			Error::Invalid { message, .. } | Error::Unsupported { message, .. } | Error::Device(message) => {
				f.write_str(message)
			}
			Error::PromptTooLong { got, max } => {
				write!(f, "prompt is {got} tokens, longer than the model's {max}")
			}
			Error::BodyTooLarge { got, max } => {
				write!(f, "request body is {got} bytes, larger than the {max} byte limit")
			}
			Error::AtCapacity => f.write_str("engine is at capacity"),
			Error::QueueFull => f.write_str("request queue is full"),
			Error::Stopped => f.write_str("engine stopped"),
		}
	}
}

impl std::error::Error for Error {}

impl From<String> for Error {
	fn from(message: String) -> Self {
		Error::Invalid { param: None, message }
	}
}

#[derive(Clone, Copy, Debug)]
struct SpecialSpan {
	start: usize,
	end: usize,
	id: u32,
}

struct Active {
	job: Job,
	cancel: CancelFlag,
	/// Prompt tokens already in the engine.
	fed: usize,
	cached_tokens: usize,
	/// Sampled but not yet run through the trunk.
	last: Option<u32>,
	n_gen: usize,
	rng: Rng,
	/// Bytes decoded but not yet sent (incomplete UTF-8, or held back for stop matching).
	pending: Vec<u8>,
	text: String,
	sent: usize,
	/// Special-token byte spans in `text` not yet emitted, in strictly ascending offset order.
	held_specials: VecDeque<SpecialSpan>,
	/// Log-probabilities not yet sent, each with the offset in `text` where its token starts:
	/// a token is reported once its text starts going out, so a stop string can still drop it.
	held_logprobs: Vec<(usize, TokenLogprob)>,
	t0: Instant,
	t_first: Option<Instant>,
	drafted: usize,
	accepted: usize,
	timing: StepTiming,
}

#[derive(Default)]
struct Slot {
	/// Tokens whose effects are in the engine state for this slot.
	cached: Vec<u32>,
	active: Option<Active>,
}

impl Slot {
	/// Tokens promised to this slot: what its state holds plus the still-unfed prompt while it
	/// is prefilling.
	fn reserved(&self) -> usize {
		let unfed = match &self.active {
			Some(a) if a.last.is_none() => a.job.prompt.len() - a.fed,
			_ => 0,
		};
		self.cached.len() + unfed
	}
}

/// A slot snapshot held in the engine's pool, with the prefix it restores and its LRU stamp.
struct Snapshot {
	/// Backend pool entry.
	id: usize,
	/// Cached prefix the snapshot restores.
	tokens: Vec<u32>,
	/// Bytes the backend charges for it.
	bytes: usize,
	/// Last-use stamp; the lowest is evicted first.
	used: u64,
}

/// Prefill rows per step while another slot is decoding.
const SHARED_CHUNK: usize = 256;

pub struct Config {
	pub draft_n: usize,
	pub ctx: usize,
	/// Prefill rows per engine step.
	pub chunk: usize,
}

/// Live per-slot status published by [`Driver`] for `/slots`.
pub struct SlotStates {
	processing: Vec<AtomicBool>,
	ctx: usize,
}

impl SlotStates {
	pub fn new(n_slots: usize, ctx: usize) -> Self {
		Self { processing: (0..n_slots).map(|_| AtomicBool::new(false)).collect(), ctx }
	}

	pub fn len(&self) -> usize {
		self.processing.len()
	}

	pub fn ctx(&self) -> usize {
		self.ctx
	}

	pub fn is_processing(&self, slot: usize) -> bool {
		self.processing.get(slot).is_some_and(|f| f.load(Ordering::Relaxed))
	}

	fn set_processing(&self, slot: usize, active: bool) {
		if let Some(f) = self.processing.get(slot) {
			f.store(active, Ordering::Relaxed);
		}
	}
}

pub struct Driver<E: ServeBackend> {
	eng: E,
	tok: Tokenizer,
	slots: Vec<Slot>,
	slot_states: Arc<SlotStates>,
	/// Snapshots of finished slots, least recently used first to go.
	snaps: Vec<Snapshot>,
	snap_clock: u64,
	cfg: Config,
	stop_ids: Vec<u32>,
	prefill_turn: bool,
}

impl<E: ServeBackend> Driver<E> {
	pub fn new(eng: E, tok: Tokenizer, n_slots: usize, cfg: Config) -> Self {
		let stop_ids = vec![tok.eos, tok.bos];
		let slot_states = Arc::new(SlotStates::new(n_slots, cfg.ctx));
		Self {
			eng,
			tok,
			slots: (0..n_slots).map(|_| Slot::default()).collect(),
			slot_states,
			snaps: Vec::new(),
			snap_clock: 0,
			cfg,
			stop_ids,
			prefill_turn: false,
		}
	}

	pub fn slot_states(&self) -> Arc<SlotStates> {
		Arc::clone(&self.slot_states)
	}

	pub fn run(mut self, rx: Receiver<Queued>) {
		let mut queue: VecDeque<Queued> = VecDeque::new();
		loop {
			if queue.is_empty() && self.slots.iter().all(|s| s.active.is_none()) {
				match rx.recv() {
					Ok(j) => queue.push_back(j),
					Err(_) => return,
				}
			}
			loop {
				match rx.try_recv() {
					Ok(j) => queue.push_back(j),
					Err(TryRecvError::Empty) => break,
					Err(TryRecvError::Disconnected) => return,
				}
			}
			queue.retain(|q| !q.cancel.is_cancelled());
			self.stop_cancelled();
			self.admit_waiting(&mut queue);
			if let Err(err) = self.tick() {
				for Queued { job, .. } in queue {
					let _ = job.tx.send(Event::Error(Error::Stopped));
				}
				self.fail_stop(err);
				return;
			}
		}
	}

	/// The device failed mid-step: every active job gets the fault, and the driver stops.
	/// Later requests find the job channel disconnected and get 503.
	fn fail_stop(&mut self, err: Error) {
		for (i, slot) in self.slots.iter_mut().enumerate() {
			if let Some(a) = slot.active.take() {
				self.slot_states.set_processing(i, false);
				let _ = a.job.tx.send(Event::Error(err.clone()));
			}
		}
	}

	/// End every active request whose client is gone.
	fn stop_cancelled(&mut self) {
		for i in 0..self.slots.len() {
			if self.slots[i].active.as_ref().is_some_and(|a| a.cancel.is_cancelled()) {
				self.finish(i, "abort");
			}
		}
	}

	/// Admit queued jobs in arrival order while slots are idle. A job short of KV room blocks the
	/// ones behind it, so a stream of small prompts cannot starve a large one.
	fn admit_waiting(&mut self, queue: &mut VecDeque<Queued>) {
		while self.slots.iter().any(|s| s.active.is_none())
			&& let Some(next) = queue.pop_front()
		{
			if let Some(waiting) = self.admit(next) {
				queue.push_front(waiting);
				return;
			}
		}
	}

	/// Place a job on an idle slot: reuse the longest cached prefix an idle slot holds, else
	/// restore the longest snapshot that is a prefix of the prompt, else clear the idle slot.
	/// The KV pool is shared, so snapshots and other idle slots give up their state if the
	/// prompt would not fit otherwise. Returns the job when it has to wait for an active sequence
	/// to give up its room.
	fn admit(&mut self, queued: Queued) -> Option<Queued> {
		let job = &queued.job;
		if job.max_tokens == 0 {
			let _ = job.tx.send(Event::Done(Done {
				finish_reason: "length",
				prompt_tokens: job.prompt.len(),
				cached_tokens: 0,
				completion_tokens: 0,
				prefill_s: 0.0,
				decode_s: 0.0,
				drafted: 0,
				accepted: 0,
			}));
			return None;
		}
		if job.prompt.is_empty() {
			let _ =
				job.tx.send(Event::Error(Error::Invalid { param: None, message: "prompt is empty".into() }));
			return None;
		}
		if job.prompt.len() + 1 > self.cfg.ctx {
			let _ = job.tx.send(Event::Error(Error::PromptTooLong {
				got: job.prompt.len(),
				max: self.cfg.ctx.saturating_sub(1),
			}));
			return None;
		}
		let active = || self.slots.iter().filter(|s| s.active.is_some());
		let must_share = active().next().is_some();
		// Checked before touching any state: evicting caches for a job that waits buys nothing.
		if must_share && active().map(Slot::reserved).sum::<usize>() + job.prompt.len() + 1 > self.cfg.ctx
		{
			return Some(queued);
		}
		let reusable = |s: &Slot| s.cached.len() < job.prompt.len() && job.prompt.starts_with(&s.cached);
		// The idle slot holding the least, which is the one to clear or restore into.
		let idle_least = |slots: &[Slot]| {
			slots
				.iter()
				.enumerate()
				.filter(|(_, s)| s.active.is_none())
				.map(|(i, s)| (i, s.cached.len()))
				.min_by_key(|&(_, len)| len)
		};
		let slot_pick = self
			.slots
			.iter()
			.enumerate()
			.filter(|(_, s)| s.active.is_none() && reusable(s))
			.map(|(i, s)| (i, s.cached.len()))
			.max_by_key(|&(_, len)| len);
		let snap_pick = self
			.snaps
			.iter()
			.enumerate()
			.filter(|(_, s)| {
				!s.tokens.is_empty() && s.tokens.len() < job.prompt.len() && job.prompt.starts_with(&s.tokens)
			})
			.map(|(k, s)| (k, s.tokens.len()))
			.max_by_key(|&(_, len)| len);
		// A snapshot is only worth its copy when it reaches further than the best idle slot.
		let restore_snap = match (slot_pick, snap_pick) {
			(Some((_, have)), Some((_, want))) => want > have,
			(None, Some(_)) => true,
			_ => false,
		};
		let (target_slot, est_keep) = if restore_snap {
			let (i, _) = idle_least(&self.slots).expect("admit called without an idle slot");
			let (_, snap_len) = snap_pick.expect("restore_snap is set only by a snapshot pick");
			(i, snap_len)
		} else if let Some((i, len)) = slot_pick.filter(|&(_, len)| len > 0) {
			(i, len)
		} else {
			let (i, _) = idle_least(&self.slots).expect("admit called without an idle slot");
			(i, 0)
		};
		let est_need = job.prompt.len() - est_keep + 1;
		let idle_reclaim: usize = self
			.slots
			.iter()
			.enumerate()
			.filter(|&(j, s)| s.active.is_none() && (j != target_slot || restore_snap || est_keep == 0))
			.map(|(_, s)| s.cached.len())
			.sum();
		if self.free() + idle_reclaim + self.eng.pinned_tokens() < est_need {
			if must_share {
				return Some(queued);
			}
			let _ = job.tx.send(Event::Error(Error::AtCapacity));
			return None;
		}
		let (i, keep) = if restore_snap {
			let (k, snap_len) = snap_pick.expect("restore_snap is set only by a snapshot pick");
			let i = target_slot;
			self.snap_clock += 1;
			self.snaps[k].used = self.snap_clock;
			let (id, tokens) = (self.snaps[k].id, self.snaps[k].tokens.clone());
			if self.eng.restore(i, id) {
				self.slots[i].cached = tokens;
				(i, snap_len)
			} else {
				// The backend could not materialise the snapshot: start the slot clean.
				self.eng.reset(i);
				self.slots[i].cached.clear();
				(i, 0)
			}
		} else if let Some((i, len)) = slot_pick.filter(|&(_, len)| len > 0) {
			(i, len)
		} else {
			let i = target_slot;
			self.eng.reset(i);
			self.slots[i].cached.clear();
			(i, 0)
		};
		// The prompt (beyond what the slot already holds) and one generated row must fit.
		let need = job.prompt.len() - keep + 1;
		if self.make_room(need, Some(i)) < need {
			if must_share {
				return Some(queued);
			}
			let _ = job.tx.send(Event::Error(Error::AtCapacity));
			return None;
		}
		let Queued { job, cancel, place } = queued;
		drop(place);
		let rng = Rng::new(job.sampling.seed);
		self.slot_states.set_processing(i, true);
		self.slots[i].active = Some(Active {
			job,
			cancel,
			fed: keep,
			cached_tokens: keep,
			last: None,
			n_gen: 0,
			rng,
			pending: Vec::new(),
			text: String::new(),
			sent: 0,
			held_specials: VecDeque::new(),
			held_logprobs: Vec::new(),
			t0: Instant::now(),
			t_first: None,
			drafted: 0,
			accepted: 0,
			timing: StepTiming::default(),
		});
		None
	}

	/// One engine step: a prefill chunk for one slot, or a decode step for all decoding slots.
	fn tick(&mut self) -> Result<(), Error> {
		let prefilling: Vec<usize> = (0..self.slots.len())
			.filter(|&i| self.slots[i].active.as_ref().is_some_and(|a| a.last.is_none()))
			.collect();
		let decoding: Vec<usize> = (0..self.slots.len())
			.filter(|&i| self.slots[i].active.as_ref().is_some_and(|a| a.last.is_some()))
			.collect();
		// Alternate so a long prefill cannot starve the other slot's decode.
		let do_prefill = !prefilling.is_empty() && (decoding.is_empty() || self.prefill_turn);
		self.prefill_turn = !self.prefill_turn;
		if do_prefill {
			// Beside a decoding slot, prefill in short steps: each one stalls the decoder.
			self.prefill(
				prefilling[0],
				if decoding.is_empty() { self.cfg.chunk } else { self.cfg.chunk.min(SHARED_CHUNK) },
			)?;
		} else if !decoding.is_empty() {
			self.decode(&decoding)?;
		}
		Ok(())
	}

	fn prefill(&mut self, i: usize, max_rows: usize) -> Result<(), Error> {
		let a = self.slots[i].active.as_ref().expect("driver steps only active slots");
		let want = max_rows.min(a.job.prompt.len() - a.fed);
		// `want` rows are this sequence's admission reservation; other slots cannot eat them.
		let chunk: Vec<u32> = a.job.prompt[a.fed..a.fed + want].to_vec();
		let is_final = a.fed + chunk.len() == a.job.prompt.len();
		let mode = if is_final {
			StepMode::PrefillLast(SampleTopK::for_job(&a.job.sampling, a.job.logprobs))
		} else {
			StepMode::PrefillOnly
		};
		self.eng.prefill_len(a.job.prompt.len());
		let out = self.eng.step(&[(i, &chunk, mode)])?;
		let slot = &mut self.slots[i];
		slot.cached.extend(&chunk);
		let a = slot.active.as_mut().expect("driver steps only active slots");
		a.fed += chunk.len();
		if is_final {
			assert!(!out.is_empty(), "PrefillLast must return at least one scored row");
			let row = out.len() - 1;
			let (tok, logprob) = choose(&self.eng, &out[row], row, &a.job, &mut a.rng);
			a.t_first = Some(Instant::now());
			self.emit(i, &[tok], logprob.into_iter().collect(), 0);
		}
		Ok(())
	}

	fn decode(&mut self, slots: &[usize]) -> Result<(), Error> {
		// Every row of the step takes a KV slot, accepted or not. Short of room, draft less;
		// with no room for even one row each, the pool is full and the requests end.
		let n_draft = self.cfg.draft_n.min(BMAX / slots.len() - 1);
		let room = self.make_room(slots.len() * (1 + n_draft), None);
		if room < slots.len() {
			for &i in slots {
				self.finish(i, "length");
			}
			return Ok(());
		}
		let n_draft = n_draft.min(room / slots.len() - 1);
		let sample_topk = slots
			.iter()
			.map(|&i| {
				let job = &self.slots[i].active.as_ref().expect("driver steps only active slots").job;
				SampleTopK::for_job(&job.sampling, job.logprobs)
			})
			.max_by_key(|s| s.k_req())
			.unwrap_or(SampleTopK::None);
		let mode =
			if n_draft == 0 { StepMode::DecodeOne(sample_topk) } else { StepMode::VerifyAll(sample_topk) };
		let lasts: Vec<(usize, u32)> = slots
			.iter()
			.map(|&i| {
				(
					i,
					self.slots[i]
						.active
						.as_ref()
						.expect("driver steps only active slots")
						.last
						.expect("decoding slot has a sampled token"),
				)
			})
			.collect();
		let td = Instant::now();
		let drafts =
			if n_draft > 0 { self.eng.draft(&lasts, n_draft)? } else { vec![Vec::new(); slots.len()] };
		let draft_s = td.elapsed().as_secs_f64();
		let rows: Vec<Vec<u32>> = lasts
			.iter()
			.zip(&drafts)
			.map(|(&(_, last), d)| std::iter::once(last).chain(d.iter().copied()).collect())
			.collect();
		let groups: Vec<(usize, &[u32], StepMode)> =
			slots.iter().zip(&rows).map(|(&i, r)| (i, r.as_slice(), mode)).collect();
		let tv = Instant::now();
		let out = self.eng.step(&groups)?;
		let verify_s = tv.elapsed().as_secs_f64();

		let mut row0 = 0;
		for ((&i, r), d) in slots.iter().zip(&rows).zip(&drafts) {
			let a = self.slots[i].active.as_mut().expect("driver steps only active slots");
			a.timing.add(r.len(), draft_s, verify_s);
			// Row j's target token is the model's own choice given the accepted prefix; a draft
			// survives only if it equals that choice, so the output never depends on the drafter.
			let mut toks = Vec::new();
			let mut logprobs = Vec::new();
			for j in 0..r.len() {
				let (t, logprob) = choose(&self.eng, &out[row0 + j], row0 + j, &a.job, &mut a.rng);
				toks.push(t);
				logprobs.extend(logprob);
				if j >= d.len() || d[j] != t {
					break;
				}
			}
			a.drafted += d.len();
			if n_draft == 0 {
				// The single row committed inside the step; its input token still joins the cache.
				// Pushing it before `emit` is a prerequisite of snapshots: `finish` takes one and
				// must record every token the engine has already committed. Without snapshots
				// nothing read `cached` here, so the order would be unobservable.
				self.slots[i].cached.push(r[0]);
			}
			self.emit(i, &toks, logprobs, if n_draft == 0 { 0 } else { r.len() });
			row0 += r.len();
		}
		Ok(())
	}

	/// Take `toks` (targets of consecutive rows of the last step) as output for slot `i`: accept
	/// their rows, stream the text, finish on a stop condition. `step_rows` is 0 after a commit
	/// step. `logprobs` is empty or parallel to `toks`.
	fn emit(&mut self, i: usize, toks: &[u32], logprobs: Vec<TokenLogprob>, step_rows: usize) {
		let slot = &mut self.slots[i];
		let a = slot.active.as_mut().expect("driver steps only active slots");
		let prev_last = a.last;
		let mut finish = None;
		let mut stop_at = None;
		let mut used = 0;
		let mut logprobs = logprobs.into_iter();
		for &t in toks {
			used += 1;
			let logprob = logprobs.next();
			if self.stop_ids.contains(&t) {
				finish = Some("stop");
				break;
			}
			a.n_gen += 1;
			match self.tok.token_kind(t) {
				TokenKind::Normal => {
					if let Some(logprob) = logprob {
						a.held_logprobs.push((a.text.len() + a.pending.len(), logprob));
					}
					a.pending.extend_from_slice(self.tok.decode_id(t));
				}
				TokenKind::Special => {
					flush_all_utf8(&mut a.pending, &mut a.text);
					let start = a.text.len();
					if let Some(logprob) = logprob {
						a.held_logprobs.push((start, logprob));
					}
					a.text.push_str(&String::from_utf8_lossy(self.tok.decode_id(t)));
					let end = a.text.len();
					if end > start {
						a.held_specials.push_back(SpecialSpan { start, end, id: t });
					}
				}
				TokenKind::SilentControl => {
					if let Some(logprob) = logprob {
						a.held_logprobs.push((a.text.len() + a.pending.len(), logprob));
					}
				}
			}
			a.last = Some(t);
			drain_complete_utf8(&mut a.pending, &mut a.text);
			stop_at = earliest_stop(a);
			if stop_at.is_some() {
				break;
			}
			if a.n_gen >= a.job.max_tokens {
				finish = Some("length");
				break;
			}
		}
		// The rows whose targets we consumed are now part of the sequence: their inputs were
		// the previous last token followed by the tokens just taken (all but the newest).
		if step_rows > 0 {
			self.eng.accept(i, used);
			a.accepted += used - 1;
			slot.cached.push(prev_last.expect("decode enters with a sampled token"));
			slot.cached.extend(&toks[..used - 1]);
		}
		let mut ok = true;
		// Unsent text always covers the last `hold` bytes, so a stop string can only start there.
		let hold = a.job.stop.iter().map(|s| s.len()).max().unwrap_or(0);
		if let Some(kept) = stop_at {
			a.text.truncate(kept);
			a.pending.clear();
			// Tokens that begin inside the stop string were never part of the output.
			a.held_logprobs.retain(|&(start, _)| start < kept);
			a.held_specials.retain(|s| s.end <= kept);
			finish = Some("stop");
		}
		let mut upto =
			if finish.is_some() { a.text.len() } else { a.text.len().saturating_sub(hold).max(a.sent) };
		while !a.text.is_char_boundary(upto) {
			upto -= 1;
		}
		if let Some(span) = a.held_specials.iter().find(|s| s.start < upto && upto < s.end) {
			upto = span.start.max(a.sent);
		}
		let due = a.held_logprobs.partition_point(|&(start, _)| start < upto);
		if due > 0 {
			let due = a.held_logprobs.drain(..due).map(|(_, l)| l).collect();
			ok = a.job.tx.send(Event::Logprobs(due)).is_ok();
		}
		if upto > a.sent {
			ok &= emit_slices(a, upto);
		}
		if finish.is_some() || !ok {
			self.finish(i, finish.unwrap_or("abort"));
		}
	}

	/// End slot `i`'s request and report its totals. The slot keeps its cached state, which is
	/// also snapshotted so a later prompt can branch from it.
	fn finish(&mut self, i: usize, reason: &'static str) {
		let Some(mut a) = self.slots[i].active.take() else {
			return;
		};
		self.slot_states.set_processing(i, false);
		if reason != "abort" {
			flush_all_utf8(&mut a.pending, &mut a.text);
			if !a.held_logprobs.is_empty() {
				let rest = a.held_logprobs.drain(..).map(|(_, l)| l).collect();
				let _ = a.job.tx.send(Event::Logprobs(rest));
			}
			if a.sent < a.text.len() {
				let end = a.text.len();
				let _ = emit_slices(&mut a, end);
			}
		}
		let t_first = a.t_first.unwrap_or_else(Instant::now);
		let decode_s = t_first.elapsed().as_secs_f64();
		if std::env::var_os("LEET_STEP_STATS").is_some() {
			a.timing.report(a.drafted, a.accepted, a.n_gen, decode_s);
		}
		let _ = a.job.tx.send(Event::Done(Done {
			finish_reason: reason,
			prompt_tokens: a.job.prompt.len(),
			cached_tokens: a.cached_tokens,
			completion_tokens: a.n_gen,
			prefill_s: (t_first - a.t0).as_secs_f64(),
			decode_s,
			drafted: a.drafted,
			accepted: a.accepted,
		}));
		// A request cancelled mid-prefill leaves its partial prompt in the slot for a retry; it is
		// not worth evicting a finished sequence's snapshot.
		if a.last.is_some() {
			self.snapshot_slot(i);
		}
	}

	/// Snapshot `i`'s cached sequence when the backend's pool can hold it, evicting least
	/// recently used snapshots for the bytes first.
	fn snapshot_slot(&mut self, i: usize) {
		let cost = self.eng.snapshot_bytes();
		let budget = self.eng.snapshot_budget();
		if cost == 0 || cost > budget || self.slots[i].cached.is_empty() {
			return;
		}
		self.evict_snapshots(budget - cost);
		let pos = self.slots[i].cached.len();
		let Some(id) = self.eng.snapshot(i, pos) else {
			return;
		};
		self.snap_clock += 1;
		self.snaps.push(Snapshot {
			id,
			tokens: self.slots[i].cached.clone(),
			bytes: cost,
			used: self.snap_clock,
		});
	}

	/// Drop least recently used snapshots until at most `keep_bytes` of the pool is in use.
	fn evict_snapshots(&mut self, keep_bytes: usize) {
		let mut total: usize = self.snaps.iter().map(|s| s.bytes).sum();
		while total > keep_bytes {
			let Some(k) = self.snaps.iter().enumerate().min_by_key(|(_, s)| s.used).map(|(k, _)| k) else {
				break;
			};
			let gone = self.snaps.remove(k);
			total -= gone.bytes;
			self.eng.drop_snapshot(gone.id);
		}
	}

	/// Tokens promised to sequences: what their state holds plus the still-unfed prompt of a
	/// slot that is prefilling. Counting the unfinished prompt keeps a second admission (or a
	/// decoding slot's growth) from taking rows a prefilling slot is about to need.
	fn reserved(&self) -> usize {
		self.slots.iter().map(Slot::reserved).sum()
	}

	/// Free KV slots: the pool is one, shared by every sequence and by the pages only
	/// snapshots hold.
	fn free(&self) -> usize {
		self.cfg.ctx.saturating_sub(self.reserved() + self.eng.pinned_tokens())
	}

	/// Try to have `rows` free KV slots by giving up state: snapshots that pin pages nothing else
	/// holds, then the cached state of idle sequences (largest first, never `keep`), then the
	/// snapshots that only became freeable once those sequences gave up their pages. Returns what
	/// is free afterwards.
	fn make_room(&mut self, rows: usize, keep: Option<usize>) -> usize {
		self.drop_snapshots(rows);
		while self.free() < rows {
			let idle = (0..self.slots.len()).filter(|&j| {
				Some(j) != keep && self.slots[j].active.is_none() && !self.slots[j].cached.is_empty()
			});
			let Some(j) = idle.max_by_key(|&j| self.slots[j].cached.len()) else {
				break;
			};
			self.eng.reset(j);
			self.slots[j].cached.clear();
		}
		self.drop_snapshots(rows);
		self.free()
	}

	/// Drop least-recently-used snapshots that actually return room, while `free()` is short of
	/// `rows`. A snapshot whose pages a live slot still covers is left in place: evicting it
	/// would cost its sequence a re-prefill and buy nothing, so only the slots that hold those
	/// pages can give way first.
	fn drop_snapshots(&mut self, rows: usize) {
		while self.free() < rows {
			let k = self
				.snaps
				.iter()
				.enumerate()
				.filter(|(_, s)| self.eng.snapshot_free_tokens(s.id) > 0)
				.min_by_key(|(_, s)| s.used)
				.map(|(k, _)| k)
				.or_else(|| {
					if self.eng.pinned_tokens() == 0 {
						return None;
					}
					self
						.snaps
						.iter()
						.enumerate()
						.filter(|(_, s)| self.eng.snapshot_shares(s.id))
						.min_by_key(|(_, s)| s.used)
						.or_else(|| self.snaps.iter().enumerate().min_by_key(|(_, s)| s.used))
						.map(|(k, _)| k)
				});
			let Some(k) = k else {
				break;
			};
			let gone = self.snaps.remove(k);
			self.eng.drop_snapshot(gone.id);
		}
	}
}

fn earliest_stop(a: &Active) -> Option<usize> {
	a.job.stop.iter().filter_map(|s| a.text[a.sent..].find(s.as_str()).map(|pos| a.sent + pos)).min()
}

/// Move complete UTF-8 prefixes (and complete invalid sequences) from `pending` into `text`,
/// leaving only a trailing incomplete multi-byte UTF-8 prefix in `pending`.
fn drain_complete_utf8(pending: &mut Vec<u8>, text: &mut String) {
	while !pending.is_empty() {
		let valid = match std::str::from_utf8(pending) {
			Ok(s) => s.len(),
			Err(e) => {
				let step = e.valid_up_to() + e.error_len().unwrap_or(0);
				if step == 0 {
					break;
				}
				step
			}
		};
		text.push_str(&String::from_utf8_lossy(&pending[..valid]));
		pending.drain(..valid);
	}
}

/// Lossily flush every remaining byte in `pending` into `text`.
fn flush_all_utf8(pending: &mut Vec<u8>, text: &mut String) {
	if !pending.is_empty() {
		text.push_str(&String::from_utf8_lossy(pending));
		pending.clear();
	}
}

/// Emit `a.sent..upto` as alternating `Event::Text` and `Event::Special` slices in exact
/// generation order, draining emitted spans from `a.held_specials`.
fn emit_slices(a: &mut Active, upto: usize) -> bool {
	let mut ok = true;
	let mut cursor = a.sent;
	while let Some(&span) = a.held_specials.front() {
		if span.end > upto {
			break;
		}
		a.held_specials.pop_front();
		if span.start > cursor {
			ok &= a.job.tx.send(Event::Text(a.text[cursor..span.start].to_owned())).is_ok();
		}
		ok &= a
			.job
			.tx
			.send(Event::Special { id: span.id, text: a.text[span.start..span.end].to_owned() })
			.is_ok();
		cursor = span.end;
	}
	if cursor < upto {
		ok &= a.job.tx.send(Event::Text(a.text[cursor..upto].to_owned())).is_ok();
	}
	a.sent = upto;
	ok
}

/// The token for one scored row: the card's argmax under greedy sampling, a host draw otherwise.
/// The row's logits come to the host only when sampling or log-probabilities need them.
fn choose<E: ServeBackend>(
	eng: &E, out: &RowOut, row: usize, job: &Job, rng: &mut Rng,
) -> (u32, Option<TokenLogprob>) {
	let greedy = job.sampling.greedy();
	if greedy && job.logprobs.is_none() {
		return (out.token, None);
	}
	if !greedy
		&& job.logprobs.is_none()
		&& let Some(token) = eng.sample_row(row, &job.sampling, rng)
	{
		return (token, None);
	}
	let logits = eng.logits(row);
	let token = if greedy { out.token } else { sample(&logits, &job.sampling, rng) };
	let logprob = job.logprobs.map(|top_n| token_logprob(&logits, token, top_n));
	(token, logprob)
}

#[cfg(test)]
mod tests {
	use std::collections::VecDeque;

	use super::*;

	struct ScriptedBackend {
		script: VecDeque<u32>,
		vocab: usize,
		last_tokens: Vec<u32>,
	}

	impl ScriptedBackend {
		fn new(tokens: impl IntoIterator<Item = u32>, vocab: usize) -> Self {
			Self { script: tokens.into_iter().collect(), vocab, last_tokens: Vec::new() }
		}
	}

	impl ServeBackend for ScriptedBackend {
		fn reset(&mut self, _: usize) {}
		fn accept(&mut self, _: usize, _: usize) {}
		fn draft(&mut self, lasts: &[(usize, u32)], n: usize) -> Result<Vec<Vec<u32>>, Error> {
			Ok(lasts.iter().map(|_| self.script.iter().take(n).copied().collect()).collect())
		}
		fn step(&mut self, groups: &[(usize, &[u32], StepMode)]) -> Result<Vec<RowOut>, Error> {
			self.last_tokens.clear();
			let mut out = Vec::new();
			for &(_, tokens, mode) in groups {
				match mode {
					StepMode::PrefillOnly => {}
					StepMode::PrefillLast(_) | StepMode::DecodeOne(_) => {
						let tok = self.script.pop_front().unwrap_or(0);
						self.last_tokens.push(tok);
						out.push(RowOut { token: tok });
					}
					StepMode::VerifyAll(_) => {
						for _ in tokens {
							let tok = self.script.pop_front().unwrap_or(0);
							self.last_tokens.push(tok);
							out.push(RowOut { token: tok });
						}
					}
				}
			}
			Ok(out)
		}
		fn logits(&self, row: usize) -> Vec<f32> {
			let mut logits = vec![0.0; self.vocab];
			let tok = self.last_tokens[row] as usize;
			logits[tok] = 5.0;
			logits
		}
	}

	#[derive(Debug, PartialEq, Eq)]
	enum OutEv {
		Text(String),
		Special(u32, String),
	}

	fn run_script(
		tok: Tokenizer, script: Vec<u32>, stop: Vec<String>, logprobs: Option<usize>,
	) -> (Vec<OutEv>, Vec<u32>, &'static str) {
		let (events, logprobs, reason, _) = run_script_with_drafts(tok, script, stop, logprobs, 0);
		(events, logprobs, reason)
	}

	fn run_script_with_drafts(
		tok: Tokenizer, script: Vec<u32>, stop: Vec<String>, logprobs: Option<usize>, draft_n: usize,
	) -> (Vec<OutEv>, Vec<u32>, &'static str, usize) {
		let vocab = tok.vocab_size();
		let max_tokens = script.len().max(1);
		let (tx, rx) = job_queue(4);
		let (ev_tx, ev_rx) = channel();
		tx
			.send(Job {
				prompt: vec![b'P' as u32],
				max_tokens,
				sampling: SampleParams { temperature: 0.0, top_k: 1, top_p: 1.0, min_p: 0.0, seed: 1 },
				stop,
				logprobs,
				tx: ev_tx,
			})
			.unwrap();
		let driver = Driver::new(
			ScriptedBackend::new(script, vocab),
			tok,
			1,
			Config { draft_n, ctx: 256, chunk: 16 },
		);
		let handle = std::thread::spawn(move || driver.run(rx));
		let mut out = Vec::new();
		let mut lp_ids = Vec::new();
		let mut reason = "";
		let mut completion_tokens = 0;
		while let Ok(ev) = ev_rx.recv() {
			match ev {
				Event::Text(s) => out.push(OutEv::Text(s)),
				Event::Special { id, text } => out.push(OutEv::Special(id, text)),
				Event::Logprobs(l) => lp_ids.extend(l.into_iter().map(|lp| lp.token)),
				Event::Done(d) => {
					reason = d.finish_reason;
					completion_tokens = d.completion_tokens;
					break;
				}
				Event::Error(e) => panic!("unexpected driver error: {e:?}"),
			}
		}
		drop(tx);
		handle.join().unwrap();
		(out, lp_ids, reason, completion_tokens)
	}

	fn test_tok() -> (Tokenizer, u32, u32, u32) {
		let tok = Tokenizer::from_byte_vocab_with_added(&[
			("<|im_start|>", TokenKind::SilentControl),
			("<tool_call>", TokenKind::Special),
			("</tool_call>", TokenKind::Special),
		]);
		let silent = tok.special_id("<|im_start|>").unwrap();
		let open = tok.special_id("<tool_call>").unwrap();
		let close = tok.special_id("</tool_call>").unwrap();
		(tok, silent, open, close)
	}

	fn bytes(s: &str) -> Vec<u32> {
		s.bytes().map(u32::from).collect()
	}

	#[test]
	fn specials_emit_in_order_and_bpe_text_stays_text() {
		let (tok, silent, open, close) = test_tok();
		let mut script = Vec::new();
		script.extend(bytes("hi"));
		script.push(silent);
		script.push(open);
		script.extend(bytes("<tool_call>"));
		script.push(close);
		script.extend(bytes("!"));

		let (events, _, _) = run_script(tok, script, vec![], None);
		let mut collapsed: Vec<OutEv> = Vec::new();
		for ev in events {
			match (collapsed.last_mut(), ev) {
				(Some(OutEv::Text(prev)), OutEv::Text(next)) => prev.push_str(&next),
				(_, other) => collapsed.push(other),
			}
		}
		assert_eq!(
			collapsed,
			vec![
				OutEv::Text("hi".into()),
				OutEv::Special(open, "<tool_call>".into()),
				OutEv::Text("<tool_call>".into()),
				OutEv::Special(close, "</tool_call>".into()),
				OutEv::Text("!".into()),
			]
		);
	}

	#[test]
	fn stop_strings_around_inside_and_across_specials_keep_spans_and_logprobs_clean() {
		// 1. Stop matches before a special token.
		let (tok, _, open, close) = test_tok();
		let mut script = bytes("ab");
		script.push(open);
		script.extend(bytes("cd"));
		script.push(close);
		let (events, lp, reason) = run_script(tok, script.clone(), vec!["b".into()], Some(0));
		assert_eq!(reason, "stop");
		assert_eq!(events, vec![OutEv::Text("a".into())]);
		assert_eq!(lp, vec![b'a' as u32]);

		// 2. Stop matches equal to a special token (`</tool_call>`).
		let (tok, _, open, _) = test_tok();
		let (events, lp, reason) = run_script(tok, script.clone(), vec!["</tool_call>".into()], Some(0));
		assert_eq!(reason, "stop");
		let mut text_and_specials: Vec<OutEv> = Vec::new();
		for ev in events {
			match (text_and_specials.last_mut(), ev) {
				(Some(OutEv::Text(p)), OutEv::Text(n)) => p.push_str(&n),
				(_, other) => text_and_specials.push(other),
			}
		}
		assert_eq!(
			text_and_specials,
			vec![
				OutEv::Text("ab".into()),
				OutEv::Special(open, "<tool_call>".into()),
				OutEv::Text("cd".into()),
			]
		);
		assert_eq!(lp, vec![b'a' as u32, b'b' as u32, open, b'c' as u32, b'd' as u32]);

		// 3. Stop matches inside a special token (`tool_call`): never emits a truncated Special!
		let (tok, _, _, _) = test_tok();
		let (events, lp, reason) = run_script(tok, script.clone(), vec!["tool_call".into()], Some(0));
		assert_eq!(reason, "stop");
		assert!(events.iter().all(|e| matches!(e, OutEv::Text(_))));
		let combined: String = events
			.into_iter()
			.map(|e| match e {
				OutEv::Text(s) => s,
				OutEv::Special(_, _) => unreachable!(),
			})
			.collect();
		assert_eq!(combined, "ab<");
		// `<` came from `open` whose start offset is before the stop string.
		assert_eq!(lp, vec![b'a' as u32, b'b' as u32, open]);

		// 4. Stop matches across the start of a special token (`b<tool`).
		let (tok, _, _, _) = test_tok();
		let (events, lp, reason) = run_script(tok, script.clone(), vec!["b<tool".into()], Some(0));
		assert_eq!(reason, "stop");
		assert_eq!(events, vec![OutEv::Text("a".into())]);
		assert_eq!(lp, vec![b'a' as u32]);

		// 5. Stop string holdback never splits a SpecialSpan when unmatched.
		let (tok, _, open, close) = test_tok();
		let (events, _, reason) = run_script(tok, script, vec!["NEVER_MATCHES".into()], None);
		assert_eq!(reason, "length");
		assert!(events.contains(&OutEv::Special(open, "<tool_call>".into())));
		assert!(events.contains(&OutEv::Special(close, "</tool_call>".into())));
	}

	#[test]
	fn drafting_changes_neither_the_stop_text_nor_completion_tokens() {
		for draft_n in [0, 7] {
			let (tok, _, _, _) = test_tok();
			let (events, _, reason, completion_tokens) = run_script_with_drafts(
				tok,
				bytes("abcdefghijklmnop"),
				vec!["bcde".into(), "cd".into()],
				None,
				draft_n,
			);
			assert_eq!(events, vec![OutEv::Text("ab".into())], "draft_n={draft_n}");
			assert_eq!(reason, "stop", "draft_n={draft_n}");
			assert_eq!(completion_tokens, 4, "draft_n={draft_n}");
		}
	}

	#[test]
	fn multibyte_utf8_split_before_special_stays_valid() {
		// Complete 3-byte UTF-8 `€` (0xE2 0x82 0xAC) split across tokens right before Special.
		let (tok, _, open, _) = test_tok();
		let script = vec![0xE2, 0x82, 0xAC, open, b'x' as u32];
		let (events, lp, _) = run_script(tok, script, vec![], Some(0));
		assert_eq!(
			events,
			vec![
				OutEv::Text("€".into()),
				OutEv::Special(open, "<tool_call>".into()),
				OutEv::Text("x".into()),
			]
		);
		assert_eq!(lp, vec![0xE2, 0x82, 0xAC, open, b'x' as u32]);

		// Incomplete UTF-8 prefix right before Special is flushed lossily instead of swallowing Special.
		let (tok, _, open, _) = test_tok();
		let script = vec![0xE2, open, b'y' as u32];
		let (events, lp, _) = run_script(tok, script, vec![], Some(0));
		assert_eq!(
			events,
			vec![
				OutEv::Text("\u{FFFD}".into()),
				OutEv::Special(open, "<tool_call>".into()),
				OutEv::Text("y".into()),
			]
		);
		assert_eq!(lp, vec![0xE2, open, b'y' as u32]);
	}
}

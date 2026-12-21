//! Qwen-family FITQ inference engine with runtime geometry and TP=1/2/3 sharding.

pub mod dflash;
pub mod engine;
mod forward;
pub mod geom;
#[cfg(test)]
mod geom_tests;
pub mod profile;
#[cfg(test)]
mod shard_tests;
mod spec;
#[cfg(test)]
mod tests;
pub mod weights;

pub const HIDDEN: usize = 2048;
pub const VOCAB: usize = 248_320;
pub const EPS: f32 = 1e-6;
pub const PLE_HEADS: usize = 16;

/// Layers the engine and the CPU oracle both checkpoint, plus the last layer.
/// Both dump guards read this so the parity comparison cannot silently skip a key.
pub const PARITY_LAYERS: [usize; 5] = [0, 1, 2, 3, 19];

pub fn is_parity_layer(layer: usize, n_layers: usize) -> bool {
	PARITY_LAYERS.contains(&layer) || layer + 1 == n_layers
}

#[cfg(test)]
pub const N_LAYERS: usize = 40;
#[cfg(test)]
pub const HC_DIM: usize = HIDDEN * 4;
#[cfg(test)]
pub const PLE_LAYER: usize = 1;
#[cfg(test)]
pub const IDX_DIM: usize = 128;
#[cfg(test)]
pub const IDX_GROUP: usize = 4;
#[cfg(test)]
pub const IDX_BUDGET: usize = 2048;

#[cfg(test)]
pub fn is_qsa_layer(layer: usize) -> bool {
	(layer + 1).is_multiple_of(4)
}

/// Host-side PLE n-gram hasher matching `Qwen4ExpTextNGramEmbedding` (2-gram + 3-gram with
/// EOS segment resets). Produces 16 global table row indices per token.
#[derive(Clone, Debug)]
pub struct PleHasher {
	mult: [i64; 3],
	sizes: [i64; PLE_HEADS],
	offs: [i64; PLE_HEADS],
	eos_id: i64,
	prev1: i64,
	prev2: i64,
}

impl PleHasher {
	pub fn new(mult: [i64; 3], sizes: [i64; PLE_HEADS], offs: [i64; PLE_HEADS], eos_id: i64) -> Self {
		Self { mult, sizes, offs, eos_id, prev1: eos_id, prev2: eos_id }
	}

	pub fn reset(&mut self) {
		self.prev1 = self.eos_id;
		self.prev2 = self.eos_id;
	}

	/// The last two committed tokens the n-gram tables are keyed on, for a state snapshot.
	pub fn history(&self) -> (i64, i64) {
		(self.prev1, self.prev2)
	}

	/// Restore the n-gram history a [`PleHasher::history`] snapshot captured.
	pub fn set_history(&mut self, prev1: i64, prev2: i64) {
		self.prev1 = prev1;
		self.prev2 = prev2;
	}

	/// Hash a sequence of tokens into `tokens.len() * 16` row indices, advancing internal state
	/// when `commit` is true.
	pub fn hash_tokens(&mut self, tokens: &[u32], commit: bool) -> Vec<i64> {
		let mut out = Vec::with_capacity(tokens.len() * PLE_HEADS);
		self.hash_tokens_into(tokens, commit, &mut out);
		out
	}

	/// Append the row indices for `tokens` to `out`, with the same state rules as `hash_tokens`.
	pub fn hash_tokens_into(&mut self, tokens: &[u32], commit: bool, out: &mut Vec<i64>) {
		let mut p1 = self.prev1;
		let mut p2 = self.prev2;
		for &tok in tokens {
			let s0 = tok as i64;
			let mix2 = (s0 * self.mult[0]) ^ (p1 * self.mult[1]);
			for h in 0..8 {
				out.push(mix2.rem_euclid(self.sizes[h]) + self.offs[h]);
			}
			let mix3 = mix2 ^ (p2 * self.mult[2]);
			for h in 8..16 {
				out.push(mix3.rem_euclid(self.sizes[h]) + self.offs[h]);
			}
			if s0 == self.eos_id {
				p2 = self.eos_id;
				p1 = self.eos_id;
			} else {
				p2 = p1;
				p1 = s0;
			}
		}
		if commit {
			self.prev1 = p1;
			self.prev2 = p2;
		}
	}
}

//! Qwen-family FITQ inference engine with runtime geometry and TP=1/2/3 sharding.

pub mod dflash;
pub mod engine;
pub mod geom;
pub mod weights;

pub const N_LAYERS: usize = 40;
pub const HIDDEN: usize = 2048;
pub const HC_STREAMS: usize = 4;
pub const HC_DIM: usize = HIDDEN * HC_STREAMS; // 8192
pub const HC_RANK: usize = 256;
pub const VOCAB: usize = 248_320;
pub const EOS_ID: i64 = 248_046;
pub const EPS: f32 = 1e-6;

// PLE (Layer 1)
pub const PLE_LAYER: usize = 1;
pub const PLE_HEADS: usize = 16;
pub const PLE_SHARDS: usize = 128;
pub const PLE_SHARD_ROWS: usize = 1_250_028;

// GDN (30 layers: (l + 1) % 4 != 0)
pub const GDN_HK: usize = 16;
pub const GDN_HV: usize = 32;
pub const GDN_D: usize = 128;

// QSA (10 layers: (l + 1) % 4 == 0)
pub const QSA_HQ: usize = 16;
pub const QSA_HKV: usize = 2;
pub const QSA_D: usize = 256;

// QSA sparse indexer (config: indexer_budget=2048, compress_ratio=4, head_dim=128).
pub const IDX_HEADS: usize = 4; // indexer query heads
pub const IDX_DIM: usize = 128; // indexer head dim
pub const IDX_QK_OUT: usize = (IDX_HEADS + 1) * IDX_DIM; // 640 = 4 q heads + 1 k head
pub const IDX_GROUP: usize = 4; // compress ratio: 4 tokens per group
pub const IDX_BUDGET: usize = 2048; // token budget -> 512 selected groups + tail
pub const IDX_NGROUPS: usize = IDX_BUDGET / IDX_GROUP;

// MoE (every layer)
pub const N_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const MOE_INTER: usize = 512;
pub const SHARED_INTER: usize = 512;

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
    pub fn new(
        mult: [i64; 3],
        sizes: [i64; PLE_HEADS],
        offs: [i64; PLE_HEADS],
        eos_id: i64,
    ) -> Self {
        Self {
            mult,
            sizes,
            offs,
            eos_id,
            prev1: eos_id,
            prev2: eos_id,
        }
    }

    pub fn reset(&mut self) {
        self.prev1 = self.eos_id;
        self.prev2 = self.eos_id;
    }

    /// Hash a sequence of tokens into `tokens.len() * 16` row indices, advancing internal state
    /// when `commit` is true.
    pub fn hash_tokens(&mut self, tokens: &[u32], commit: bool) -> Vec<i64> {
        let mut p1 = self.prev1;
        let mut p2 = self.prev2;
        let mut out = Vec::with_capacity(tokens.len() * PLE_HEADS);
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
        out
    }
}

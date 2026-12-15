//! Runtime model geometry for the Qwen family.
//!
//! One engine serves every checkpoint family; the differences (layer count, hidden
//! size, head counts, MoE vs dense, hyper-connection vs RMSNorm residual, ...) are
//! data, parsed from the checkpoint's `config.json` and cross-checked against the
//! FITQ tensor metadata. Nothing in the engine hard-codes a family any more.
//!
//! Families:
//! - `qwen4_moe` — Qwen4-35B-A3B: hyper-connection residual, GDN + QSA attention, MoE FFN.
//! - `qwen4_exp` — Qwen3.8-Flash-Next: same block structure, different head counts.
//! - `qwen3_5`   — Qwen3.8-27B: RMSNorm residual, GDN + dense GQA attention, dense SwiGLU FFN.

use std::path::Path;

use serde_json::Value;

use crate::fitq::Fitq;

/// How the residual stream is carried between blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualKind {
    /// Hyper-connection: `streams` parallel residual streams mixed by the HC block.
    HyperConn4 { rank: usize },
    /// Plain RMSNorm residual: a single hidden-wide stream.
    RmsNorm,
}

/// The attention block a layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    /// Grouped-query attention with a sparse indexer (Qwen4).
    Qsa {
        budget: usize,
        idx_hq: usize,
        idx_dim: usize,
        idx_group: usize,
    },
    /// Dense grouped-query attention, no indexer (Qwen3.5).
    DenseGqa,
    /// Gated delta network recurrence (linear attention).
    Gdn,
}

/// The feed-forward block a layer runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    /// Mixture-of-experts with a shared expert.
    Moe {
        n_experts: usize,
        top_k: usize,
        moe_inter: usize,
        shared_inter: usize,
        mode: MoeShardMode,
    },
    /// Single gated dense MLP.
    DenseSwiGlu { inter: usize },
}

/// Activation applied to the GDN output gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnGateAct {
    Sigmoid,
    Silu,
}

/// How MoE expert weights are distributed across ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeShardMode {
    /// Every rank holds every expert; expert weight matrices are split.
    IntraExpert,
    /// Each rank owns whole experts; the router is replicated.
    OwnedExperts,
}

/// Where the layer-1 PLE embedding table lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlePlacement {
    Vram,
    #[allow(dead_code)] // wired by the host-mapped PLE path (stretch goal)
    HostMapped,
}

/// PLE configuration for families that carry one.
#[derive(Clone, Copy, Debug)]
pub struct PleConfig {
    #[allow(dead_code)] // consumed once host-mapped PLE lands
    pub placement: PlePlacement,
}

/// The full geometry of one checkpoint, derived from its `config.json`.
///
/// Some fields (rope, gate activation, PLE placement) are parsed for every family but only
/// consumed by the paths that use them; the unused ones are kept so the geometry is complete.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct QwenGeom {
    /// `model_type` from the text config.
    pub model_type: String,
    pub n_layers: usize,
    pub hidden: usize,
    pub vocab: usize,

    /// Hyper-connection stream count; 1 for the RMSNorm family.
    pub hc_streams: usize,
    pub residual: ResidualKind,

    // Gated delta network.
    pub gdn_key_heads: usize,
    pub gdn_value_heads: usize,
    pub gdn_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub gdn_gate_act: GdnGateAct,

    // Attention.
    pub attn_heads: usize,
    pub attn_kv_heads: usize,
    pub attn_head_dim: usize,
    pub attn_kind: AttnKind,
    /// Layer index that carries the PLE embedding (None for the dense family).
    pub ple_layer: Option<usize>,
    pub ple: Option<PleConfig>,

    // Feed-forward.
    pub ffn: FfnKind,

    pub rope_theta: f64,
    pub partial_rotary_factor: f64,

    /// Vocabulary / row-parallel split granularity (FITQ Hadamard cut blocks).
    pub row_pad: usize,
}

/// A per-rank slice of the sharded dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardPlan {
    pub tp: usize,
    pub rank: usize,
    pub vocab_start: usize,
    pub vocab_end: usize,
    pub gdn_key_heads: usize,
    pub gdn_key_head_start: usize,
    pub gdn_value_heads: usize,
    pub gdn_value_head_start: usize,
    pub attn_heads: usize,
    pub attn_head_start: usize,
    pub attn_kv_heads: usize,
    pub attn_kv_start: usize,
    /// `(start, end)` expert ids owned by this rank under `MoeShardMode::OwnedExperts`.
    pub expert_start: usize,
    pub expert_end: usize,
}

/// Split `total` rows into `tp` contiguous, `pad`-aligned ranges. The remainder goes
/// to the first ranks: rank `r` gets `base + (r < rem)` blocks.
pub fn block_range(total: usize, pad: usize, tp: usize, rank: usize) -> (usize, usize) {
    assert!(tp >= 1, "tp must be >= 1");
    assert!(rank < tp, "rank {rank} out of range for tp {tp}");
    let pad = pad.max(1);
    let blocks = total.div_ceil(pad);
    let base = blocks / tp;
    let rem = blocks % tp;
    let here = base + usize::from(rank < rem);
    let start = (base * rank + rank.min(rem)) * pad;
    let end = if rank + 1 == tp {
        total
    } else {
        start + here * pad
    };
    (start, end)
}

/// Split `total` units into `tp` contiguous groups; the first `rem` ranks get one more.
pub fn group_range(total: usize, tp: usize, rank: usize) -> (usize, usize) {
    assert!(tp >= 1 && rank < tp);
    let base = total / tp;
    let rem = total % tp;
    let start = base * rank + rank.min(rem);
    let end = start + base + usize::from(rank < rem);
    (start, end)
}

impl QwenGeom {
    /// Load `config.json` from `dir` and build the geometry.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let cfg: Value =
            serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        Self::from_config(&cfg)
    }

    /// Build the geometry from an already-parsed `config.json`.
    pub fn from_config(cfg: &Value) -> Result<Self, String> {
        let t = cfg.get("text_config").unwrap_or(cfg);
        let model_type = t
            .get("model_type")
            .and_then(Value::as_str)
            .ok_or("config.json: missing text model_type")?
            .to_string();

        let n = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: missing or non-integer {k:?}"))
        };

        let hidden = n("hidden_size")?;
        let n_layers = n("num_hidden_layers")?;
        let vocab = n("vocab_size")?;

        let (residual, hc_streams) = match model_type.as_str() {
            "qwen4_moe" | "qwen4_exp" => (
                ResidualKind::HyperConn4 {
                    rank: n("hc_lowrank")?,
                },
                4,
            ),
            "qwen3_5" => (ResidualKind::RmsNorm, 1),
            other => return Err(format!("unsupported model_type {other:?}")),
        };

        let gdn_key_heads = n("linear_num_key_heads")?;
        let gdn_value_heads = n("linear_num_value_heads")?;
        let gdn_head_dim = n("linear_value_head_dim")?;
        let gdn_conv_kernel = n("linear_conv_kernel_dim")?;
        let gdn_gate_act = match t.get("output_gate_type").and_then(Value::as_str) {
            Some("swish") | Some("silu") => GdnGateAct::Silu,
            _ => GdnGateAct::Sigmoid,
        };

        let attn_heads = n("num_attention_heads")?;
        let attn_kv_heads = n("num_key_value_heads")?;
        let attn_head_dim = n("head_dim")?;

        let full_interval = t
            .get("full_attention_interval")
            .and_then(Value::as_u64)
            .unwrap_or(4) as usize;
        let has_full = (0..n_layers).any(|l| (l + 1) % full_interval == 0);

        let attn_kind = if !has_full {
            AttnKind::Gdn
        } else if model_type == "qwen3_5" {
            AttnKind::DenseGqa
        } else {
            AttnKind::Qsa {
                budget: t
                    .get("indexer_budget")
                    .and_then(Value::as_u64)
                    .unwrap_or(2048) as usize,
                idx_hq: n("indexer_n_heads")?,
                idx_dim: n("indexer_head_dim")?,
                idx_group: t
                    .get("indexer_compress_ratio")
                    .and_then(Value::as_u64)
                    .unwrap_or(4) as usize,
            }
        };

        let ffn = match t.get("num_experts").and_then(Value::as_u64) {
            Some(e) if e > 0 => {
                let moe_inter = n("moe_intermediate_size")?;
                FfnKind::Moe {
                    n_experts: e as usize,
                    top_k: n("num_experts_per_tok")?,
                    moe_inter,
                    shared_inter: n("shared_expert_intermediate_size")?,
                    mode: MoeShardMode::IntraExpert,
                }
            }
            _ => FfnKind::DenseSwiGlu {
                inter: n("intermediate_size")?,
            },
        };

        let ple_layer = if model_type == "qwen3_5" {
            None
        } else {
            Some(1)
        };
        let ple = ple_layer.map(|_| PleConfig {
            placement: PlePlacement::Vram,
        });

        let rope = t.get("rope_parameters").unwrap_or(t);
        let rope_theta = rope
            .get("rope_theta")
            .and_then(Value::as_f64)
            .unwrap_or(1e7);
        let partial_rotary_factor = t
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
            .unwrap_or(0.25);

        Ok(Self {
            model_type,
            n_layers,
            hidden,
            vocab,
            hc_streams,
            residual,
            gdn_key_heads,
            gdn_value_heads,
            gdn_head_dim,
            gdn_conv_kernel,
            gdn_gate_act,
            attn_heads,
            attn_kv_heads,
            attn_head_dim,
            attn_kind,
            ple_layer,
            ple,
            ffn,
            rope_theta,
            partial_rotary_factor,
            row_pad: 128,
        })
    }

    /// Whether layer `l` runs a full (non-GDN) attention block.
    pub fn is_full_attn(&self, l: usize) -> bool {
        !matches!(self.attn_kind, AttnKind::Gdn) && (l + 1).is_multiple_of(4)
    }

    /// The value-per-key-head ratio for the GDN recurrence.
    pub fn gdn_v_per_k(&self) -> usize {
        self.gdn_value_heads / self.gdn_key_heads
    }

    /// Resolve the MoE shard mode for a given `tp`.
    pub fn moe_mode(&self, tp: usize) -> MoeShardMode {
        let FfnKind::Moe { moe_inter, .. } = self.ffn else {
            return MoeShardMode::IntraExpert;
        };
        if tp == 3 || moe_inter % (self.row_pad * tp) != 0 {
            MoeShardMode::OwnedExperts
        } else {
            MoeShardMode::IntraExpert
        }
    }

    /// Cross-check the geometry against the FITQ tensor metadata.
    pub fn validate(&self, fitq: &Fitq) -> Result<(), String> {
        let emb = fitq.get("model.language_model.embed_tokens.weight")?;
        if emb.shape[0] != self.vocab {
            return Err(format!(
                "embed_tokens rows {} disagree with vocab {}",
                emb.shape[0], self.vocab
            ));
        }
        let lm = fitq.get("lm_head.weight")?;
        if lm.shape[0] != self.vocab {
            return Err(format!(
                "lm_head rows {} disagree with vocab {}",
                lm.shape[0], self.vocab
            ));
        }
        for l in 0..self.n_layers {
            let p = format!("model.language_model.layers.{l}.");
            fitq.get(&format!("{p}input_layernorm.weight"))?;
            match self.residual {
                ResidualKind::HyperConn4 { .. } => {
                    fitq.get(&format!("{p}attn_hyper_connection.hc_norm.weight"))?;
                    fitq.get(&format!("{p}mlp_hyper_connection.hc_norm.weight"))?;
                }
                ResidualKind::RmsNorm => {}
            }
            match self.ffn {
                FfnKind::Moe { .. } => {
                    fitq.get(&format!("{p}mlp.gate.weight"))?;
                }
                FfnKind::DenseSwiGlu { .. } => {
                    fitq.get(&format!("{p}mlp.gate_proj.weight"))?;
                    fitq.get(&format!("{p}mlp.down_proj.weight"))?;
                }
            }
        }
        Ok(())
    }
}

impl ShardPlan {
    /// Build the shard plan for `rank` out of `tp` ranks.
    pub fn new(geom: &QwenGeom, tp: usize, rank: usize) -> Self {
        assert!(tp >= 1 && rank < tp, "rank {rank} must be < tp {tp}");
        let (vocab_start, vocab_end) = block_range(geom.vocab, geom.row_pad, tp, rank);

        let (gk0, gk1) = group_range(geom.gdn_key_heads, tp, rank);
        let v_per_k = geom.gdn_v_per_k();
        let gdn_key_heads = gk1 - gk0;
        let gdn_value_heads = gdn_key_heads * v_per_k;

        let (a0, a1) = group_range(geom.attn_heads, tp, rank);
        let attn_heads = a1 - a0;

        let (kv0, kv1) = if geom.attn_kv_heads.is_multiple_of(tp) {
            group_range(geom.attn_kv_heads, tp, rank)
        } else {
            (0, geom.attn_kv_heads)
        };

        let (expert_start, expert_end) = match geom.ffn {
            FfnKind::Moe { n_experts, .. } => group_range(n_experts, tp, rank),
            _ => (0, 0),
        };

        Self {
            tp,
            rank,
            vocab_start,
            vocab_end,
            gdn_key_heads,
            gdn_key_head_start: gk0,
            gdn_value_heads,
            gdn_value_head_start: gk0 * v_per_k,
            attn_heads,
            attn_head_start: a0,
            attn_kv_heads: kv1 - kv0,
            attn_kv_start: kv0,
            expert_start,
            expert_end,
        }
    }

    /// Row range of this rank's vocabulary shard.
    pub fn vocab_rows(&self) -> (usize, usize) {
        (self.vocab_start, self.vocab_end)
    }

    /// Rows of the GDN qkv projection owned by this rank.
    #[allow(dead_code)] // used by the dense/GDN kernel-wiring work
    pub fn gdn_qkv_rows(&self, geom: &QwenGeom) -> usize {
        (2 * self.gdn_key_heads + self.gdn_value_heads) * geom.gdn_head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_cfg() -> Value {
        serde_json::json!({
            "text_config": {
                "model_type": "qwen4_moe",
                "hidden_size": 2048, "num_hidden_layers": 40, "vocab_size": 248320,
                "hc_lowrank": 256,
                "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
                "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "num_experts": 256, "num_experts_per_tok": 8,
                "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
                "full_attention_interval": 4, "partial_rotary_factor": 0.25,
                "rope_parameters": {"rope_theta": 10000000.0}
            }
        })
    }

    fn flash_cfg() -> Value {
        serde_json::json!({
            "text_config": {
                "model_type": "qwen4_exp",
                "hidden_size": 2560, "num_hidden_layers": 48, "vocab_size": 262144,
                "hc_lowrank": 320,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "output_gate_type": "sigmoid",
                "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
                "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "num_experts": 512, "num_experts_per_tok": 10,
                "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640,
                "full_attention_interval": 4, "partial_rotary_factor": 0.25,
                "rope_parameters": {"rope_theta": 10000000.0}
            }
        })
    }

    fn qwen35_cfg() -> Value {
        serde_json::json!({
            "text_config": {
                "model_type": "qwen3_5",
                "hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 248320,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "output_gate_type": "swish",
                "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                "intermediate_size": 17408,
                "full_attention_interval": 4, "partial_rotary_factor": 0.25,
                "rope_parameters": {"rope_theta": 10000000.0}
            }
        })
    }

    #[test]
    fn parses_each_family() {
        let g = QwenGeom::from_config(&qwen4_cfg()).unwrap();
        assert!(matches!(g.residual, ResidualKind::HyperConn4 { rank: 256 }));
        assert!(matches!(
            g.ffn,
            FfnKind::Moe {
                n_experts: 256,
                top_k: 8,
                ..
            }
        ));
        assert!(matches!(
            g.attn_kind,
            AttnKind::Qsa {
                budget: 2048,
                idx_hq: 4,
                ..
            }
        ));
        assert_eq!(g.gdn_gate_act, GdnGateAct::Sigmoid);

        let f = QwenGeom::from_config(&flash_cfg()).unwrap();
        assert_eq!(f.gdn_v_per_k(), 3);
        assert!(matches!(
            f.ffn,
            FfnKind::Moe {
                n_experts: 512,
                top_k: 10,
                ..
            }
        ));

        let d = QwenGeom::from_config(&qwen35_cfg()).unwrap();
        assert_eq!(d.residual, ResidualKind::RmsNorm);
        assert_eq!(d.hc_streams, 1);
        assert!(matches!(d.ffn, FfnKind::DenseSwiGlu { inter: 17408 }));
        assert_eq!(d.attn_kind, AttnKind::DenseGqa);
        assert_eq!(d.gdn_gate_act, GdnGateAct::Silu);
        assert!(d.ple_layer.is_none());
    }

    #[test]
    fn rejects_unknown_family() {
        let cfg = serde_json::json!({"text_config": {"model_type": "llama"}});
        assert!(QwenGeom::from_config(&cfg).is_err());
    }

    #[test]
    fn vocab_blocks_cover_and_align() {
        for vocab in [248320usize, 262144, 248320] {
            for tp in [1, 2, 3] {
                let mut covered = 0;
                let mut prev = 0;
                for rank in 0..tp {
                    let (s, e) = block_range(vocab, 128, tp, rank);
                    assert_eq!(s, prev);
                    assert_eq!((e - s) % 128, 0);
                    prev = e;
                    covered += e - s;
                }
                assert_eq!(covered, vocab);
            }
        }
    }

    #[test]
    fn vocab_tp3_split_matches_spec() {
        // 248320 -> (647, 647, 646) * 128 on TP=3.
        let a = block_range(248320, 128, 3, 0);
        let b = block_range(248320, 128, 3, 1);
        let c = block_range(248320, 128, 3, 2);
        assert_eq!(a, (0, 647 * 128));
        assert_eq!(b, (647 * 128, 1294 * 128));
        assert_eq!(c, (1294 * 128, 248320));
    }

    #[test]
    fn gdn_head_groups_match_spec() {
        let g = QwenGeom::from_config(&qwen4_cfg()).unwrap();
        // 16 key heads on TP=3 -> (6, 5, 5), value heads x2 -> (12, 10, 10).
        let h: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&g, 3, r).gdn_key_heads)
            .collect();
        assert_eq!(h, [6, 5, 5]);
        let v: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&g, 3, r).gdn_value_heads)
            .collect();
        assert_eq!(v, [12, 10, 10]);
        // Every rank's qkv rows are a whole multiple of the head dim.
        for r in 0..3 {
            let p = ShardPlan::new(&g, 3, r);
            assert_eq!(p.gdn_qkv_rows(&g) % g.gdn_head_dim, 0);
        }
    }

    #[test]
    fn gdn_tp3_dims_match_spec() {
        // Flash-Next: 16/48 heads, v_per_k=3 -> (6,5,5) k = (18,15,15) v = (2304,1920,1920) dims.
        let g = QwenGeom::from_config(&flash_cfg()).unwrap();
        let dims: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&g, 3, r).gdn_key_heads * g.gdn_head_dim)
            .collect();
        assert_eq!(dims, [6 * 128, 5 * 128, 5 * 128]);
        let vdims: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&g, 3, r).gdn_value_heads * g.gdn_head_dim)
            .collect();
        assert_eq!(vdims, [18 * 128, 15 * 128, 15 * 128]);
    }

    #[test]
    fn kv_replicates_when_not_divisible() {
        // Qwen4 hkv=2 on TP=3 -> replicated (2, 2, 2).
        let g = QwenGeom::from_config(&qwen4_cfg()).unwrap();
        let kv: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&g, 3, r).attn_kv_heads)
            .collect();
        assert_eq!(kv, [2, 2, 2]);
        // Qwen4 hkv=2 on TP=2 -> split (1, 1).
        let kv2: Vec<usize> = (0..2)
            .map(|r| ShardPlan::new(&g, 2, r).attn_kv_heads)
            .collect();
        assert_eq!(kv2, [1, 1]);
        // 27B hkv=4 on TP=3 -> replicated (4, 4, 4).
        let d = QwenGeom::from_config(&qwen35_cfg()).unwrap();
        let kv3: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&d, 3, r).attn_kv_heads)
            .collect();
        assert_eq!(kv3, [4, 4, 4]);
    }

    #[test]
    fn attn_heads_divide_for_supported_tp() {
        let g = QwenGeom::from_config(&qwen4_cfg()).unwrap();
        assert_eq!(ShardPlan::new(&g, 2, 0).attn_heads, 8);
        let d = QwenGeom::from_config(&qwen35_cfg()).unwrap();
        assert_eq!(ShardPlan::new(&d, 3, 0).attn_heads, 8);
    }

    #[test]
    fn moe_mode_selection() {
        let g = QwenGeom::from_config(&qwen4_cfg()).unwrap();
        assert_eq!(g.moe_mode(2), MoeShardMode::IntraExpert);
        assert_eq!(g.moe_mode(3), MoeShardMode::OwnedExperts);
        let f = QwenGeom::from_config(&flash_cfg()).unwrap();
        assert_eq!(f.moe_mode(2), MoeShardMode::OwnedExperts);
        assert_eq!(f.moe_mode(3), MoeShardMode::OwnedExperts);
    }

    #[test]
    fn owned_expert_partitioning() {
        let g = QwenGeom::from_config(&qwen4_cfg()).unwrap();
        // 256 experts on TP=3 -> (86, 85, 85).
        let e: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&g, 3, r).expert_end - ShardPlan::new(&g, 3, r).expert_start)
            .collect();
        assert_eq!(e, [86, 85, 85]);
        let f = QwenGeom::from_config(&flash_cfg()).unwrap();
        // 512 experts on TP=3 -> (171, 171, 170).
        let ef: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&f, 3, r).expert_end - ShardPlan::new(&f, 3, r).expert_start)
            .collect();
        assert_eq!(ef, [171, 171, 170]);
    }

    #[test]
    fn dense_inter_splits_on_128() {
        assert_eq!(block_range(17408, 128, 2, 0), (0, 68 * 128));
        assert_eq!(block_range(17408, 128, 3, 0), (0, 46 * 128));
        assert_eq!(block_range(17408, 128, 3, 2).1, 17408);
    }
}

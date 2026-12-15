use std::path::Path;

use serde_json::Value;

use crate::fitq::{Fitq, RecordKind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualKind {
    HyperConn4 { rank: usize },
    RmsNorm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnKind {
    Qsa {
        budget: usize,
        idx_hq: usize,
        idx_dim: usize,
        idx_group: usize,
    },
    DenseGqa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    Moe {
        n_experts: usize,
        top_k: usize,
        moe_inter: usize,
        shared_inter: usize,
    },
    DenseSwiGlu {
        inter: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdnGateAct {
    Sigmoid,
    Silu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeShardMode {
    IntraExpert,
    OwnedExperts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlePlacement {
    Vram,
    HostMapped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleConfig {
    pub layer: usize,
    pub embed_dim: usize,
    pub n_heads: usize,
    pub n_shards: usize,
    pub shard_rows: usize,
    pub placement: PlePlacement,
}

#[derive(Clone, Debug)]
pub struct QwenGeom {
    pub model_type: String,
    pub tensor_prefix: String,
    pub n_layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub rms_norm_eps: f32,
    pub eos_token_id: u32,
    pub residual: ResidualKind,
    pub layer_is_full_attn: Vec<bool>,
    pub attn: AttnKind,
    pub hq: usize,
    pub hkv: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_theta: f32,
    pub gdn_hk: usize,
    pub gdn_hv: usize,
    pub gdn_d: usize,
    pub gdn_conv_k: usize,
    pub gdn_gate_act: GdnGateAct,
    pub ffn: FfnKind,
    pub ple: Option<PleConfig>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardPlan {
    pub tp: usize,
    pub rank: usize,
    pub vocab_start: usize,
    pub vocab_end: usize,
    pub hq_start: usize,
    pub hq_local: usize,
    pub hkv_start: usize,
    pub hkv_local: usize,
    pub kv_group_size: usize,
    pub gdn_hk_start: usize,
    pub gdn_hk_local: usize,
    pub gdn_hv_start: usize,
    pub gdn_hv_local: usize,
    pub moe_mode: MoeShardMode,
    pub expert_start: usize,
    pub expert_end: usize,
    pub dense_inter_start: usize,
    pub dense_inter_end: usize,
    pub ple_shard_start: usize,
    pub ple_shard_end: usize,
}

pub fn block_range(total: usize, pad: usize, tp: usize, rank: usize) -> (usize, usize) {
    assert!(tp >= 1 && rank < tp, "invalid rank {rank} for tp={tp}");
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

pub fn group_range(total: usize, tp: usize, rank: usize) -> (usize, usize) {
    assert!(tp >= 1 && rank < tp, "invalid rank {rank} for tp={tp}");
    let base = total / tp;
    let rem = total % tp;
    let start = base * rank + rank.min(rem);
    let end = start + base + usize::from(rank < rem);
    (start, end)
}

impl QwenGeom {
    pub fn from_config(cfg: &Value, ple_placement: PlePlacement) -> Result<Self, String> {
        let t = cfg.get("text_config").unwrap_or(cfg);
        let model_type = t
            .get("model_type")
            .and_then(Value::as_str)
            .or_else(|| cfg.get("model_type").and_then(Value::as_str))
            .ok_or("config.json: missing model_type")?
            .to_string();

        let req_usize = |k: &str| -> Result<usize, String> {
            t.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("config.json: missing or non-integer {k:?}"))
        };

        let is_qwen4 = matches!(
            model_type.as_str(),
            "qwen4_moe" | "qwen4_moe_text" | "qwen4_exp" | "qwen4_exp_text"
        );
        let is_qwen35 = matches!(
            model_type.as_str(),
            "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text"
        );
        if !is_qwen4 && !is_qwen35 {
            return Err(format!("unsupported model_type {model_type:?}"));
        }

        let hidden = req_usize("hidden_size")?;
        let n_layers = req_usize("num_hidden_layers")?;
        let vocab = req_usize("vocab_size")?;
        let rms_norm_eps = t
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let eos_token_id = t
            .get("eos_token_id")
            .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
            .unwrap_or(248_046) as u32;

        let residual = if is_qwen4 {
            ResidualKind::HyperConn4 {
                rank: req_usize("hc_lowrank")?,
            }
        } else {
            ResidualKind::RmsNorm
        };

        let gdn_hk = req_usize("linear_num_key_heads")?;
        let gdn_hv = req_usize("linear_num_value_heads")?;
        let gdn_d = req_usize("linear_value_head_dim")?;
        let gdn_conv_k = req_usize("linear_conv_kernel_dim")?;
        if gdn_hk == 0 || !gdn_hv.is_multiple_of(gdn_hk) {
            return Err(format!(
                "invalid GDN heads: hv={gdn_hv} not divisible by hk={gdn_hk}"
            ));
        }
        let gdn_gate_act = match t.get("output_gate_type").and_then(Value::as_str) {
            Some("sigmoid") => GdnGateAct::Sigmoid,
            Some("silu" | "swish") => GdnGateAct::Silu,
            Some(other) => return Err(format!("unsupported output_gate_type {other:?}")),
            None => {
                if is_qwen35 {
                    GdnGateAct::Silu
                } else {
                    GdnGateAct::Sigmoid
                }
            }
        };

        let hq = req_usize("num_attention_heads")?;
        let hkv = req_usize("num_key_value_heads")?;
        let head_dim = req_usize("head_dim")?;
        if hkv == 0 || !hq.is_multiple_of(hkv) {
            return Err(format!(
                "invalid attention heads: hq={hq} not divisible by hkv={hkv}"
            ));
        }

        let attn = if is_qwen4 {
            AttnKind::Qsa {
                budget: t
                    .get("indexer_budget")
                    .and_then(Value::as_u64)
                    .unwrap_or(2048) as usize,
                idx_hq: req_usize("indexer_n_heads")?,
                idx_dim: req_usize("indexer_head_dim")?,
                idx_group: t
                    .get("indexer_compress_ratio")
                    .and_then(Value::as_u64)
                    .unwrap_or(4) as usize,
            }
        } else {
            AttnKind::DenseGqa
        };

        let full_interval = t
            .get("full_attention_interval")
            .and_then(Value::as_u64)
            .unwrap_or(4) as usize;
        let layer_is_full_attn = if let Some(arr) = t.get("layer_types").and_then(Value::as_array) {
            if arr.len() != n_layers {
                return Err(format!(
                    "layer_types len {} != num_hidden_layers {n_layers}",
                    arr.len()
                ));
            }
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("full_attention") => Ok(true),
                    Some("linear_attention") => Ok(false),
                    other => Err(format!("unknown layer_type {other:?}")),
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..n_layers)
                .map(|l| full_interval > 0 && (l + 1).is_multiple_of(full_interval))
                .collect()
        };

        let ffn = match t.get("num_experts").and_then(Value::as_u64) {
            Some(e) if e > 0 => FfnKind::Moe {
                n_experts: e as usize,
                top_k: req_usize("num_experts_per_tok")?,
                moe_inter: req_usize("moe_intermediate_size")?,
                shared_inter: req_usize("shared_expert_intermediate_size")?,
            },
            _ => FfnKind::DenseSwiGlu {
                inter: req_usize("intermediate_size")?,
            },
        };

        let ple = if is_qwen4 {
            let ple_layer = t
                .get("ple_layer_ids")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
                .and_then(Value::as_u64)
                .map(|id| (id as usize).saturating_sub(1))
                .unwrap_or(1);
            let embed_dim = t
                .get("ple_embed_dim")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(hidden);
            let heads_per_ngram = t
                .get("heads_per_ngram")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(8);
            let ngram_size = t
                .get("ngram_size")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(3);
            let n_shards = t
                .get("split_ngram_parts")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .unwrap_or(128);
            Some(PleConfig {
                layer: ple_layer,
                embed_dim,
                n_heads: heads_per_ngram * ngram_size.saturating_sub(1).max(1),
                n_shards,
                shard_rows: 1_250_028,
                placement: ple_placement,
            })
        } else {
            None
        };

        let rope = t.get("rope_parameters").unwrap_or(t);
        let rope_theta = rope
            .get("rope_theta")
            .and_then(Value::as_f64)
            .unwrap_or(1e7) as f32;
        let partial_rotary = rope
            .get("partial_rotary_factor")
            .or_else(|| t.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .unwrap_or(0.25);
        let rotary_dim = ((head_dim as f64) * partial_rotary).round() as usize;

        Ok(Self {
            model_type,
            tensor_prefix: "model.language_model.".into(),
            n_layers,
            hidden,
            vocab,
            rms_norm_eps,
            eos_token_id,
            residual,
            layer_is_full_attn,
            attn,
            hq,
            hkv,
            head_dim,
            rotary_dim,
            rope_theta,
            gdn_hk,
            gdn_hv,
            gdn_d,
            gdn_conv_k,
            gdn_gate_act,
            ffn,
            ple,
        })
    }

    pub fn from_config_and_fitq(
        dir: &Path,
        fitq: &Fitq,
        ple_placement: PlePlacement,
    ) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let cfg: Value =
            serde_json::from_str(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
        let mut geom = Self::from_config(&cfg, ple_placement)?;

        let gen_cfg_path = dir.join("generation_config.json");
        if let Ok(gen_text) = std::fs::read_to_string(&gen_cfg_path)
            && let Ok(gen_cfg) = serde_json::from_str::<Value>(&gen_text)
            && let Some(eos) = gen_cfg
                .get("eos_token_id")
                .and_then(|v| v.as_u64().or_else(|| v.as_array()?.first()?.as_u64()))
        {
            geom.eos_token_id = eos as u32;
        }

        if fitq
            .tensors
            .contains_key("model.language_model.embed_tokens.weight")
        {
            geom.tensor_prefix = "model.language_model.".into();
        } else if fitq.tensors.contains_key("model.embed_tokens.weight") {
            geom.tensor_prefix = "model.".into();
        } else {
            return Err("FITQ missing embed_tokens.weight".into());
        }

        if let Some(ple) = &mut geom.ple {
            if let Some(found) = (0..geom.n_layers).find(|&l| {
                fitq.tensors.contains_key(&format!(
                    "{}layers.{l}.ple.conv1d.weight",
                    geom.tensor_prefix
                ))
            }) {
                ple.layer = found;
            }
            let sh0 = format!(
                "{}layers.{}.ple.ple_embedding.ngram_embedding.shard_0.weight",
                geom.tensor_prefix, ple.layer
            );
            if let Ok(rec) = fitq.get(&sh0) {
                ple.shard_rows = rec.shape[0];
            }
        }

        geom.validate(fitq)?;
        Ok(geom)
    }

    pub fn hc_streams(&self) -> usize {
        match self.residual {
            ResidualKind::HyperConn4 { .. } => 4,
            ResidualKind::RmsNorm => 1,
        }
    }

    pub fn hc_dim(&self) -> usize {
        self.hc_streams() * self.hidden
    }

    pub fn hc_rank(&self) -> usize {
        match self.residual {
            ResidualKind::HyperConn4 { rank } => rank,
            ResidualKind::RmsNorm => 0,
        }
    }

    pub fn is_full_attn(&self, l: usize) -> bool {
        self.layer_is_full_attn.get(l).copied().unwrap_or(false)
    }

    pub fn gdn_v_per_k(&self) -> usize {
        self.gdn_hv / self.gdn_hk
    }

    pub fn moe_mode(&self, tp: usize) -> MoeShardMode {
        let FfnKind::Moe {
            moe_inter,
            shared_inter,
            ..
        } = self.ffn
        else {
            return MoeShardMode::IntraExpert;
        };
        if tp == 1 || (moe_inter.is_multiple_of(128 * tp) && shared_inter.is_multiple_of(4 * tp)) {
            MoeShardMode::IntraExpert
        } else {
            MoeShardMode::OwnedExperts
        }
    }

    pub fn validate(&self, fitq: &Fitq) -> Result<(), String> {
        let p = &self.tensor_prefix;
        let emb = fitq.get(&format!("{p}embed_tokens.weight"))?;
        if emb.shape != [self.vocab, self.hidden] {
            return Err(format!(
                "embed_tokens shape {:?} != [{}, {}]",
                emb.shape, self.vocab, self.hidden
            ));
        }
        let lm = fitq.get("lm_head.weight")?;
        if lm.shape != [self.vocab, self.hidden] {
            return Err(format!(
                "lm_head shape {:?} != [{}, {}]",
                lm.shape, self.vocab, self.hidden
            ));
        }

        for l in 0..self.n_layers {
            let lp = format!("{p}layers.{l}.");
            match self.residual {
                ResidualKind::HyperConn4 { .. } => {
                    fitq.get(&format!("{lp}attn_hyper_connection.hc_norm.weight"))?;
                    fitq.get(&format!("{lp}mlp_hyper_connection.hc_norm.weight"))?;
                }
                ResidualKind::RmsNorm => {
                    fitq.get(&format!("{lp}input_layernorm.weight"))?;
                    fitq.get(&format!("{lp}post_attention_layernorm.weight"))?;
                }
            }
            if self.is_full_attn(l) {
                fitq.get(&format!("{lp}self_attn.q_proj.weight"))?;
                fitq.get(&format!("{lp}self_attn.o_proj.weight"))?;
            } else {
                fitq.get(&format!("{lp}linear_attn.in_proj_qkv.weight"))?;
                fitq.get(&format!("{lp}linear_attn.out_proj.weight"))?;
            }
            match self.ffn {
                FfnKind::Moe { .. } => {
                    fitq.get(&format!("{lp}mlp.gate.weight"))?;
                }
                FfnKind::DenseSwiGlu { .. } => {
                    fitq.get(&format!("{lp}mlp.gate_proj.weight"))?;
                    fitq.get(&format!("{lp}mlp.up_proj.weight"))?;
                    fitq.get(&format!("{lp}mlp.down_proj.weight"))?;
                }
            }
        }
        Ok(())
    }

    pub fn validate_tp(&self, fitq: &Fitq, tp: usize, plans: &[ShardPlan]) -> Result<(), String> {
        if !(1..=3).contains(&tp) || plans.len() != tp {
            return Err(format!("unsupported TP={tp} (must be 1, 2, or 3)"));
        }
        let check_col_cut = |name: &str, c0: usize, c1: usize| -> Result<(), String> {
            let rec = fitq.get(name)?;
            let rot_in = match &rec.kind {
                RecordKind::Plain8 { rot_in, .. } | RecordKind::Packed { rot_in, .. } => *rot_in,
                _ => return Ok(()),
            };
            if rot_in > 1 && (!c0.is_multiple_of(rot_in) || !(c1 - c0).is_multiple_of(rot_in)) {
                return Err(format!(
                    "{name}: TP={tp} column cut [{c0}..{c1}] crosses FITQ rot_in={rot_in} boundary"
                ));
            }
            Ok(())
        };

        let p = &self.tensor_prefix;
        let first_gdn = (0..self.n_layers).find(|&l| !self.is_full_attn(l));
        let first_full = (0..self.n_layers).find(|&l| self.is_full_attn(l));

        for plan in plans {
            if let Some(l) = first_gdn {
                let v0 = plan.gdn_hv_start * self.gdn_d;
                let v1 = v0 + plan.gdn_hv_local * self.gdn_d;
                check_col_cut(
                    &format!("{p}layers.{l}.linear_attn.out_proj.weight"),
                    v0,
                    v1,
                )?;
            }
            if let Some(l) = first_full {
                let o0 = plan.hq_start * self.head_dim;
                let o1 = o0 + plan.hq_local * self.head_dim;
                check_col_cut(&format!("{p}layers.{l}.self_attn.o_proj.weight"), o0, o1)?;
            }
            match self.ffn {
                FfnKind::Moe { moe_inter, .. } => {
                    if plan.moe_mode == MoeShardMode::IntraExpert {
                        let i_loc = moe_inter / tp;
                        let i0 = plan.rank * i_loc;
                        check_col_cut(&format!("{p}layers.0.mlp.experts.0.down"), i0, i0 + i_loc)?;
                    }
                }
                FfnKind::DenseSwiGlu { .. } => {
                    check_col_cut(
                        &format!("{p}layers.0.mlp.down_proj.weight"),
                        plan.dense_inter_start,
                        plan.dense_inter_end,
                    )?;
                }
            }
        }
        Ok(())
    }
}

impl ShardPlan {
    pub fn new(geom: &QwenGeom, tp: usize, rank: usize) -> Result<Self, String> {
        Self::with_moe_mode(geom, tp, rank, geom.moe_mode(tp))
    }

    pub fn with_moe_mode(
        geom: &QwenGeom,
        tp: usize,
        rank: usize,
        moe_mode: MoeShardMode,
    ) -> Result<Self, String> {
        if !(1..=3).contains(&tp) {
            return Err(format!("TP={tp} unsupported (expected 1, 2, or 3)"));
        }
        if rank >= tp {
            return Err(format!("rank {rank} out of range for TP={tp}"));
        }
        if !geom.hq.is_multiple_of(tp) {
            return Err(format!(
                "attention heads ({}) not divisible by TP={tp}",
                geom.hq
            ));
        }

        let (vocab_start, vocab_end) = block_range(geom.vocab, 128, tp, rank);
        let hq_local = geom.hq / tp;
        let hq_start = rank * hq_local;
        let kv_group_size = geom.hq / geom.hkv;
        let (hkv_start, hkv_end) = if geom.hkv.is_multiple_of(tp) {
            group_range(geom.hkv, tp, rank)
        } else {
            (0, geom.hkv)
        };

        let (gk0, gk1) = group_range(geom.gdn_hk, tp, rank);
        let v_per_k = geom.gdn_v_per_k();

        let (expert_start, expert_end) = match geom.ffn {
            FfnKind::Moe { n_experts, .. } => match moe_mode {
                MoeShardMode::IntraExpert => (0, n_experts),
                MoeShardMode::OwnedExperts => group_range(n_experts, tp, rank),
            },
            FfnKind::DenseSwiGlu { .. } => (0, 0),
        };

        let (dense_inter_start, dense_inter_end) = match geom.ffn {
            FfnKind::DenseSwiGlu { inter } => block_range(inter, 128, tp, rank),
            FfnKind::Moe { .. } => (0, 0),
        };

        let (ple_shard_start, ple_shard_end) = match geom.ple {
            Some(ple) => match ple.placement {
                PlePlacement::Vram => group_range(ple.n_shards, tp, rank),
                PlePlacement::HostMapped => (0, ple.n_shards),
            },
            None => (0, 0),
        };

        Ok(Self {
            tp,
            rank,
            vocab_start,
            vocab_end,
            hq_start,
            hq_local,
            hkv_start,
            hkv_local: hkv_end - hkv_start,
            kv_group_size,
            gdn_hk_start: gk0,
            gdn_hk_local: gk1 - gk0,
            gdn_hv_start: gk0 * v_per_k,
            gdn_hv_local: (gk1 - gk0) * v_per_k,
            moe_mode,
            expert_start,
            expert_end,
            dense_inter_start,
            dense_inter_end,
            ple_shard_start,
            ple_shard_end,
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab_end - self.vocab_start
    }

    pub fn dense_inter_len(&self) -> usize {
        self.dense_inter_end - self.dense_inter_start
    }

    pub fn gdn_conv_dim(&self, geom: &QwenGeom) -> usize {
        (2 * self.gdn_hk_local + self.gdn_hv_local) * geom.gdn_d
    }

    pub fn gdn_qkvz_dim(&self, geom: &QwenGeom) -> usize {
        self.gdn_conv_dim(geom) + self.gdn_hv_local * geom.gdn_d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen4_cfg() -> Value {
        serde_json::json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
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
                "ple_layer_ids": [2], "ple_embed_dim": 2048, "heads_per_ngram": 8,
                "ngram_size": 3, "split_ngram_parts": 128,
                "full_attention_interval": 4, "partial_rotary_factor": 0.25,
                "rope_parameters": {"rope_theta": 10000000.0}
            }
        })
    }

    fn flash_cfg() -> Value {
        serde_json::json!({
            "text_config": {
                "model_type": "qwen4_exp_text",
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
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 5120, "num_hidden_layers": 64, "vocab_size": 248320,
                "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256,
                "intermediate_size": 17408,
                "full_attention_interval": 4,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
            }
        })
    }

    #[test]
    fn parses_all_three_families() {
        let q4 = QwenGeom::from_config(&qwen4_cfg(), PlePlacement::Vram).unwrap();
        assert_eq!(q4.residual, ResidualKind::HyperConn4 { rank: 256 });
        assert_eq!(q4.hc_dim(), 8192);
        assert_eq!(q4.gdn_gate_act, GdnGateAct::Sigmoid);
        assert_eq!(q4.ple.unwrap().layer, 1);
        assert_eq!(q4.rotary_dim, 64);
        assert!(matches!(
            q4.ffn,
            FfnKind::Moe {
                n_experts: 256,
                top_k: 8,
                ..
            }
        ));

        let fl = QwenGeom::from_config(&flash_cfg(), PlePlacement::HostMapped).unwrap();
        assert_eq!(fl.residual, ResidualKind::HyperConn4 { rank: 320 });
        assert_eq!(fl.hc_dim(), 10240);
        assert_eq!(fl.gdn_v_per_k(), 3);
        assert_eq!(fl.ple.unwrap().placement, PlePlacement::HostMapped);

        let q35 = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::Vram).unwrap();
        assert_eq!(q35.residual, ResidualKind::RmsNorm);
        assert_eq!(q35.hc_dim(), 5120);
        assert_eq!(q35.attn, AttnKind::DenseGqa);
        assert_eq!(q35.gdn_gate_act, GdnGateAct::Silu);
        assert_eq!(q35.ffn, FfnKind::DenseSwiGlu { inter: 17408 });
        assert!(q35.ple.is_none());
    }

    #[test]
    fn rejects_unknown_family_and_non_divisible_hq() {
        let bad = serde_json::json!({"text_config": {"model_type": "llama"}});
        assert!(QwenGeom::from_config(&bad, PlePlacement::Vram).is_err());

        let q4 = QwenGeom::from_config(&qwen4_cfg(), PlePlacement::Vram).unwrap();
        assert!(ShardPlan::new(&q4, 1, 0).is_ok());
        assert!(ShardPlan::new(&q4, 2, 1).is_ok());
        assert!(ShardPlan::new(&q4, 3, 0).is_err());
        assert!(ShardPlan::new(&q4, 4, 0).is_err());
    }

    #[test]
    fn vocab_and_dense_inter_splits_align_on_128() {
        for vocab in [248_320usize, 262_144] {
            for tp in [1, 2, 3] {
                let mut prev = 0;
                for r in 0..tp {
                    let (s, e) = block_range(vocab, 128, tp, r);
                    assert_eq!(s, prev);
                    assert!((e - s).is_multiple_of(128));
                    prev = e;
                }
                assert_eq!(prev, vocab);
            }
        }
        assert_eq!(block_range(248_320, 128, 3, 0), (0, 647 * 128));
        assert_eq!(block_range(248_320, 128, 3, 1), (647 * 128, 1294 * 128));
        assert_eq!(block_range(248_320, 128, 3, 2), (1294 * 128, 248_320));

        let q35 = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::Vram).unwrap();
        let lens: Vec<usize> = (0..3)
            .map(|r| ShardPlan::new(&q35, 3, r).unwrap().dense_inter_len())
            .collect();
        assert_eq!(lens, [46 * 128, 45 * 128, 45 * 128]);
    }

    #[test]
    fn flash_and_27b_tp3_sharding_matches_spec() {
        let fl = QwenGeom::from_config(&flash_cfg(), PlePlacement::Vram).unwrap();
        let plans: Vec<_> = (0..3).map(|r| ShardPlan::new(&fl, 3, r).unwrap()).collect();
        assert_eq!(
            plans.iter().map(|p| p.gdn_hk_local).collect::<Vec<_>>(),
            [6, 5, 5]
        );
        assert_eq!(
            plans.iter().map(|p| p.gdn_hv_local).collect::<Vec<_>>(),
            [18, 15, 15]
        );
        assert_eq!(
            plans
                .iter()
                .map(|p| p.gdn_hv_local * fl.gdn_d)
                .collect::<Vec<_>>(),
            [2304, 1920, 1920]
        );
        assert_eq!(
            plans.iter().map(|p| p.hkv_local).collect::<Vec<_>>(),
            [2, 2, 2]
        );
        assert_eq!(
            plans
                .iter()
                .map(|p| p.expert_end - p.expert_start)
                .collect::<Vec<_>>(),
            [171, 171, 170]
        );
        assert!(
            plans
                .iter()
                .all(|p| p.moe_mode == MoeShardMode::OwnedExperts)
        );

        let q35 = QwenGeom::from_config(&qwen35_cfg(), PlePlacement::Vram).unwrap();
        let p35: Vec<_> = (0..3)
            .map(|r| ShardPlan::new(&q35, 3, r).unwrap())
            .collect();
        assert_eq!(
            p35.iter().map(|p| p.hq_local).collect::<Vec<_>>(),
            [8, 8, 8]
        );
        assert_eq!(
            p35.iter().map(|p| p.hkv_local).collect::<Vec<_>>(),
            [4, 4, 4]
        );
        assert_eq!(p35[0].kv_group_size, 6);
        assert_eq!(p35[1].hq_start / p35[1].kv_group_size - p35[1].hkv_start, 1);
        assert_eq!(
            (p35[1].hq_start + 4) / p35[1].kv_group_size - p35[1].hkv_start,
            2
        );
    }

    #[test]
    fn moe_mode_and_ple_host_placement() {
        let q4 = QwenGeom::from_config(&qwen4_cfg(), PlePlacement::HostMapped).unwrap();
        assert_eq!(q4.moe_mode(1), MoeShardMode::IntraExpert);
        assert_eq!(q4.moe_mode(2), MoeShardMode::IntraExpert);
        assert_eq!(q4.moe_mode(3), MoeShardMode::OwnedExperts);
        let p = ShardPlan::new(&q4, 2, 1).unwrap();
        assert_eq!((p.ple_shard_start, p.ple_shard_end), (0, 128));

        let fl = QwenGeom::from_config(&flash_cfg(), PlePlacement::Vram).unwrap();
        assert_eq!(fl.moe_mode(1), MoeShardMode::IntraExpert);
        assert_eq!(fl.moe_mode(2), MoeShardMode::OwnedExperts);
        assert_eq!(fl.moe_mode(3), MoeShardMode::OwnedExperts);
        let pv: Vec<_> = (0..3)
            .map(|r| {
                let p = ShardPlan::new(&fl, 3, r).unwrap();
                p.ple_shard_end - p.ple_shard_start
            })
            .collect();
        assert_eq!(pv, [43, 43, 42]);
    }
}

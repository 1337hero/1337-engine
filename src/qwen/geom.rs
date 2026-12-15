use std::path::Path;

use serde_json::Value;

use crate::fitq::{Fitq, RecordKind};

/// Shape contract of the HIP kernels. The kernels trade generality for fixed
/// shared-memory tiles and warp-wide reductions, so a geometry outside these
/// limits cannot execute correctly; `validate_kernel_contract` rejects it up front.
pub const QSA_HEAD_DIM: usize = 256;
pub const QSA_MAX_ROTARY: usize = 128;
pub const GDN_HEAD_DIM: usize = 128;
pub const IDX_HEADS: usize = 4;
pub const IDX_DIM: usize = 128;
pub const IDX_GROUP: usize = 4;
/// `k_fitq_qsa_idx_topk` and `k_fitq_qsa_attn_sparse` address `sel[b * IDX_SEL_STRIDE + i]`.
pub const IDX_SEL_STRIDE: usize = 512;
pub const IDX_ROPE_THETA: f32 = 1e7;
/// `k_fitq_moe_route` holds one partial per 32-thread wave: 16 waves per block.
pub const MOE_MAX_EXPERTS: usize = 512;
/// `k_fitq_moe_route` selects into 16-slot shared arrays.
pub const MOE_MAX_TOP_K: usize = 16;
/// `k_fitq_moe_swiglu_had_quant` stages `2 * inter_local` floats in `sh[2048]`.
pub const MOE_MAX_INTER_LOCAL: usize = 1024;
/// `k_fitq_hc_lora_act_quant` and `k_fitq_hc_up_combine` stage `hc_rank` in `sh[512]`.
pub const HC_MAX_RANK: usize = 512;
/// Every kernel reduces along 128-aligned hidden rows (`k_fitq_moe_down_unrot_reduce` grid).
pub const HIDDEN_ALIGN: usize = 128;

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

/// Indexer groups a token budget selects. The kernels size every selection row to
/// this many slots, so the CPU oracle must round the same way.
pub fn idx_budget_groups(budget: usize, group: usize) -> usize {
    budget.div_ceil(group)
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

    /// Reject geometries the HIP kernels cannot execute: their shape limits are
    /// compile-time constants, not runtime parameters.
    pub fn validate_kernel_contract(&self) -> Result<(), String> {
        if self.head_dim != QSA_HEAD_DIM {
            return Err(format!(
                "head_dim {} != {}: QSA kernels stride heads by {}",
                self.head_dim, QSA_HEAD_DIM, QSA_HEAD_DIM
            ));
        }
        if self.rotary_dim == 0
            || self.rotary_dim > QSA_MAX_ROTARY
            || !self.rotary_dim.is_multiple_of(2)
        {
            return Err(format!(
                "rotary_dim {} must be even and in 2..={}",
                self.rotary_dim, QSA_MAX_ROTARY
            ));
        }
        if !self.hidden.is_multiple_of(HIDDEN_ALIGN) {
            return Err(format!(
                "hidden {} must be a multiple of {HIDDEN_ALIGN}",
                self.hidden
            ));
        }
        if self.gdn_d != GDN_HEAD_DIM {
            return Err(format!(
                "linear_value_head_dim {} != {GDN_HEAD_DIM}: GDN kernels reduce over {GDN_HEAD_DIM}",
                self.gdn_d
            ));
        }
        if let ResidualKind::HyperConn4 { rank } = self.residual
            && rank > HC_MAX_RANK
        {
            return Err(format!(
                "hc_lowrank {rank} > {HC_MAX_RANK} (shared-memory tile)"
            ));
        }
        match self.attn {
            AttnKind::Qsa {
                budget,
                idx_hq,
                idx_dim,
                idx_group,
            } => {
                if idx_hq != IDX_HEADS || idx_dim != IDX_DIM || idx_group != IDX_GROUP {
                    return Err(format!(
                        "indexer {idx_hq}x{idx_dim} over {idx_group}-token groups: kernels require {IDX_HEADS}x{IDX_DIM} over {IDX_GROUP}"
                    ));
                }
                if self.rope_theta != IDX_ROPE_THETA {
                    return Err(format!(
                        "rope_theta {} != {IDX_ROPE_THETA}: the indexer rotation is hardcoded",
                        self.rope_theta
                    ));
                }
                let groups = idx_budget_groups(budget, idx_group);
                if groups > IDX_SEL_STRIDE {
                    return Err(format!(
                        "indexer budget {budget} gives {groups} groups > {IDX_SEL_STRIDE} selection slots"
                    ));
                }
            }
            AttnKind::DenseGqa => {}
        }
        if let FfnKind::Moe {
            n_experts,
            top_k,
            moe_inter,
            shared_inter,
        } = self.ffn
        {
            if n_experts > MOE_MAX_EXPERTS {
                return Err(format!(
                    "num_experts {n_experts} > {MOE_MAX_EXPERTS} (routing block wave bound)"
                ));
            }
            if top_k > MOE_MAX_TOP_K {
                return Err(format!("num_experts_per_tok {top_k} > {MOE_MAX_TOP_K}"));
            }
            if moe_inter > MOE_MAX_INTER_LOCAL {
                return Err(format!(
                    "moe_intermediate_size {moe_inter} > {MOE_MAX_INTER_LOCAL} (shared-memory tile)"
                ));
            }
            if !moe_inter.is_multiple_of(HIDDEN_ALIGN) {
                return Err(format!(
                    "moe_intermediate_size {moe_inter} must be a multiple of {HIDDEN_ALIGN}"
                ));
            }
            if !shared_inter.is_multiple_of(HIDDEN_ALIGN) {
                return Err(format!(
                    "shared_expert_intermediate_size {shared_inter} must be a multiple of {HIDDEN_ALIGN}"
                ));
            }
        }
        Ok(())
    }

    pub fn validate(&self, fitq: &Fitq) -> Result<(), String> {
        self.validate_kernel_contract()?;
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

        let check_row_cut = |name: &str, r0: usize, r1: usize| -> Result<(), String> {
            let rec = fitq.get(name)?;
            let rot_out = match &rec.kind {
                RecordKind::Plain8 { rot_out, .. } | RecordKind::Packed { rot_out, .. } => *rot_out,
                _ => return Ok(()),
            };
            if rot_out > 1 && (!r0.is_multiple_of(rot_out) || !(r1 - r0).is_multiple_of(rot_out)) {
                return Err(format!(
                    "{name}: TP={tp} row cut [{r0}..{r1}] crosses FITQ rot_out={rot_out} boundary"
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
                let kv0 = plan.hkv_start * self.head_dim;
                let kv1 = kv0 + plan.hkv_local * self.head_dim;
                check_row_cut(&format!("{p}layers.{l}.self_attn.k_proj.weight"), kv0, kv1)?;
                check_row_cut(&format!("{p}layers.{l}.self_attn.v_proj.weight"), kv0, kv1)?;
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

mod forward;
mod math;

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use serde_json::{Value, json};

use crate::chat::ChatTemplate;
use crate::fitq::Fitq;
use crate::qwen::geom::{AttnKind, PlePlacement, QwenGeom};
use crate::tokenizer::Tokenizer;

use forward::{Perturb, Tap, forward};
use math::{Mat, argsort_desc, f32_to_f16_rne_bits, linear};

const QSA_DETAIL_LAYER: usize = 3;
const PARITY_DECODE_STEPS: usize = 20;
const TOP_N: usize = 10;

const QSA_BODY: &str = "The GPU inference engine loads the model file once at startup and memory-maps it so that \
weights stream directly from disk during the first forward pass. Each transformer layer \
contains a hyper-connection block that mixes four residual streams, an attention block \
that either runs a gated delta network recurrence or a grouped-query attention head with \
a sparse indexer, and a mixture-of-experts feed-forward network that routes every token \
to eight of two hundred fifty-six experts. The sparse indexer compresses the key history \
into groups of four tokens, scores every completed group against the current query with a \
rectified dot product, and keeps only the highest-scoring groups within a fixed token \
budget, which lets attention stay flat in latency as the context grows. Position encoding \
uses rotary embeddings on the first sixty-four dimensions of each head with a large base, \
and the cache stores compressed keys in half precision to bound memory. During decoding \
the engine verifies a block of draft tokens in parallel, commits the accepted prefix, and \
rolls back any speculative state so the next step continues exactly where the accepted \
tokens end. Benchmarks record prompt throughput and token latency separately, hold the \
sampling temperature and seed fixed across arms, and compare builds only under an agreed \
protocol so that measured differences reflect real kernel changes. ";

enum Blob {
    F32(Vec<f32>),
    F16(Vec<u16>),
    I32(Vec<i32>),
}

impl Blob {
    fn extension(&self) -> &'static str {
        match self {
            Blob::F32(_) => "f32",
            Blob::F16(_) => "f16",
            Blob::I32(_) => "i32",
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Blob::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Blob::F16(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Blob::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        }
    }
}

#[derive(Default)]
struct Dumps(BTreeMap<String, Blob>);

impl Dumps {
    fn put(&mut self, name: impl Into<String>, blob: Blob) {
        self.0.insert(name.into(), blob);
    }

    fn f32(&mut self, name: impl Into<String>, v: &[f32]) {
        self.put(name, Blob::F32(v.to_vec()));
    }

    fn write(&self, dir: &Path, meta: &Value) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        for (name, blob) in &self.0 {
            let path = dir.join(format!("{name}.{}", blob.extension()));
            fs::write(&path, blob.bytes()).map_err(|e| format!("write {}: {e}", path.display()))?;
        }
        let path = dir.join("meta.json");
        fs::write(&path, meta.to_string()).map_err(|e| format!("write {}: {e}", path.display()))
    }
}

fn chat_ids(chat: &ChatTemplate, tok: &Tokenizer, content: &str) -> Result<Vec<u32>, String> {
    let msgs = json!([{"role": "user", "content": content}]);
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("enable_thinking".into(), Value::Bool(false));
    chat.encode(tok, &msgs, None, &kwargs)
}

fn qsa_prompt_ids(
    chat: &ChatTemplate,
    tok: &Tokenizer,
    n_tokens: usize,
) -> Result<Vec<u32>, String> {
    let per = chat_ids(chat, tok, QSA_BODY)?.len().max(1);
    let mut reps = n_tokens / per + 1;
    loop {
        let mut ids = chat_ids(chat, tok, &QSA_BODY.repeat(reps))?;
        if ids.len() >= n_tokens {
            ids.truncate(n_tokens);
            return Ok(ids);
        }
        reps += 1;
    }
}

fn lm_head(fq: &Fitq, geom: &QwenGeom, final_mix: &Mat, first_row: usize) -> Result<Mat, String> {
    let w = fq.decode_unrotated_f32("lm_head.weight")?;
    let w =
        Mat::from_vec(geom.vocab, final_mix.cols, w).map_err(|e| format!("lm_head.weight: {e}"))?;
    Ok(linear(&final_mix.tail_rows(first_row), &w))
}

fn top_n(logits: &[f32]) -> Vec<(u32, f32)> {
    argsort_desc(logits)
        .into_iter()
        .take(TOP_N)
        .map(|i| {
            let id = u32::try_from(i).expect("vocab index exceeds u32::MAX");
            (id, logits[i])
        })
        .collect()
}

fn open(dir: &Path) -> Result<(Fitq, QwenGeom, Tokenizer, ChatTemplate), String> {
    let fq = Fitq::open(dir)?;
    let geom = QwenGeom::from_config_and_fitq(dir, &fq, PlePlacement::Vram)?;
    let tok = Tokenizer::from_model_dir(dir)?;
    let chat = ChatTemplate::from_model_dir(dir)?;
    Ok((fq, geom, tok, chat))
}

fn check_len(ids: &[u32], min: usize) -> Result<(), String> {
    if ids.len() < min || i32::try_from(ids.len()).is_err() {
        return Err(format!(
            "prompt has {} tokens, need {min}..={}",
            ids.len(),
            i32::MAX
        ));
    }
    Ok(())
}

#[cfg_attr(not(test), allow(dead_code))]
pub struct ParityOutput {
    pub checkpoints: BTreeMap<String, Vec<f32>>,
    pub logits: Vec<f32>,
    pub top1: u32,
}

/// CPU reference forward pass returning the same checkpoint keys as
/// `QwenEngine::forward_chunk` (`embed`, `layer_{l}_after_ple`, `layer_{l}_after_attn`,
/// `layer_{l}`, `final_mix`) plus the last-token logits and argmax token id.
#[cfg_attr(not(test), allow(dead_code))]
pub fn forward_parity(dir: &Path, ids: &[u32]) -> Result<ParityOutput, String> {
    check_len(ids, 1)?;
    let fq = Fitq::open(dir)?;
    let geom = QwenGeom::from_config_and_fitq(dir, &fq, PlePlacement::Vram)?;
    let mut checkpoints = BTreeMap::<String, Vec<f32>>::new();
    let final_mix = forward(&fq, &geom, ids, None, &mut |tap| match tap {
        Tap::Embed { hidden } => {
            checkpoints.insert("embed".into(), hidden.data.clone());
        }
        Tap::AfterPle { layer, hidden } => {
            checkpoints.insert(format!("layer_{layer}_after_ple"), hidden.data.clone());
        }
        Tap::AfterAttn { layer, hidden } if layer == 0 || geom.is_full_attn(layer) => {
            checkpoints.insert(format!("layer_{layer}_after_attn"), hidden.data.clone());
        }
        Tap::LayerDone { layer, hidden }
            if matches!(layer, 0 | 1 | 2 | 3 | 19) || layer + 1 == geom.n_layers =>
        {
            checkpoints.insert(format!("layer_{layer}"), hidden.data.clone());
        }
        _ => {}
    })?;
    checkpoints.insert("final_mix".into(), final_mix.data.clone());
    let logits_mat = lm_head(&fq, &geom, &final_mix, ids.len() - 1)?;
    let logits = logits_mat.last_row().to_vec();
    let top1 = top_n(&logits)
        .first()
        .map(|&(id, _)| id)
        .ok_or_else(|| "empty logits".to_string())?;
    Ok(ParityOutput {
        checkpoints,
        logits,
        top1,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QsaMode {
    Full,
    Parity,
}

impl QsaMode {
    pub fn default_tokens(self) -> usize {
        match self {
            QsaMode::Full => 6000,
            QsaMode::Parity => 4110,
        }
    }

    pub fn min_tokens(self) -> usize {
        match self {
            QsaMode::Full => 1,
            QsaMode::Parity => PARITY_DECODE_STEPS + 1,
        }
    }
}

impl FromStr for QsaMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "full" => Ok(QsaMode::Full),
            "parity" => Ok(QsaMode::Parity),
            _ => Err(format!("unknown QSA oracle mode {s:?} (full | parity)")),
        }
    }
}

impl fmt::Display for QsaMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            QsaMode::Full => "full",
            QsaMode::Parity => "parity",
        })
    }
}

#[derive(Debug, PartialEq)]
pub struct QsaOptions {
    pub mode: QsaMode,
    pub n_tokens: usize,
    pub out: PathBuf,
    pub perturb: Option<f32>,
}

fn group_id_to_i32(g: u32) -> i32 {
    i32::try_from(g).expect("group index exceeds i32::MAX")
}

pub fn run_qsa(dir: &Path, opts: &QsaOptions) -> Result<(), String> {
    let start = Instant::now();
    let (fq, geom, tok, chat) = open(dir)?;
    let AttnKind::Qsa {
        budget: idx_budget,
        idx_dim,
        idx_group,
        ..
    } = geom.attn
    else {
        return Err(format!(
            "qsa-oracle requires a QSA model, got {} ({:?})",
            geom.model_type, geom.attn
        ));
    };
    let idx_budget_groups = idx_budget / idx_group;
    let ids = qsa_prompt_ids(&chat, &tok, opts.n_tokens)?;
    check_len(&ids, opts.mode.min_tokens())?;
    let t_len = ids.len();
    let parity_pos0 = t_len.saturating_sub(PARITY_DECODE_STEPS);
    println!("mode={} tokens={t_len}", opts.mode);

    let mut dumps = Dumps::default();
    let perturb = opts
        .perturb
        .filter(|&p| p > 0.0)
        .map(|rel_rms| Perturb { rel_rms });
    let final_mix = forward(&fq, &geom, &ids, perturb, &mut |tap| match tap {
        Tap::Indexer { layer, sel } => {
            let last = &sel.groups[t_len - 1];
            println!("layer {layer}: last-pos selected groups={}", last.len());
            let mut row: Vec<i32> = last.iter().copied().map(group_id_to_i32).collect();
            row.resize(idx_budget_groups, -1);
            dumps.put(format!("layer{layer}_topk_groups_last"), Blob::I32(row));
            let kc: Vec<u16> = sel
                .kc
                .data
                .iter()
                .map(|&v| f32_to_f16_rne_bits(v))
                .collect();
            println!("layer {layer} idx_kc shape (1, {}, {idx_dim})", sel.kc.rows);
            if layer == QSA_DETAIL_LAYER {
                let topk: Vec<i32> = (0..t_len).flat_map(|t| sel.token_row(t)).collect();
                let groups: Vec<i32> = sel
                    .groups
                    .iter()
                    .flat_map(|g| {
                        let mut row: Vec<i32> = g.iter().copied().map(group_id_to_i32).collect();
                        row.resize(idx_budget_groups, -1);
                        row
                    })
                    .collect();
                if opts.mode == QsaMode::Parity {
                    let width = idx_budget + idx_group - 1;
                    dumps.put(
                        "parity_topk",
                        Blob::I32(topk[parity_pos0 * width..].to_vec()),
                    );
                }
                dumps.put("layer3_topk", Blob::I32(topk));
                dumps.put("layer3_topk_groups", Blob::I32(groups));
                dumps.put("layer3_idx_kc", Blob::F16(kc.clone()));
            }
            dumps.put(format!("layer{layer}_idx_kc"), Blob::F16(kc));
        }
        Tap::QsaAttnOut { layer, out } if layer == QSA_DETAIL_LAYER => {
            dumps.f32("layer3_attn_out", &out.data);
            if opts.mode == QsaMode::Parity {
                dumps.f32("parity_attn", &out.tail_rows(parity_pos0).data);
            }
        }
        Tap::AfterAttn { layer, hidden } => {
            if let (Some(p), QSA_DETAIL_LAYER) = (perturb, layer) {
                println!(
                    "perturbed hidden after layer {layer}: rel rms {}",
                    p.rel_rms
                );
            }
            if layer == QSA_DETAIL_LAYER {
                dumps.f32("layer3_after_attn", &hidden.data);
            }
            if geom.is_full_attn(layer) {
                dumps.f32(format!("layer{layer}_after_attn_last"), hidden.last_row());
            }
        }
        Tap::LayerDone { layer, .. }
            if [0, QSA_DETAIL_LAYER, geom.n_layers - 1].contains(&layer) =>
        {
            println!("L{layer:02} done ({:.1}s)", start.elapsed().as_secs_f64());
        }
        _ => {}
    })?;

    let head_rows = match opts.mode {
        QsaMode::Full => t_len - 1,
        QsaMode::Parity => parity_pos0,
    };
    let logits = lm_head(&fq, &geom, &final_mix, head_rows)?;
    dumps.f32("logits_last", logits.last_row());
    let mut meta = json!({
        "mode": opts.mode.to_string(),
        "n_tokens": t_len,
        "ids": ids,
        "qsa_layers": (0..geom.n_layers).filter(|&l| geom.is_full_attn(l)).collect::<Vec<_>>(),
        "budget": idx_budget,
        "group": idx_group,
        "n_groups_budget": idx_budget_groups,
        "head_dim": idx_dim,
    });
    if opts.mode == QsaMode::Parity {
        let tops: Vec<Vec<(u32, f32)>> = (0..logits.rows).map(|r| top_n(logits.row(r))).collect();
        let ids_out = tops
            .iter()
            .flatten()
            .map(|&(id, _)| i32::try_from(id).expect("token id exceeds i32::MAX"))
            .collect();
        let vals_out = tops.iter().flatten().map(|&(_, v)| v).collect();
        dumps.put("parity_top10_ids", Blob::I32(ids_out));
        dumps.put("parity_top10_vals", Blob::F32(vals_out));
        meta["parity_pos0"] = json!(parity_pos0);
    }
    dumps.write(&opts.out, &meta)?;
    println!(
        "wrote {} ({:.1}s)",
        opts.out.display(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

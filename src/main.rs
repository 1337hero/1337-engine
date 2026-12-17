//! 1337 Engine — FITQ-native inference engine for Qwen models on ROCm/gfx1201.

mod api;
mod chat;
#[allow(dead_code)]
mod fitq;
mod hip;
mod kbench;
mod oracle;
mod qwen;
mod sampler;
mod sched;
mod server;
mod tokenizer;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

fn usage() -> ExitCode {
    eprintln!(
        "1337 Engine — FITQ-native Qwen inference engine (ROCm/gfx1201)

usage: 1337-engine <command> <model-dir|model.fitq> [args]

  inspect                         container summary (tensor counts, kinds, size)
  encode   <text|->               tokenize with model tokenizer
  render   <text> [--no-think]    render chat prompt and print token ids
  score    <text|->               exact prompt NLL and perplexity
  gen      <prompt> [flags]       greedy generation (auto-loads sibling DFlash2 drafter)
             --n N --ctx N --raw --no-think --draft <dir> --no-draft --tp N --ple-host
  bench                           B=1 / B=8 decode, prefill, and layer-0 microbench
             --prefill N (default 2048, max 4096) --tp N --ple-host
             --greedy [--n N] [--runs N] [--ctx N] [--think|--no-think] [--prompt TEXT]
                      [--draft <dir>|--no-draft] --tp N --ple-host
  profile                         rocprofv3 hardware kernel trace (zero host-sync overhead)
             [--batch N] [--steps N] [--ctx N] [--tp N] [--ple-host]
  qsa-oracle [full|parity] [N] [--out DIR] [--perturb R]
                                  fp32 CPU QSA indexer ground truth (default /tmp/qsa_oracle)
  parity   <out-dir>              fp32 CPU oracle checkpoints, same layout as dump-oracle
  serve    [flags]                OpenAI / Anthropic / llama-native HTTP server
             --host H --port P --ctx N --alias NAME
             --draft <dir> --draft-n K --no-draft --no-think --tp N --ple-host
  kbench   [flags]                graph-timed cold-MALL kernel microbenchmarks
             --kernel NAME --verify-only --bench-only --iters N --trials N"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && args[1] == "kbench" {
        return kbench::run(&args[2..]);
    }
    if args.len() < 3 {
        return usage();
    }
    let cmd = args[1].as_str();
    let Some(dir) = resolve_model_dir(Path::new(&args[2])) else {
        eprintln!(
            "expected a Qwen4 FITQ directory containing model.fitq (or path to model.fitq), got {:?}",
            args[2]
        );
        return ExitCode::FAILURE;
    };
    dispatch(cmd, &dir, &args[3..])
}

fn resolve_model_dir(path: &Path) -> Option<PathBuf> {
    if path.is_dir() && path.join("model.fitq").exists() {
        return Some(path.to_path_buf());
    }
    if path.extension().and_then(|s| s.to_str()) == Some("fitq") {
        return path.parent().map(Path::to_path_buf);
    }
    None
}

fn opt<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str())
}

fn parse_tp(args: &[String]) -> Result<usize, String> {
    if let Some(raw) = opt(args, "--tp") {
        let tp: usize = raw
            .parse()
            .map_err(|_| format!("invalid --tp value {raw:?} (expected 1, 2, or 3)"))?;
        if !(1..=3).contains(&tp) {
            return Err(format!("--tp {tp} out of range (expected 1, 2, or 3)"));
        }
        return Ok(tp);
    }
    if let Ok(vis) = std::env::var("HIP_VISIBLE_DEVICES") {
        let count = vis.split(',').filter(|s| !s.trim().is_empty()).count();
        if count > 0 {
            return Ok(count.min(3));
        }
    }
    Ok(2)
}

fn ple_placement_from(args: &[String]) -> qwen::geom::PlePlacement {
    if args.iter().any(|a| a == "--ple-host") {
        qwen::geom::PlePlacement::HostMapped
    } else {
        qwen::geom::PlePlacement::Vram
    }
}

fn load_engine(
    dir: &Path,
    max_ctx: usize,
    args: &[String],
) -> Result<qwen::engine::QwenEngine, String> {
    let tp = parse_tp(args)?;
    let ple = ple_placement_from(args);
    qwen::engine::QwenEngine::load(dir, max_ctx, tp, ple)
}

fn think_kwargs(args: &[String]) -> serde_json::Map<String, serde_json::Value> {
    let mut m = serde_json::Map::new();
    if args.iter().any(|a| a == "--no-think") {
        m.insert("enable_thinking".into(), serde_json::Value::Bool(false));
    }
    if let Some(effort) = opt(args, "--effort") {
        m.insert(
            "reasoning_effort".into(),
            serde_json::Value::String(effort.to_string()),
        );
    }
    m
}

fn auto_drafter_path(dir: &Path, args: &[String]) -> Option<PathBuf> {
    if args.iter().any(|a| a == "--no-draft") {
        return None;
    }
    if let Some(p) = opt(args, "--draft") {
        return Some(PathBuf::from(p));
    }
    dir.parent()
        .map(|p| p.join("Qwen4-35B-A3B-DFlash2-FITQ-t6"))
        .filter(|p| p.join("drafter.fitq").exists())
}

fn dispatch(cmd: &str, dir: &Path, args: &[String]) -> ExitCode {
    match cmd {
        "inspect" => inspect_cmd(dir),
        "encode" => encode_cmd(dir, args),
        "render" => render_cmd(dir, args),
        "score" => score_cmd(dir, args),
        "gen" => gen_cmd(dir, args),
        "bench" => bench_cmd(dir, args),
        "profile" => profile_cmd(dir, args),
        "dump-oracle" => dump_oracle_cmd(dir, args),
        "parity" => parity_cmd(dir, args),
        "qsa-oracle" => qsa_oracle_cmd(dir, args),
        "serve" => serve_cmd(dir, args),
        _ => usage(),
    }
}

fn inspect_cmd(dir: &Path) -> ExitCode {
    let fq = match fitq::Fitq::open(dir) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("open: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut by_kind: BTreeMap<&'static str, (usize, u64)> = BTreeMap::new();
    for rec in fq.tensors.values() {
        let label = match &rec.kind {
            fitq::RecordKind::Exact { .. } => "exact",
            fitq::RecordKind::Int8Row { .. } => "int8row",
            fitq::RecordKind::Plain8 { .. } => "plain8",
            fitq::RecordKind::Packed { .. } => "packed",
            fitq::RecordKind::PackedRow { .. } => "packedrow",
            fitq::RecordKind::Signs { .. } => "signs",
        };
        let bytes: u64 = match &rec.kind {
            fitq::RecordKind::Exact { data, .. } => data.len as u64,
            fitq::RecordKind::Int8Row { scale, u8_part } => (scale.len + u8_part.len) as u64,
            fitq::RecordKind::Plain8 {
                s_row,
                u8_part,
                out_signs,
                ..
            } => (s_row.len + u8_part.len + out_signs.map_or(0, |s| s.len)) as u64,
            fitq::RecordKind::Packed {
                s_row,
                streams,
                out_signs,
                ..
            } => (s_row.len + streams.len + out_signs.map_or(0, |s| s.len)) as u64,
            fitq::RecordKind::PackedRow { scale, streams, .. } => (scale.len + streams.len) as u64,
            fitq::RecordKind::Signs { bits, .. } => bits.len as u64,
        };
        let e = by_kind.entry(label).or_insert((0, 0));
        e.0 += 1;
        e.1 += bytes;
    }
    let total_bytes: u64 = by_kind.values().map(|(_, b)| *b).sum();
    println!(
        "{} ({:.2} GiB payload, {} tensors)",
        dir.display(),
        total_bytes as f64 / (1u64 << 30) as f64,
        fq.tensors.len()
    );
    for (k, (cnt, bytes)) in by_kind {
        println!(
            "  {k:10}: {cnt:6} tensors  {:7.2} MiB",
            bytes as f64 / (1u64 << 20) as f64
        );
    }
    ExitCode::SUCCESS
}

fn encode_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let tok = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let text = match args.first().map(String::as_str) {
        Some("-") => std::io::read_to_string(std::io::stdin()).unwrap_or_default(),
        other => other.unwrap_or("").to_string(),
    };
    let ids = tok.encode_segment(&text, false);
    println!(
        "{}",
        ids.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    println!(
        "# vocab {} decoded {:?}",
        tok.vocab_size(),
        tok.decode(&ids)
    );
    ExitCode::SUCCESS
}

fn render_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let Some(text) = args.first() else {
        return usage();
    };
    let tok = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tmpl = match chat::ChatTemplate::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("chat: {e}");
            return ExitCode::FAILURE;
        }
    };
    let msgs = serde_json::json!([{"role": "user", "content": text}]);
    let kw = think_kwargs(args);
    match (
        tmpl.render(&msgs, None, &kw),
        tmpl.encode(&tok, &msgs, None, &kw),
    ) {
        (Ok(p), Ok(ids)) => {
            println!("{p}");
            println!(
                "ids {}",
                ids.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            );
            ExitCode::SUCCESS
        }
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn score_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let tok = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let text = match args.first().map(String::as_str) {
        Some("-") => std::io::read_to_string(std::io::stdin()).unwrap_or_default(),
        Some(s) => s.to_string(),
        None => return usage(),
    };
    let ids = tok.encode_segment(&text, true);
    let mut eng = match load_engine(dir, ids.len().max(4096), args) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {e}");
            return ExitCode::FAILURE;
        }
    };
    match eng.score(&ids) {
        Ok((nll, n)) => {
            println!("tokens {n} nll {nll:.6} ppl {:.4}", nll.exp());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("score: {e}");
            ExitCode::FAILURE
        }
    }
}

fn gen_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let Some(prompt) = args.first() else {
        return usage();
    };
    let max_new: usize = opt(args, "--n").and_then(|s| s.parse().ok()).unwrap_or(64);
    let max_ctx: usize = opt(args, "--ctx")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let raw = args.iter().any(|a| a == "--raw");
    let draft_path = auto_drafter_path(dir, args);

    let tok = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ids = if raw {
        tok.encode_segment(prompt, true)
    } else {
        let tmpl = match chat::ChatTemplate::from_model_dir(dir) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("chat: {e}");
                return ExitCode::FAILURE;
            }
        };
        let msgs = serde_json::json!([{"role": "user", "content": prompt}]);
        let kw = think_kwargs(args);
        match tmpl.encode(&tok, &msgs, None, &kw) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("chat: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    let mut eng = match load_engine(dir, max_ctx.max(ids.len() + max_new + 32), args) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(dp) = &draft_path
        && let Err(e) = eng.load_drafter(dp)
    {
        eprintln!("drafter: {e}");
        return ExitCode::FAILURE;
    }

    let t_pf = Instant::now();
    let mut next = match eng.prefill(&ids) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("prefill: {e}");
            return ExitCode::FAILURE;
        }
    };
    let pf_s = t_pf.elapsed().as_secs_f64();

    let mut gen_ids = Vec::with_capacity(max_new);
    let mut n_steps = 0usize;
    let t_dec = Instant::now();
    if eng.has_drafter() {
        gen_ids.push(next);
        while gen_ids.len() < max_new && next != tok.eos && next != tok.bos {
            n_steps += 1;
            let (accepted, nxt) = match eng.spec_step(next) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("spec_step: {e}");
                    return ExitCode::FAILURE;
                }
            };
            for t in accepted {
                if gen_ids.len() >= max_new {
                    break;
                }
                gen_ids.push(t);
                if t == tok.eos || t == tok.bos {
                    next = t;
                    break;
                }
            }
            if next != tok.eos && next != tok.bos {
                next = nxt;
            }
        }
    } else {
        for _ in 0..max_new {
            gen_ids.push(next);
            if next == tok.eos || next == tok.bos {
                break;
            }
            n_steps += 1;
            let (am, _) = match eng.forward_chunk(&[next], false, None) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("decode: {e}");
                    return ExitCode::FAILURE;
                }
            };
            next = am[0];
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    println!("{}", tok.decode(&gen_ids));
    let n_gen = gen_ids.len();
    let dec_toks = n_gen.saturating_sub(1);
    eprintln!(
        "prefill {} tok in {:.3}s ({:.1} tok/s), decode {} tok in {:.3}s ({:.1} tok/s, {} steps, {:.2} tok/step)",
        ids.len(),
        pf_s,
        ids.len() as f64 / pf_s.max(1e-9),
        n_gen,
        dec_s,
        dec_toks as f64 / dec_s.max(1e-9),
        n_steps,
        if n_steps > 0 {
            dec_toks as f64 / n_steps as f64
        } else {
            0.0
        },
    );
    ExitCode::SUCCESS
}

const BENCH_CTX: usize = 4096;
const BENCH_PREFILL_RUNS: usize = 3;
const BENCH_PREFILL_DEFAULT: usize = 2048;
const BENCH_GREEDY_MAX_NEW: usize = 128;
const BENCH_GREEDY_RUNS: usize = 3;
const BENCH_GREEDY_MAX_RUNS: usize = 32;
const BENCH_GREEDY_CTX_MIN: usize = 256;
const BENCH_GREEDY_CTX_MAX: usize = 131_072;
const BENCH_GREEDY_PROMPT: &str = "Explain how a ring buffer works in systems programming, then write a concise lock-free single-producer single-consumer ring buffer in Rust with acquire/release atomics.";

#[derive(Debug, Clone, PartialEq, Eq)]
struct GreedyBenchOptions {
    max_new: usize,
    runs: usize,
    ctx: usize,
    enable_thinking: bool,
    prompt: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum BenchMode {
    Kernel { prefill_tokens: usize },
    Greedy(GreedyBenchOptions),
}

fn parse_usize_bounded(flag: &str, raw: &str, min: usize, max: usize) -> Result<usize, String> {
    match raw.parse::<usize>() {
        Ok(n) if (min..=max).contains(&n) => Ok(n),
        _ => Err(format!(
            "invalid {flag} value {raw:?} (expected {min}..={max})"
        )),
    }
}

fn parse_bench_mode(args: &[String]) -> Result<BenchMode, String> {
    let greedy = args.iter().any(|a| a == "--greedy");
    let mut prefill_tokens = None;
    let mut max_new = None;
    let mut runs = None;
    let mut ctx = None;
    let mut think: Option<bool> = None;
    let mut prompt = None;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--greedy" | "--ple-host" | "--no-draft" => {}
            "--tp" | "--draft" => {
                iter.next()
                    .ok_or_else(|| format!("missing value for {arg}"))?;
            }
            "--prefill" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --prefill".to_string())?;
                prefill_tokens = Some(parse_usize_bounded("--prefill", raw, 1, BENCH_CTX)?);
            }
            "--n" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --n".to_string())?;
                max_new = Some(parse_usize_bounded("--n", raw, 1, BENCH_CTX)?);
            }
            "--runs" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --runs".to_string())?;
                runs = Some(parse_usize_bounded(
                    "--runs",
                    raw,
                    1,
                    BENCH_GREEDY_MAX_RUNS,
                )?);
            }
            "--ctx" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --ctx".to_string())?;
                ctx = Some(parse_usize_bounded(
                    "--ctx",
                    raw,
                    BENCH_GREEDY_CTX_MIN,
                    BENCH_GREEDY_CTX_MAX,
                )?);
            }
            "--think" => {
                if think == Some(false) {
                    return Err("cannot combine --think and --no-think".to_string());
                }
                think = Some(true);
            }
            "--no-think" => {
                if think == Some(true) {
                    return Err("cannot combine --think and --no-think".to_string());
                }
                think = Some(false);
            }
            "--prompt" => {
                let text = iter
                    .next()
                    .ok_or_else(|| "missing value for --prompt".to_string())?;
                if text.is_empty() {
                    return Err("--prompt must not be empty".to_string());
                }
                prompt = Some(text.clone());
            }
            other => return Err(format!("unknown bench argument {other:?}")),
        }
    }

    if greedy {
        if prefill_tokens.is_some() {
            return Err("--prefill cannot be used with --greedy".to_string());
        }
        Ok(BenchMode::Greedy(GreedyBenchOptions {
            max_new: max_new.unwrap_or(BENCH_GREEDY_MAX_NEW),
            runs: runs.unwrap_or(BENCH_GREEDY_RUNS),
            ctx: ctx.unwrap_or(BENCH_CTX),
            enable_thinking: think.unwrap_or(false),
            prompt: prompt.unwrap_or_else(|| BENCH_GREEDY_PROMPT.to_string()),
        }))
    } else {
        for (present, name) in [
            (max_new.is_some(), "--n"),
            (runs.is_some(), "--runs"),
            (ctx.is_some(), "--ctx"),
            (think.is_some(), "--think/--no-think"),
            (prompt.is_some(), "--prompt"),
        ] {
            if present {
                return Err(format!("{name} requires --greedy"));
            }
        }
        Ok(BenchMode::Kernel {
            prefill_tokens: prefill_tokens.unwrap_or(BENCH_PREFILL_DEFAULT),
        })
    }
}

fn fnv1a64_u32(ids: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &id in ids {
        for byte in id.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

fn first_token_diff(a: &[u32], b: &[u32]) -> Option<(usize, Option<u32>, Option<u32>)> {
    let n = a.len().max(b.len());
    for i in 0..n {
        if a.get(i) != b.get(i) {
            return Some((i, a.get(i).copied(), b.get(i).copied()));
        }
    }
    None
}

struct GreedyArmResult {
    gen_ids: Vec<u32>,
    steps: usize,
    prefill_best_ms: f64,
    prefill_mean_ms: f64,
    decode_best_s: f64,
    decode_mean_s: f64,
    diverged_run: Option<(usize, usize)>,
}

impl GreedyArmResult {
    fn dec_tokens(&self) -> usize {
        self.gen_ids.len().saturating_sub(1)
    }

    fn decode_best_tps(&self) -> f64 {
        self.dec_tokens() as f64 / self.decode_best_s.max(1e-9)
    }

    fn decode_mean_tps(&self) -> f64 {
        self.dec_tokens() as f64 / self.decode_mean_s.max(1e-9)
    }

    fn mean_accept(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.dec_tokens() as f64 / self.steps as f64
        }
    }
}

fn run_greedy_arm<F>(
    eng: &mut qwen::engine::QwenEngine,
    prompt_ids: &[u32],
    runs: usize,
    mut decode: F,
) -> Result<GreedyArmResult, String>
where
    F: FnMut(&mut qwen::engine::QwenEngine, u32) -> Result<(Vec<u32>, usize), String>,
{
    let mut ref_ids: Option<Vec<u32>> = None;
    let mut steps = 0usize;
    let mut prefill_best_ms = f64::INFINITY;
    let mut prefill_sum_ms = 0.0;
    let mut decode_best_s = f64::INFINITY;
    let mut decode_sum_s = 0.0;
    let mut diverged_run = None;

    for run in 0..=runs {
        eng.reset();
        let t_pf = Instant::now();
        let first = eng.prefill(prompt_ids)?;
        let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let (gen_ids, run_steps) = decode(eng, first)?;
        let dec_s = t_dec.elapsed().as_secs_f64();

        if let Some(expected) = &ref_ids {
            if diverged_run.is_none()
                && let Some((idx, _, _)) = first_token_diff(expected, &gen_ids)
            {
                diverged_run = Some((run, idx));
            }
        } else {
            ref_ids = Some(gen_ids);
            steps = run_steps;
        }

        if run > 0 {
            prefill_best_ms = prefill_best_ms.min(pf_ms);
            prefill_sum_ms += pf_ms;
            decode_best_s = decode_best_s.min(dec_s);
            decode_sum_s += dec_s;
        }
    }

    Ok(GreedyArmResult {
        gen_ids: ref_ids.unwrap_or_default(),
        steps,
        prefill_best_ms,
        prefill_mean_ms: prefill_sum_ms / runs as f64,
        decode_best_s,
        decode_mean_s: decode_sum_s / runs as f64,
        diverged_run,
    })
}

fn greedy_decode_plain(
    eng: &mut qwen::engine::QwenEngine,
    first: u32,
    max_new: usize,
    eos: u32,
    bos: u32,
) -> Result<(Vec<u32>, usize), String> {
    let mut gen_ids = Vec::with_capacity(max_new);
    gen_ids.push(first);
    let mut next = first;
    let mut steps = 0usize;
    while gen_ids.len() < max_new && next != eos && next != bos {
        steps += 1;
        let (am, _) = eng.forward_chunk(&[next], false, None)?;
        next = am[0];
        gen_ids.push(next);
    }
    Ok((gen_ids, steps))
}

fn greedy_decode_spec(
    eng: &mut qwen::engine::QwenEngine,
    first: u32,
    max_new: usize,
    eos: u32,
    bos: u32,
) -> Result<(Vec<u32>, usize), String> {
    let mut gen_ids = Vec::with_capacity(max_new);
    gen_ids.push(first);
    let mut next = first;
    let mut steps = 0usize;
    while gen_ids.len() < max_new && next != eos && next != bos {
        steps += 1;
        let (accepted, nxt) = eng.spec_step(next)?;
        for t in accepted {
            if gen_ids.len() >= max_new {
                break;
            }
            gen_ids.push(t);
            if t == eos || t == bos {
                next = t;
                break;
            }
        }
        if next != eos && next != bos {
            next = nxt;
        }
    }
    Ok((gen_ids, steps))
}

fn print_greedy_arm(
    label: &str,
    prompt_len: usize,
    res: &GreedyArmResult,
    plain_ref: Option<&GreedyArmResult>,
) {
    let dec_toks = res.dec_tokens();
    let best_step_ms = if res.steps > 0 {
        res.decode_best_s * 1000.0 / res.steps as f64
    } else {
        0.0
    };
    let mean_step_ms = if res.steps > 0 {
        res.decode_mean_s * 1000.0 / res.steps as f64
    } else {
        0.0
    };
    println!("\n=== {label} ===");
    println!(
        "  prefill : best {:6.2} ms ({:.0} tok/s) | mean {:6.2} ms ({:.0} tok/s)",
        res.prefill_best_ms,
        prompt_len as f64 * 1000.0 / res.prefill_best_ms.max(1e-9),
        res.prefill_mean_ms,
        prompt_len as f64 * 1000.0 / res.prefill_mean_ms.max(1e-9),
    );
    println!(
        "  decode  : best {:6.1} tok/s ({best_step_ms:.2} ms/step) | mean {:6.1} tok/s ({mean_step_ms:.2} ms/step)",
        res.decode_best_tps(),
        res.decode_mean_tps(),
    );
    println!(
        "  tokens  : {} total ({dec_toks} decoded in {} steps, {:.2} tok/step) | hash=0x{:016x}",
        res.gen_ids.len(),
        res.steps,
        res.mean_accept(),
        fnv1a64_u32(&res.gen_ids),
    );
    if let Some((run, idx)) = res.diverged_run {
        println!("  WARNING : non-deterministic output on run {run} at token index {idx}");
    }
    if let Some(plain) = plain_ref {
        let speedup = res.decode_mean_tps() / plain.decode_mean_tps().max(1e-9);
        match first_token_diff(&plain.gen_ids, &res.gen_ids) {
            None => println!(
                "  vs plain: {speedup:.2}x mean tok/s | parity EXACT ({} / {} tok)",
                res.gen_ids.len(),
                plain.gen_ids.len()
            ),
            Some((idx, p, s)) => println!(
                "  vs plain: {speedup:.2}x mean tok/s | parity DIFF at idx {idx} (plain={p:?}, spec={s:?})"
            ),
        }
    }
}

fn bench_greedy_cmd(dir: &Path, args: &[String], opts: &GreedyBenchOptions) -> ExitCode {
    let tok = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tmpl = match chat::ChatTemplate::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("chat: {e}");
            return ExitCode::FAILURE;
        }
    };
    let msgs = serde_json::json!([{"role": "user", "content": opts.prompt}]);
    let mut kw = serde_json::Map::new();
    kw.insert(
        "enable_thinking".into(),
        serde_json::Value::Bool(opts.enable_thinking),
    );
    let prompt_ids = match tmpl.encode(&tok, &msgs, None, &kw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("render: {e}");
            return ExitCode::FAILURE;
        }
    };
    let ctx = opts.ctx.max(prompt_ids.len() + opts.max_new + 32);
    let mut eng = match load_engine(dir, ctx, args) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {e}");
            return ExitCode::FAILURE;
        }
    };
    let draft_path = auto_drafter_path(dir, args);
    let ple = match ple_placement_from(args) {
        qwen::geom::PlePlacement::Vram => "vram",
        qwen::geom::PlePlacement::HostMapped => "host",
    };

    println!("=== Greedy Bench Protocol ===");
    println!(
        "  model   : {} ({}, tp={}, ple={ple})",
        dir.display(),
        eng.geom().model_type,
        eng.tp()
    );
    println!(
        "  drafter : {}",
        draft_path
            .as_ref()
            .map_or_else(|| "none".to_string(), |p| p.display().to_string())
    );
    println!(
        "  config  : greedy (temp=0), enable_thinking={}, max_new={}, warmup=1, runs={}, ctx={ctx}",
        opts.enable_thinking, opts.max_new, opts.runs
    );
    println!(
        "  prompt  : {} tok (hash=0x{:016x})",
        prompt_ids.len(),
        fnv1a64_u32(&prompt_ids)
    );

    let plain = match run_greedy_arm(&mut eng, &prompt_ids, opts.runs, |e, first| {
        greedy_decode_plain(e, first, opts.max_new, tok.eos, tok.bos)
    }) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("plain greedy bench failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    print_greedy_arm("Plain Greedy Decode (B=1)", prompt_ids.len(), &plain, None);

    if let Some(dp) = &draft_path {
        if let Err(e) = eng.load_drafter(dp) {
            eprintln!("drafter: {e}");
            return ExitCode::FAILURE;
        }
        let spec = match run_greedy_arm(&mut eng, &prompt_ids, opts.runs, |e, first| {
            greedy_decode_spec(e, first, opts.max_new, tok.eos, tok.bos)
        }) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("spec greedy bench failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        print_greedy_arm(
            "Spec-Decode Greedy (DFlash2)",
            prompt_ids.len(),
            &spec,
            Some(&plain),
        );
    }

    ExitCode::SUCCESS
}

fn prefill_prompt(seed: &[u32], n_tokens: usize) -> Vec<u32> {
    (0..n_tokens).map(|i| seed[i % seed.len()]).collect()
}

fn bench_prefill(eng: &mut qwen::engine::QwenEngine, seed: &[u32], n_tokens: usize) {
    let ids = prefill_prompt(seed, n_tokens);
    let chunks = n_tokens.div_ceil(qwen::engine::MAX_BATCH);
    let mut best = f64::INFINITY;
    let mut sum = 0.0;
    for run in 0..=BENCH_PREFILL_RUNS {
        eng.reset();
        let t0 = Instant::now();
        if let Err(e) = eng.prefill(&ids) {
            eprintln!("prefill bench failed: {e}");
            return;
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if run > 0 {
            best = best.min(ms);
            sum += ms;
        }
    }
    let mean = sum / BENCH_PREFILL_RUNS as f64;
    println!(
        "\n=== Prefill ({n_tokens} tok, {chunks} chunks of {}, 1 warmup + {BENCH_PREFILL_RUNS} runs) ===",
        qwen::engine::MAX_BATCH
    );
    println!(
        "  best {best:.1} ms ({:.0} tok/s) | mean {mean:.1} ms ({:.0} tok/s)",
        n_tokens as f64 * 1000.0 / best,
        n_tokens as f64 * 1000.0 / mean,
    );
}

fn parse_profile_options(args: &[String]) -> Result<(usize, usize, usize, bool), String> {
    let mut batch = 1usize;
    let mut steps = 8usize;
    let mut ctx = BENCH_CTX;
    let mut inner = false;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--inner" | "--ple-host" => {
                if arg == "--inner" {
                    inner = true;
                }
            }
            "--tp" => {
                iter.next()
                    .ok_or_else(|| "missing value for --tp".to_string())?;
            }
            "--batch" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --batch".to_string())?;
                batch = parse_usize_bounded("--batch", raw, 1, qwen::engine::MAX_BATCH)?;
            }
            "--steps" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --steps".to_string())?;
                steps = parse_usize_bounded("--steps", raw, 1, 64)?;
            }
            "--ctx" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --ctx".to_string())?;
                ctx =
                    parse_usize_bounded("--ctx", raw, BENCH_GREEDY_CTX_MIN, BENCH_GREEDY_CTX_MAX)?;
            }
            other => return Err(format!("unknown profile argument {other:?}")),
        }
    }
    Ok((batch, steps, ctx, inner))
}

fn profile_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let (batch, steps, ctx, inner) = match parse_profile_options(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    if inner {
        let need_ctx = ctx.max((steps + 2) * batch + 32);
        let mut eng = match load_engine(dir, need_ctx, args) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("load: {e}");
                return ExitCode::FAILURE;
            }
        };
        let chunk = vec![57590u32; batch];
        // 1 warmup step (dropped by the trace parser at the 2nd k_fitq_embed_int8row),
        // followed by `steps` steady-state measured steps.
        if let Err(e) = eng.forward_chunk(&chunk, false, None) {
            eprintln!("warmup failed: {e}");
            return ExitCode::FAILURE;
        }
        for _ in 0..steps {
            if let Err(e) = eng.forward_chunk(&chunk, false, None) {
                eprintln!("profile step failed: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("current_exe: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut child_args = vec![
        "profile".to_string(),
        dir.display().to_string(),
        "--inner".to_string(),
    ];
    child_args.extend(args.iter().cloned());

    let profiles = match qwen::profile::run_rocprof_profile(&exe, &child_args, 1, steps) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("rocprofv3 profile failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    for ap in &profiles {
        let busy_pct = if ap.span_ms_per_step > 0.0 {
            100.0 * ap.active_ms_per_step / ap.span_ms_per_step
        } else {
            0.0
        };
        println!(
            "\n=== rocprofv3 {} (B={batch}, {steps} steps) ===",
            ap.agent_id
        );
        println!(
            "  span {:6.2} ms/step | GPU active {:6.2} ms/step ({busy_pct:5.1}%) | launch/sync bubble {:6.2} ms/step",
            ap.span_ms_per_step, ap.active_ms_per_step, ap.bubble_ms_per_step
        );
        println!(
            "  {:<38} {:>6} {:>9} {:>7} {:>8} {:>5} {:>5}",
            "kernel", "calls", "ms/step", "%act", "avg us", "vgpr", "scr"
        );
        for k in ap.kernels.iter().take(25) {
            println!(
                "  {:<38} {:>6.1} {:>9.3} {:>6.1}% {:>8.1} {:>5} {:>5}",
                k.name,
                k.calls_per_step,
                k.total_ms_per_step,
                k.pct_active,
                k.avg_us,
                k.vgpr,
                k.scratch,
            );
        }
    }
    ExitCode::SUCCESS
}

fn bench_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let mode = match parse_bench_mode(args) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let prefill_tokens = match mode {
        BenchMode::Greedy(opts) => return bench_greedy_cmd(dir, args, &opts),
        BenchMode::Kernel { prefill_tokens } => prefill_tokens,
    };
    let mut eng = match load_engine(dir, BENCH_CTX, args) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {e}");
            return ExitCode::FAILURE;
        }
    };
    let prompt: Vec<u32> = vec![248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30];
    eng.prefill(&prompt).unwrap();
    for _ in 0..5 {
        eng.forward_chunk(&[57590], false, None).unwrap();
    }
    let t0 = Instant::now();
    let n1 = 30;
    for _ in 0..n1 {
        eng.forward_chunk(&[57590], false, None).unwrap();
    }
    let b1_ms = t0.elapsed().as_secs_f64() * 1000.0 / n1 as f64;
    println!(
        "Unprofiled B=1: {:.2} ms/step ({:.1} tok/s)",
        b1_ms,
        1000.0 / b1_ms
    );

    let batch8 = [57590u32; 8];
    for _ in 0..3 {
        eng.forward_chunk(&batch8, false, None).unwrap();
    }
    let t1 = Instant::now();
    let n8 = 15;
    for _ in 0..n8 {
        eng.forward_chunk(&batch8, false, None).unwrap();
    }
    let b8_ms = t1.elapsed().as_secs_f64() * 1000.0 / n8 as f64;
    println!(
        "Unprofiled B=8: {:.2} ms/step ({:.1} tok/s if 8 accepted)",
        b8_ms,
        8000.0 / b8_ms
    );

    println!("\n=== Layer-0 individual kernel microbench (B=1, avg 50x, µs) ===");
    match eng.microbench_layer0() {
        Ok(rows) => {
            for (k, us) in rows {
                println!("  {k:28}: {us:6.2} µs");
            }
        }
        Err(e) => eprintln!("microbench skipped: {e}"),
    }
    bench_prefill(&mut eng, &prompt, prefill_tokens);
    println!(
        "\nPer-kernel hardware trace: 1337-engine profile {} --batch 1|8|256",
        dir.display()
    );
    ExitCode::SUCCESS
}

fn dump_oracle_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let Some(out_dir) = args.first() else {
        eprintln!("usage: dump-oracle <model-dir> <out-dir>");
        return ExitCode::FAILURE;
    };
    let tok = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tmpl = match chat::ChatTemplate::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("chat: {e}");
            return ExitCode::FAILURE;
        }
    };
    let msgs = serde_json::json!([{"role": "user", "content": "What is the capital of France? Answer in one word."}]);
    let mut kw = serde_json::Map::new();
    kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
    let ids = tmpl.encode(&tok, &msgs, None, &kw).unwrap();
    let mut eng = match load_engine(dir, 4096, args) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut dumps = BTreeMap::new();
    let (am, logits) = match eng.forward_chunk(&ids, true, Some(&mut dumps)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("forward: {e}");
            return ExitCode::FAILURE;
        }
    };
    let out_p = Path::new(out_dir);
    std::fs::create_dir_all(out_p).unwrap();
    for (name, vec) in &dumps {
        let bytes: Vec<u8> = vec.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(out_p.join(format!("{name}.f32")), bytes).unwrap();
    }
    let vocab = eng.geom().vocab;
    let last_logits = &logits[(ids.len() - 1) * vocab..];
    let lbytes: Vec<u8> = last_logits.iter().flat_map(|f| f.to_le_bytes()).collect();
    std::fs::write(out_p.join("logits_last.f32"), lbytes).unwrap();

    let mut total_nll = 0.0f64;
    for t in 0..ids.len() - 1 {
        let row = &logits[t * vocab..(t + 1) * vocab];
        let max_l = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f64 = row.iter().map(|&v| ((v - max_l) as f64).exp()).sum();
        let lp = (row[ids[t + 1] as usize] - max_l) as f64 - sum_exp.ln();
        total_nll -= lp;
    }
    let nll = total_nll / (ids.len() - 1) as f64;
    let last_id = *am.last().unwrap();
    println!(
        "dumped {} tensors, prompt_nll={nll:.6}, top1={last_id} ({:?})",
        dumps.len(),
        tok.decode(&[last_id])
    );
    ExitCode::SUCCESS
}

/// Runs the fp32 CPU oracle on the parity probe prompt and writes its
/// checkpoints in the same layout `dump-oracle` writes the GPU's, so a mismatch
/// can be diffed file by file.
fn parity_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let Some(out_dir) = args.first() else {
        eprintln!("usage: parity <model-dir> <out-dir>");
        return ExitCode::FAILURE;
    };
    let tok = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tmpl = match chat::ChatTemplate::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("chat: {e}");
            return ExitCode::FAILURE;
        }
    };
    let msgs = serde_json::json!([{"role": "user", "content": "What is the capital of France? Answer in one word."}]);
    let mut kw = serde_json::Map::new();
    kw.insert("enable_thinking".into(), serde_json::Value::Bool(false));
    let ids = match tmpl.encode(&tok, &msgs, None, &kw) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("render: {e}");
            return ExitCode::FAILURE;
        }
    };
    let out = match oracle::forward_parity(dir, &ids) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("oracle: {e}");
            return ExitCode::FAILURE;
        }
    };
    let out_p = Path::new(out_dir);
    if let Err(e) = std::fs::create_dir_all(out_p) {
        eprintln!("{out_dir}: {e}");
        return ExitCode::FAILURE;
    }
    let write = |name: &str, data: &[f32]| -> Result<(), String> {
        let bytes: Vec<u8> = data.iter().flat_map(|f| f.to_le_bytes()).collect();
        std::fs::write(out_p.join(format!("{name}.f32")), bytes)
            .map_err(|e| format!("{out_dir}/{name}.f32: {e}"))
    };
    for (name, data) in &out.checkpoints {
        if let Err(e) = write(name, data) {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    }
    if let Err(e) = write("logits_last", &out.logits) {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }
    println!(
        "dumped {} oracle checkpoints, top1={} ({:?})",
        out.checkpoints.len(),
        out.top1,
        tok.decode(&[out.top1])
    );
    ExitCode::SUCCESS
}

fn serve_cmd(dir: &Path, args: &[String]) -> ExitCode {
    let num = |k: &str, d: usize| opt(args, k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let port = num("--port", 8996);
    let ctx = num("--ctx", 65536);
    let host = opt(args, "--host").unwrap_or("127.0.0.1");
    let draft_n = if args.iter().any(|a| a == "--no-draft") {
        0
    } else {
        num("--draft-n", 7).min(7)
    };
    let draft_path = if draft_n == 0 {
        None
    } else {
        auto_drafter_path(dir, args)
    };

    let tok_driver = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tok_http = match tokenizer::Tokenizer::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut eng = match load_engine(dir, ctx, args) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("load: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(dp) = &draft_path
        && let Err(e) = eng.load_drafter(dp)
    {
        eprintln!("drafter: {e}");
        return ExitCode::FAILURE;
    }
    let effective_draft = if eng.has_drafter() { draft_n } else { 0 };
    let defaults = sampler::SampleParams {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.0,
        seed: 0,
    };
    let (jobs, rx) = std::sync::mpsc::channel();
    let template = match chat::ChatTemplate::from_model_dir(dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("chat: {e}");
            return ExitCode::FAILURE;
        }
    };
    let default_alias = dir.file_name().and_then(|s| s.to_str()).unwrap_or("qwen");
    let model_type = eng.geom().model_type.clone();
    let tp = eng.tp();
    let shared = Arc::new(server::Shared {
        model: opt(args, "--alias").unwrap_or(default_alias).to_string(),
        tok: tok_http,
        template,
        default_kwargs: think_kwargs(args),
        defaults,
        jobs,
        n_slots: 1,
        ctx_size: ctx,
    });
    let listener = match std::net::TcpListener::bind((host, port as u16)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("bind {host}:{port}: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!(
        "listening on http://{host}:{port} ({model_type} fitq tp={tp}, ctx {ctx}, slots 1, draft {effective_draft})"
    );
    std::thread::spawn(move || server::serve(listener, shared));
    sched::Driver::new(
        eng,
        tok_driver,
        1,
        sched::Config {
            draft_n: effective_draft,
            ctx,
            chunk: 512,
        },
    )
    .run(rx);
    ExitCode::SUCCESS
}

fn report(result: Result<(), String>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn qsa_oracle_cmd(dir: &Path, args: &[String]) -> ExitCode {
    report(parse_qsa_options(args).and_then(|opts| oracle::run_qsa(dir, &opts)))
}

fn parse_qsa_options(args: &[String]) -> Result<oracle::QsaOptions, String> {
    let mut positional: Vec<&str> = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut perturb: Option<f32> = None;
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--out" => {
                let dir = iter
                    .next()
                    .ok_or_else(|| "missing value for --out".to_string())?;
                if dir.is_empty() {
                    return Err("--out path must not be empty".to_string());
                }
                out = Some(PathBuf::from(dir));
            }
            "--perturb" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --perturb".to_string())?;
                let val: f32 = raw.parse().map_err(|e| format!("--perturb {raw:?}: {e}"))?;
                if !val.is_finite() || val < 0.0 {
                    return Err(format!(
                        "--perturb must be a finite non-negative float, got {raw:?}"
                    ));
                }
                perturb = Some(val);
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown qsa-oracle flag {flag:?}"));
            }
            pos => positional.push(pos),
        }
    }
    if positional.len() > 2 {
        return Err(format!(
            "unexpected argument {:?} (usage: qsa-oracle [full|parity] [N] [--out DIR] [--perturb R])",
            positional[2]
        ));
    }
    let mode: oracle::QsaMode = positional.first().copied().unwrap_or("full").parse()?;
    let n_tokens = match positional.get(1) {
        Some(n) => n
            .parse::<usize>()
            .map_err(|e| format!("token count {n:?}: {e}"))?,
        None => mode.default_tokens(),
    };
    let min_tokens = mode.min_tokens();
    if n_tokens < min_tokens || i32::try_from(n_tokens).is_err() {
        return Err(format!(
            "token count {n_tokens} out of range ({min_tokens}..={}) for mode {mode}",
            i32::MAX
        ));
    }
    Ok(oracle::QsaOptions {
        mode,
        n_tokens,
        out: out.unwrap_or_else(|| PathBuf::from("/tmp/qsa_oracle")),
        perturb: perturb.filter(|&p| p > 0.0),
    })
}

#[cfg(test)]
mod qsa_cli_tests {
    use super::*;

    fn vec_args(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parse_qsa_options_accepts_valid_combinations() {
        let defaults = parse_qsa_options(&vec_args(&[])).unwrap();
        assert_eq!(
            defaults,
            oracle::QsaOptions {
                mode: oracle::QsaMode::Full,
                n_tokens: 6000,
                out: PathBuf::from("/tmp/qsa_oracle"),
                perturb: None,
            }
        );

        let custom = parse_qsa_options(&vec_args(&[
            "--out",
            "/tmp/custom",
            "parity",
            "128",
            "--perturb",
            "0.05",
        ]))
        .unwrap();
        assert_eq!(
            custom,
            oracle::QsaOptions {
                mode: oracle::QsaMode::Parity,
                n_tokens: 128,
                out: PathBuf::from("/tmp/custom"),
                perturb: Some(0.05),
            }
        );

        let zero_perturb = parse_qsa_options(&vec_args(&["--perturb", "0"])).unwrap();
        assert_eq!(zero_perturb.perturb, None);
    }

    #[test]
    fn parse_qsa_options_rejects_typos_missing_values_and_bad_bounds() {
        for bad in [
            &["--output", "/tmp/x"][..],
            &["--raw", "full"],
            &["--out"],
            &["--out", ""],
            &["--perturb"],
            &["--perturb", "NaN"],
            &["--perturb", "inf"],
            &["--perturb", "-0.1"],
            &["full", "0"],
            &["parity", "20"],
            &["full", "100", "extra"],
        ] {
            assert!(
                parse_qsa_options(&vec_args(bad)).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn bench_mode_parses_kernel_and_greedy_flags() {
        assert_eq!(
            parse_bench_mode(&[]).unwrap(),
            BenchMode::Kernel {
                prefill_tokens: 2048
            }
        );
        assert_eq!(
            parse_bench_mode(&vec_args(&["--prefill", "640", "--tp", "2"])).unwrap(),
            BenchMode::Kernel {
                prefill_tokens: 640
            }
        );
        assert_eq!(
            parse_bench_mode(&vec_args(&["--greedy"])).unwrap(),
            BenchMode::Greedy(GreedyBenchOptions {
                max_new: BENCH_GREEDY_MAX_NEW,
                runs: BENCH_GREEDY_RUNS,
                ctx: BENCH_CTX,
                enable_thinking: false,
                prompt: BENCH_GREEDY_PROMPT.to_string(),
            })
        );
        assert_eq!(
            parse_bench_mode(&vec_args(&[
                "--greedy",
                "--n",
                "64",
                "--runs",
                "4",
                "--ctx",
                "8192",
                "--think",
                "--prompt",
                "hello",
                "--no-draft",
                "--tp",
                "2",
                "--ple-host",
            ]))
            .unwrap(),
            BenchMode::Greedy(GreedyBenchOptions {
                max_new: 64,
                runs: 4,
                ctx: 8192,
                enable_thinking: true,
                prompt: "hello".to_string(),
            })
        );
    }

    #[test]
    fn bench_mode_rejects_invalid_and_conflicting_flags() {
        for bad in [
            &["--prefill", "0"][..],
            &["--prefill", "-1"],
            &["--prefill", "abc"],
            &["--prefill", "4097"],
            &["--n", "64"],
            &["--runs", "4"],
            &["--think"],
            &["--greedy", "--prefill", "512"],
            &["--greedy", "--think", "--no-think"],
            &["--greedy", "--n", "0"],
            &["--greedy", "--runs", "0"],
            &["--greedy", "--ctx", "100"],
            &["--greedy", "--prompt", ""],
            &["--greedy", "--bogus"],
        ] {
            assert!(
                parse_bench_mode(&vec_args(bad)).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn token_hash_and_diff_detect_mismatches() {
        assert_eq!(fnv1a64_u32(&[1, 2, 3]), fnv1a64_u32(&[1, 2, 3]));
        assert_ne!(fnv1a64_u32(&[1, 2, 3]), fnv1a64_u32(&[1, 2, 4]));
        assert_eq!(first_token_diff(&[1, 2, 3], &[1, 2, 3]), None);
        assert_eq!(
            first_token_diff(&[1, 2, 3], &[1, 9, 3]),
            Some((1, Some(2), Some(9)))
        );
        assert_eq!(
            first_token_diff(&[1, 2], &[1, 2, 3]),
            Some((2, None, Some(3)))
        );
    }

    #[test]
    fn prefill_prompt_repeats_seed_to_exact_length() {
        let seed = [7u32, 9, 11];
        assert_eq!(prefill_prompt(&seed, 8), vec![7, 9, 11, 7, 9, 11, 7, 9]);
        assert_eq!(prefill_prompt(&seed, 3), seed);
        assert!(prefill_prompt(&seed, 0).is_empty());
    }
}

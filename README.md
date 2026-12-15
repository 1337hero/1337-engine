# 1337 Engine

FITQ-native Rust + HIP inference engine for hybrid Qwen models (**Qwen4-35B-A3B**, **Qwen3.8-27B**, **Qwen3.8-Flash-Next**, with **DFlash2-FITQ-t6** lossless speculative decoding on Qwen4) targeting AMD Radeon AI PRO R9700 GPUs (RDNA4 / `gfx1201`, ROCm 7.2) at `TP = 1, 2, 3`.

## Architecture

- **Unified Qwen runtime (`src/qwen/`):** runtime `QwenGeom` parsed from `config.json` + `.fitq` metadata covering `qwen4_moe` (40L, 4-stream Hyper-Connections, QSA, 256-exp MoE, Layer-1 PLE), `qwen4_exp` (48L, 512-exp MoE, host-mapped PLE), and `qwen3_5` (64L dense GQA + SwiGLU, 1-stream RMSNorm), all streaming FITQ v1 (`plain8` + split-trellis `t4`/`t6`) directly on GPU.
- **Tensor Parallelism (`TP=1/2/3`) & BAR1 P2P:** `ShardPlan` cuts along 128-element FITQ Hadamard blocks, supports both intra-expert and whole-expert (`OwnedExperts`) MoE sharding, replicates KV/indexer heads when `kv_heads < tp`, supports VRAM-sharded or zero-copy host-mapped Layer-1 PLE, and performs 2 allreduces/layer directly over PCIe BAR1 P2P (`fk_p2p_*`). On `Qwen4-35B-A3B` (`TP=2`), footprint is ~16.2 GiB VRAM per 32 GiB R9700.
- **Tokenizers & chat protocols:** Qwen4 (`tiktoken.model` BPE + segment chat) and Qwen3.8 (`tokenizer.json` BPE/NFC + ChatML).
- **QSA sparse attention:** QSA layers attend a fixed `indexer_budget = 2048` tokens (512 groups of `indexer_compress_ratio = 4`, both from `config.json`). Group keys are the 4-token mean, zero-centred RMSNormed and RoPE'd at the group start; each query scores complete groups as `Σ_h relu(q_h · kc_g) / √128`, keeps the top 512 (lower group id wins ties) plus the ≤3 tail tokens of the incomplete group, and runs 8-way split-K online softmax over only those groups (`fk_qsa_attn_sparse` + `fk_qsa_attn_merge`). Below the budget (`pos + b ≤ 2048`) the dense path attends every token. The indexer is replicated across ranks, so selection costs no communication.
- **Speculative Decoding:** 5-layer parallel block drafter (`Qwen4-35B-A3B-DFlash2-FITQ-t6/drafter.fitq`, 469 MB on GPU 0, `0.18s` load, block size 8 = 1 anchor + 7 drafts) sharing the TP=2 `lm_head` with rollback-safe PLE/GDN/QSA state snapshots and GPU-grouped MoE verification.
- **Minimal dependencies:** only `serde_json`, `unicode-general-category`, and `unicode-normalization` in `Cargo.toml`; single HIP kernel file `kernels/fitq.cpp`.

## Measured Performance (Qwen4-35B-A3B, 2× R9700, `--release`, TP=2)

| Workload | Metric | Result |
|---|---|---|
| Single-token decode (`B=1`, `--no-draft`) | latency / throughput | `12.32 ms/step` (**81.2 tok/s**) |
| Verify step (`B=8`) | latency / ceiling | `20.80 ms/step` (**384.5 tok/s** ceiling) |
| Short prompt prefill | throughput | **709 tok/s** |
| DFlash2 lossless greedy — Rust code (200 tok, `--no-think`) | throughput (`tok/step`) | **164.4 tok/s** (`4.23 tok/step`, 0-byte diff vs `--no-draft`) |
| DFlash2 lossless greedy — Math reasoning (256 tok, thinking on) | throughput (`tok/step`) | **277.0 tok/s** (`7.29 tok/step`) |
| Live HTTP `/v1/chat/completions` — Rust code (160 tok) | throughput / TTFT | **200.2 tok/s** / `39.8 ms` TTFT |
| Single-token decode vs context (`B=1`, `--no-draft`, `qwen4_qsa_decode_latency_flat` synthetic prompt) | throughput at 1K / 8K / 32K / 64K ctx | 66.2 / **81.4** / 72.7 / 63.3 tok/s |

## Build

Requires ROCm (`hipcc`, default `/opt/rocm`, override via `ROCM_PATH`) and Rust 2024 edition:

```bash
cargo build --release
```

## CLI Usage

```bash
MODEL=/path/to/Qwen4-35B-A3B-FITQ

# Inspect FITQ container
./target/release/1337-engine inspect "$MODEL"

# Tokenize / render Qwen4 chat prompt
./target/release/1337-engine encode "$MODEL" "Hello, world!"
./target/release/1337-engine render "$MODEL" "What is 2 + 2?" --no-think

# Exact prompt NLL and perplexity
./target/release/1337-engine score "$MODEL" "The capital of France is Paris."

# Greedy generation (auto-loads sibling Qwen4-35B-A3B-DFlash2-FITQ-t6 if present)
./target/release/1337-engine gen "$MODEL" "Write a Rust binary search." --no-think --n 200
./target/release/1337-engine gen "$MODEL" "What is 17 * 23?" --n 256 --no-draft

# B=1 / B=8 decode benchmark + per-phase and Layer-0 kernel microbench
./target/release/1337-engine bench "$MODEL"

# Multi-protocol HTTP server (OpenAI Chat/Completions/Responses, Anthropic Messages, llama-native)
./target/release/1337-engine serve "$MODEL" --host 127.0.0.1 --port 8996 --ctx 65536
```

## HTTP Endpoints

- `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
- `POST /v1/chat/completions` (streaming SSE & sync, `reasoning_effort` / `enable_thinking`, structured `tool_calls`, `logprobs` + `top_logprobs`)
- `POST /v1/responses` (OpenAI Responses API)
- `POST /v1/messages`, `POST /v1/messages/count_tokens` (Anthropic Messages API)
- `POST /v1/completions`, `POST /completion`, `POST /tokenize`, `POST /detokenize`, `POST /apply-template`

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets

# GPU end-to-end parity tests (requires 2× R9700 + Qwen4 FITQ checkpoints on disk)
cargo test --release --bin 1337-engine qwen4_prefill_vs_decode_state_parity -- --ignored --nocapture
cargo test --release --bin 1337-engine qwen4_dflash2_lossless_greedy_parity -- --ignored --nocapture

# QSA indexer: oracle match, budget-boundary parity, verify/rollback, decode latency.
cargo test --release --bin 1337-engine qwen4_qsa -- --ignored --nocapture

# Qwen3.8-27B TP=1/2/3 plan validation and live GPU vs CPU oracle parity
cargo test --release --bin 1337-engine qwen38_27b -- --ignored --nocapture
```

The CPU reference oracle (`src/oracle/`) runs on any supported `QwenGeom` via `1337-engine qsa-oracle <model-dir> full 6000` (flags: `parity [N]`, `--out DIR`, `--perturb R`). It is an fp32 reference sharing only the FITQ decoder with the GPU engine.

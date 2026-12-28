> [!WARNING]
> This is experimental software under active development.
> **DO NOT USE IN PRODUCTION. USE AT YOUR OWN RISK.**
>
> - Only tested on AMD Radeon AI PRO R9700 (`gfx1201`) GPUs
> - Only Qwen4-35B-A3B, Qwen3.8-27B, and Qwen3.8-Flash-Next are currently supported
> - No support for any other hardware or models

# 1337 Engine

> 1337 (leet) speak for elite.

1337 Engine is a high-performance FITQ-native Rust + HIP local inference engine for **AMD Radeon AI PRO R9700** (RDNA4, gfx1201, ROCm 10.2) GPUs.  It's built for agentic work and long sessions.

1337 Engine implements the whole model as a single HIP kernel hand-tuned for this GPU.  There are no fallback paths or portability layers.


## What it does

- 1337 Engine streams `.fitq` weights directly on GPU
- Zero-copy tensor parallelism (TP=1, 2, 3) on AMD Radeon AI PRO R9700 RDNA4 GPUs
- Supports lossless speculative decoding (`Qwen4-35B-A3B-DFlash2-FITQ-t6`)
- Multi-slot concurrent serving with OpenAI compatible APIs

## Numbers

Lossless greedy speculative decoding of Qwen4-35B-A3B: 322 tok/s on 2x R9700 TP=2 (125.5 tok/s single-token without drafter)

## Quick start

```
git clone https://github.com/1337hero/1337-engine.git
cd 1337-engine
cargo build --release
./target/release/1337-engine serve /path/to/Qwen4-35B-A3B-FITQ --slots 8
```

Test the server:

```
curl http://127.0.0.1:8996/v1/chat/completions -d '{
    "model": "Qwen4-35B-A3B-FITQ",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "stream": false, "max_completion_tokens": 512
}'
```

## Features

- Qwen models:
  - `qwen4_moe` (Hyper-Connections, sparse attention QSA, MoE with Layer-1 PLE)
  - `qwen4_exp` (Hyper-Connections, sparse attention QSA, MoE with host-mapped Layer-1 PLE)
  - `qwen3_5` (RMSNorm, GQA attention)
- Tensor parallelism (TP=1, 2, 3) across AMD RDNA4 GPUs, HIP graphs, peer to peer GPU memory transfers (BAR1, SDMA)
- Up to 8 concurrent requests (`--slots 1..8`)
- GPU sampling (exact CPU parity)
- QSA sparse attention (2048 tokens per QSA layer)
- Lossless speculative decoding: 5-layer parallel block drafter (`Qwen4-35B-A3B-DFlash2-FITQ-t6`). Shares the TP=2 `lm_head` with rollback-safe PLE/GDN/QSA state snapshots and GPU-grouped MoE verification. Draft pass and verify block are batched across server slots (up to 8 slots x 8 rows per update), with per-slot drafter context rings fed by the target's taps on prefill and on verified tokens. A built-in 1-layer `mtp.*` block in a `.fitq` checkpoint is validated and loaded at startup (`src/qwen/weights/mtp.rs`) but is not yet wired into the decode loop.
- Minimal dependencies

## Measured Performance

### 2× R9700 (`--profile fast`, `TP=2`)

| Model / Workload | Metric | Result |
|---|---|---|
| `Qwen4-35B-A3B` single-token decode (`B=1`, HIP graph) | latency / throughput | `7.97 ms/step` (**125.5 tok/s**) |
| `Qwen4-35B-A3B` verify step (`B=8`, HIP graph) | latency / ceiling | `10.06 ms` (**795 tok/s** ceiling) |
| `Qwen4-35B-A3B` 2048-token prefill (`B=256`, WMMA + WY GDN + FlashAttn + FP16 SDMA) | latency / throughput | `463.8 ms` (**4,415 tok/s**) |
| `Qwen4-35B-A3B` fixed-prompt greedy DFlash2 (`bench --greedy`, 128 tok, `--no-think`) | throughput (`tok/step`) | **322.0 tok/s** (`12.33 ms/step`, `3.97 tok/step`, 128/128 exact) |
| `Qwen4-35B-A3B` DFlash2 lossless greedy, math reasoning (256 tok, thinking on) | throughput (`tok/step`) | `7.29 tok/step` (tok/s not re-measured post-Phase-B) |
| `Qwen3.8-27B` single-token decode (`B=1`, `plain8`, HIP graph) | latency / throughput | `27.48 ms/step` (**36.4 tok/s**) |
| `Qwen3.8-27B` 2048-token prefill (`B=256`, WMMA + FlashAttn + FP16 SDMA) | latency / throughput | `1,188 ms` (**1,724 tok/s**) |

Bench protocol numbers above, measured 2026-12-20 at `3ecb8c6` on GPUs 1+2.

## HTTP Endpoints

- `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
- `POST /v1/chat/completions` (streaming SSE & sync, `reasoning_effort` / `enable_thinking`, structured `tool_calls`, `logprobs` + `top_logprobs`)
- `POST /v1/responses` (OpenAI Responses API)
- `POST /v1/messages`, `POST /v1/messages/count_tokens` (Anthropic Messages API)
- `POST /v1/completions`, `POST /completion`, `POST /tokenize`, `POST /detokenize`, `POST /apply-template`


## CLI reference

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

# B=1 / B=8 decode, layer-0 microbench, and 2048-token prefill benchmark
./target/release/1337-engine bench "$MODEL" --prefill 2048

# Deterministic greedy fixed-prompt decode + DFlash2 A/B benchmark (prints token hash & parity)
./target/release/1337-engine bench "$MODEL" --greedy --runs 4 --n 128

# Hardware kernel trace via rocprofv3 (zero host-sync overhead)
./target/release/1337-engine profile "$MODEL" --batch 1 --steps 8
./target/release/1337-engine profile "$MODEL" --batch 256 --steps 2

# Multi-protocol HTTP server (OpenAI Chat/Completions/Responses, Anthropic Messages, llama-native)
./target/release/1337-engine serve "$MODEL" --host 127.0.0.1 --port 8996 --ctx 65536

# Concurrent slots: up to 8 sequences, shared paged KV pool of --ctx tokens, drafting on
./target/release/1337-engine serve "$MODEL" --host 127.0.0.1 --port 8996 --ctx 65536 --slots 8
```

## Verification

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets

# GPU end-to-end parity tests (requires 2× R9700 + Qwen4 FITQ checkpoints on disk)
cargo test --release --bin 1337-engine qwen4_prefill_vs_decode_state_parity -- --ignored --nocapture
cargo test --release --bin 1337-engine qwen4_dflash2_lossless_greedy_parity -- --ignored --nocapture

# Multi-slot batched decode, batched verify, batched DFlash2 drafting, and 64k pool parity
cargo test --release --bin 1337-engine multi_slot -- --ignored --nocapture
cargo test --release --bin 1337-engine qwen38_27b_batch_decode_parity -- --ignored --nocapture
cargo test --release --bin 1337-engine qwen38_27b_long_context_pool_parity -- --ignored --nocapture

# QSA indexer: oracle match, budget-boundary parity, verify/rollback, decode latency.
cargo test --release --bin 1337-engine qwen4_qsa -- --ignored --nocapture

# Qwen3.8-27B TP=1/2/3 plan validation and live GPU vs CPU oracle parity
cargo test --release --bin 1337-engine qwen38_27b -- --ignored --nocapture
```


---

## License

1337 Engine is licensed under the [**Apache License 2.0**](LICENSE) (Copyright 2026 1337 Hero, LLC). If you redistribute it or a fork, keep [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) intact.

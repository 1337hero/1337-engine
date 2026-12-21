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

### Concurrent Serving

served over HTTP on `:8996`, greedy, 64 output tokens, cold ~30-token prompts, `TP=2`, `--ctx 65536`; 27B at `8ddb129`, 35B no-draft at `b50afe0`, 35B with DFlash2 at `46060d2`)

| concurrency | 27B `--slots 8` | 35B `--slots 8` (no draft) | 35B `--slots 8` (`--draft-n 7`) | 35B `--slots 1` (no draft / draft) |
|---|---|---|---|---|
| 1 | 38.8 tok/s | 112.6 | 126.1 | 112.7 / 146.1 |
| 2 | 73.3 | 225.9 | 201.9 | 122.7 / 170.3 |
| 4 | 122.9 | 347.1 | 286.2 | 124.4 / 199.2 |
| 8 | 185.0 | 495.1 | 381.6 | 124.8 / 208.1 |

- 35B `--slots 8` step breakdown with DFlash2: draft **4.7 ms/step**, 64-row verify **28-34 ms/step**, acceptance **1.1-1.9 of 7** (~2.3 tok/update) on these generic prompts; at the `3.9 tok/update` the same-protocol gate sees, the 64-row update would land around 800 tok/s.
- Re-measured the 35B `--slots 8` rows on 2026-12-21 at `e1d27b8` with the same probe (c=1 and c=8, greedy, 64 tok): **131.7** no draft / **244.6** draft at c=1, **692.7** / **592.3** at c=8.
Those are 1.2-2x the table's cells, so the table and this re-measure are not the same protocol.
The table's absolute values have not been reproduced and want a single-protocol re-run across every cell before being compared to anything.
- 64k long context (27B, `--ctx 65536`, `--slots 8`): a 63.1k-token prompt completes (TTFT 83.5 s, ~760 tok/s prefill at depth); two 30.8k prompts run concurrently.
Two 38.6k prompts (77k > pool) get one 200 and one `503 engine is at capacity`; a 67.5k prompt gets `400 prompt is too long`.
Engine-level: two 32.7k slots fill 65,416 of 65,536 pool tokens and decode batched with identical tokens.

### Comparison vs Saber engine

Served same-protocol comparison vs Saber (BetterBench `--quick`, temp 0.7, thinking off, TP=2, same checkpoint/drafter), measured 2026-12-17 before the launch-fusion session: decode **295 vs 440 tok/s** (update p50 14.6 vs 9.6 ms, tok/update parity), prefill **3.8k vs 15.6k tok/s** at 8k depth.
Numbers only mean something with their protocol attached, see `ROADMAP.md` for full tables and caveats.

## HTTP Endpoints

- `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
- `POST /v1/chat/completions` (streaming SSE & sync, `reasoning_effort` / `enable_thinking`, structured `tool_calls`, `logprobs` + `top_logprobs`)
- `POST /v1/responses` (OpenAI Responses API)
- `POST /v1/messages`, `POST /v1/messages/count_tokens` (Anthropic Messages API)
- `POST /v1/completions`, `POST /completion`, `POST /tokenize`, `POST /detokenize`, `POST /apply-template`

Serving is multi-slot: `--slots N` (1..8) admits up to N concurrent sequences on one engine.
`--ctx` is both the per-request context limit and the total KV token budget shared by every slot (16-token pages, per-slot page tables; `--slots N` reserves N spare pages for per-slot page rounding).
A single sequence can still use the full `--ctx`; the pool costs ~2 GiB/card on 27B and ~0.7 GiB/card on 35B at `--ctx 65536` (the 35B QSA indexer cache adds ~40 MB per slot per card), independent of slot count.

- Each admission reserves the request's whole prompt up front.
Idle slots' cached prefixes are evicted to make room.
A request that cannot fit beside the active ones returns `503 engine is at capacity` (retryable).
A prompt longer than `--ctx - 1` returns `400`.
- With `--slots 2..8`, `finish` snapshots the finished sequence into a 4-entry LRU pool (35B, TP=2, `--ctx 65536`: `4 x 123.7 MiB = 494.9 MiB` across both cards).
A snapshot copies the slot's flat recurrent state device-to-device (GDN conv ring and state, QSA indexer tail and committed key groups, PLE conv ring, drafter context rings) and **pins** its KV pages instead of copying them.
The partial tail page is stored separately so a branch gets a page of its own to write into.
A later request whose prompt extends a snapshotted prefix restores it instead of re-prefilling with token 0 (a 2066-token follow-up turn reused 2039 cached tokens).
Restore is bit-identical to the un-restored run for tokens, row logits, `idx_kc` and drafter output.
Snapshots give up their pages before a live slot's cached state does, and only when that actually returns room.
Limits: a slot restored from a snapshot is charged its whole prefix against `--ctx`, so several branches off one snapshot over-count those shared pages; `--slots 1` keeps no snapshots.
- Decode batches one row per active slot.
Speculative decode is on by default when a drafter is loaded (`--draft-n 7`); each update is a batched up-to-64-row verify followed by one batched draft pass across slots.
`--no-draft` disables it.
`--slots > 1` with a drafter keeps drafting enabled; verify rows are capped at `MAX_VERIFY_ROWS = 64` (8 slots x 8).
- Speculative drafting requires a drafter anchored to the served target (the local DFlash2 drafter is anchored to Qwen4-35B-A3B).
Serve Qwen3.8-27B with `--no-draft`; the sibling auto-drafter lookup would otherwise pick the 35B drafter and fail the anchor check.
`--slots > 1` is supported for the dense 27B and the MoE+QSA 35B; the Flash-Next path (host-mapped PLE) shares the same code but has no local checkpoint.
- Long-context behaviour: prefills of multiple long prompts serialize (one prefill chunk runs per step, alternating with decode of the other slots).
The pool is a shared `--ctx` budget rather than a per-slot one.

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

### Fixture environment variables

The GPU and oracle tests below do not hardcode machine paths; they read fixture directories
from the environment. Tests that skip cleanly when a fixture is unset leave a `skipping:` line
in the log; ignored tests that need a fixture fail with a message naming the variable.

| Variable | Points at |
|---|---|
| `QWEN4_MODEL_DIR` | `Qwen4-35B-A3B-FITQ` directory |
| `DFLASH_DIR` | `Qwen4-35B-A3B-DFlash2-FITQ-t6` drafter directory |
| `QWEN38_MODEL_DIR` | `Qwen3.8-27B-FITQ` directory |
| `QWEN38_HF_DIR` | HF Signal-3.8-27B directory |
| `FITQ_VECTORS_DIR` | FITQ conformance vectors directory |
| `QSA_ORACLE_DIR` | oracle dump directory (default `/tmp/qsa_oracle`) |
| `QWEN38_TOK_GOLDEN` | Qwen3.8 tokenizer/chat golden file (default `/tmp/qwen38_tok_golden.json`) |
| `QWEN4_TOK_GOLDEN` | Qwen4 tokenizer/chat golden file (default `/tmp/qwen4_tok_golden.json`) |

The CPU reference oracle (`src/oracle/`) runs on any supported `QwenGeom` via `1337-engine qsa-oracle <model-dir> full 6000` (flags: `parity [N]`, `--out DIR`, `--perturb R`). It is an fp32 reference sharing only the FITQ decoder with the GPU engine.


---

## License

1337 Engine is licensed under the [**Apache License 2.0**](LICENSE) (Copyright 2026 1337 Hero, LLC). If you redistribute it or a fork, keep [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) intact.

Exceptions: downloaded model weights retain their respective upstream licenses.
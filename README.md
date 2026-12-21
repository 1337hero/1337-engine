# 1337 Engine

FITQ-native Rust + HIP inference engine for hybrid Qwen models (**Qwen4-35B-A3B**, **Qwen3.8-27B**, **Qwen3.8-Flash-Next**, with **DFlash2-FITQ-t6** lossless speculative decoding on Qwen4) targeting AMD Radeon AI PRO R9700 GPUs (RDNA4 / `gfx1201`, ROCm 7.2) at `TP = 1, 2, 3`.

## Architecture

- **Unified Qwen runtime (`src/qwen/`):** runtime `QwenGeom` parsed from `config.json` + `.fitq` metadata covering `qwen4_moe` (40L, 4-stream Hyper-Connections, QSA, 256-exp MoE, Layer-1 PLE), `qwen4_exp` (48L, 512-exp MoE, host-mapped PLE), and `qwen3_5` (64L dense GQA + SwiGLU, 1-stream RMSNorm), all streaming FITQ v1 (`plain8` + split-trellis `t4`/`t6`) directly on GPU.
- **Tensor Parallelism (`TP=1/2/3`), HIP Graphs, & Hybrid P2P:** `ShardPlan` cuts along 128-element FITQ Hadamard blocks, supports both intra-expert and whole-expert (`OwnedExperts`) MoE sharding, replicates KV/indexer heads when `kv_heads < tp`, supports VRAM-sharded or zero-copy host-mapped Layer-1 PLE, and replays every server-admitted shape (below- and above-budget QSA, plus the DFlash2 draft pass) from per-rank HIP Graphs with device-side per-row positions and slots: decode (`B<=8`, one row per slot), verify (`B<=64` rows = 8 slots x 8), and the batched draft pass. Decode/verify uses zero-sync BAR1 P2P (`fk_p2p_*`), up to 64 rows on the bf16 push path for verify; `B>=64` prefill switches to hardware SDMA `hipMemcpyPeerAsync` + `hipStreamWaitEvent` allreduce.
- **Multi-slot serving (`--slots 1..8`):** concurrent sequences share a 16-token paged KV pool sized by `--ctx` (per-slot page tables, identity-mapped when only one slot is in use) and each carries its own position, GDN conv ring + recurrent state, PLE n-gram hasher/conv ring, and QSA indexer key cache + partial group tail. Decode runs one batched forward with one row per active slot; verify runs up to 64 rows across slots and commits (GDN/PLE/indexer state + drafter context) per slot; a speculative draft pass covers every slot in one launch with per-slot 2048-row drafter context rings and a per-slot top-16 seam.
- **GPU Sampling & RDNA4 ISA Gate:** `fk_sample_topk_shard` computes per-shard top-`K` (`K<=256`) and exact softmax stats on GPU (`<=2 KB/row` DtoH vs `1 MB/row` FP32 logits) with exact CPU parity. `build.rs` compiles `kernels/fitq.cpp` with `--save-temps` and fails the build on any hot-kernel scratch spill or `>96` VGPR regression (`LEET_ISA_REPORT=1` prints the VGPR/wave table).
- **Tokenizers & chat protocols:** Qwen4 (`tiktoken.model` BPE + segment chat) and Qwen3.8 (`tokenizer.json` BPE/NFC + ChatML).
- **QSA sparse attention:** QSA layers attend a fixed `indexer_budget = 2048` tokens (512 groups of `indexer_compress_ratio = 4`, both from `config.json`). Group keys are the 4-token mean, zero-centred RMSNormed and RoPE'd at the group start; each query scores complete groups as `Σ_h relu(q_h · kc_g) / √128`, keeps the top 512 (lower group id wins ties) plus the ≤3 tail tokens of the incomplete group, and runs 8-way split-K online softmax over only those groups (`fk_qsa_attn_sparse` + `fk_qsa_attn_merge`). Below the budget (`pos + b ≤ 2048`) the dense path attends every token. The indexer is replicated across ranks, so selection costs no communication.
- **Speculative Decoding:** 5-layer parallel block drafter (`Qwen4-35B-A3B-DFlash2-FITQ-t6/drafter.fitq`, 469 MB, TP=1/2 sharded across both ranks with on-card BAR1 P2P top-16 merge, block size 8 = 1 anchor + 7 drafts) sharing the TP=2 `lm_head` with rollback-safe PLE/GDN/QSA state snapshots and GPU-grouped MoE verification. The draft pass and verify block are batched across server slots (up to 8 slots x 8 rows per update), with per-slot drafter context rings fed by the target's taps on prefill and on verified tokens. A built-in 1-layer `mtp.*` block in a `.fitq` checkpoint is validated and loaded at startup (`src/qwen/weights/mtp.rs`) but is not yet wired into the decode loop.
- **Minimal dependencies:** only `serde_json`, `unicode-general-category`, and `unicode-normalization` in `Cargo.toml`; single HIP kernel file `kernels/fitq.cpp`.

## Measured Performance (2× R9700, `--profile fast`, `TP=2`)

| Model / Workload | Metric | Result |
|---|---|---|
| `Qwen4-35B-A3B` single-token decode (`B=1`, HIP graph) | latency / throughput | `7.97 ms/step` (**125.5 tok/s**) |
| `Qwen4-35B-A3B` verify step (`B=8`, HIP graph) | latency / ceiling | `10.06 ms` (**795 tok/s** ceiling) |
| `Qwen4-35B-A3B` 2048-token prefill (`B=256`, WMMA + WY GDN + FlashAttn + FP16 SDMA) | latency / throughput | `463.8 ms` (**4,415 tok/s**) |
| `Qwen4-35B-A3B` fixed-prompt greedy DFlash2 (`bench --greedy`, 128 tok, `--no-think`) | throughput (`tok/step`) | **322.0 tok/s** (`12.33 ms/step`, `3.97 tok/step`, 128/128 exact) |
| `Qwen4-35B-A3B` DFlash2 lossless greedy — Math reasoning (256 tok, thinking on) | throughput (`tok/step`) | `7.29 tok/step` (tok/s not re-measured post-Phase-B) |
| `Qwen3.8-27B` single-token decode (`B=1`, `plain8`, HIP graph) | latency / throughput | `27.48 ms/step` (**36.4 tok/s**) |
| `Qwen3.8-27B` 2048-token prefill (`B=256`, WMMA + FlashAttn + FP16 SDMA) | latency / throughput | `1,188 ms` (**1,724 tok/s**) |

Bench protocol numbers above, measured 2026-12-20 at `3ecb8c6` on GPUs 1+2.

Concurrent serving (served over HTTP on `:8996`, greedy, 64 output tokens, cold ~30-token prompts, `TP=2`, `--ctx 65536`; 27B at `8ddb129`, 35B no-draft at `b50afe0`, 35B with DFlash2 at `46060d2`):

| concurrency | 27B `--slots 8` | 35B `--slots 8` (no draft) | 35B `--slots 8` (`--draft-n 7`) | 35B `--slots 1` (no draft / draft) |
|---|---|---|---|---|
| 1 | 38.8 tok/s | 112.6 | 126.1 | 112.7 / 146.1 |
| 2 | 73.3 | 225.9 | 201.9 | 122.7 / 170.3 |
| 4 | 122.9 | 347.1 | 286.2 | 124.4 / 199.2 |
| 8 | 185.0 | 495.1 | 381.6 | 124.8 / 208.1 |

- 35B `--slots 8` step breakdown with DFlash2: draft **4.7 ms/step**, 64-row verify **28-34 ms/step**, acceptance **1.1-1.9 of 7** (~2.3 tok/update) on these generic prompts; at the `3.9 tok/update` the same-protocol gate sees, the 64-row update would land around 800 tok/s. The 64-row verify runs the fused MoE back half since `MOE_FUSE_MAX_BATCH` moved from 8 to 64 rows (2026-12-21, GPUs 1+2, greedy, `.auto/served_probe.py decode <port> 8 64 0.0`, ctx 65536): verify **31.58 -> 30.40 ms/step**, c=8 total **596.0 -> 609.3 tok/s** with DFlash2, `--no-draft` **688.1 -> 692.7** (+0.7%, noise - b=1 rows never take the 64-row kernel), 320 fewer launches/step at B=64, greedy parity exact (8 slots x 8 rows: cos 0.9742483 / max_abs 4.0484 vs single-slot decode, identical on both arms; oracle-vs-decoy 1.00000000 / 0.00000), prefill unchanged (3766 vs 3775 tok/s @2k). That is ~2%: drafting at c=8 is still a net loss against no-draft (609 vs 693), so the remaining 64-row verify cost is compute, not launch gap.
- Re-measured the 35B `--slots 8` rows on 2026-12-21 at `e1d27b8` with the same probe (c=1 and c=8, greedy, 64 tok): **131.7** no draft / **244.6** draft at c=1, **692.7** / **592.3** at c=8. Those are 1.2-2x the table's cells, so the table and this re-measure are not the same protocol; the table's absolute values have not been reproduced and want a single-protocol re-run across every cell before being compared to anything.
- 27B/35B verify and drafting parity (GPU tests, `--ignored`): 64-row verify is bit-identical between full-accept and anchor-only-accept passes (`cos 1.00000000`, `max_abs 0.00000`); the same prompt prefilled on every slot drafts identically on all eight slots (per-slot rings/meta/top-16 seam isolated); 8-slot batched drafts match the single-slot drafter token-for-token, and verify row 0 matches the single-slot target's greedy next token.
- 64k long context (27B, `--ctx 65536`, `--slots 8`): a 63.1k-token prompt completes (TTFT 83.5 s, ~760 tok/s prefill at depth); two 30.8k prompts run concurrently; two 38.6k prompts (77k > pool) get one 200 and one `503 engine is at capacity`; a 67.5k prompt gets `400 prompt is too long`. Engine-level: two 32.7k slots fill 65,416 of 65,536 pool tokens and decode batched with identical tokens.

Served same-protocol comparison vs Saber (BetterBench `--quick`, temp 0.7, thinking off, TP=2, same checkpoint/drafter), measured 2026-12-17 before the launch-fusion session: decode **295 vs 440 tok/s** (update p50 14.6 vs 9.6 ms, tok/update parity), prefill **3.8k vs 15.6k tok/s** at 8k depth. Served exit gates at `3ecb8c6` (2026-12-20): B=8 DFlash2 update p50 **12.40 ms** against a `<=10.5 ms` target, and prefill **3,859 / 3,823 / 3,701 / 3,577 / 3,377 tok/s** at 2k / 8k / 16k / 32k / 64k against `10k+`. Numbers only mean something with their protocol attached — see `ROADMAP.md` and `HANDOFF.md` for the full tables and caveats.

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

## HTTP Endpoints

- `GET /health`, `GET /v1/models`, `GET /props`, `GET /slots`
- `POST /v1/chat/completions` (streaming SSE & sync, `reasoning_effort` / `enable_thinking`, structured `tool_calls`, `logprobs` + `top_logprobs`)
- `POST /v1/responses` (OpenAI Responses API)
- `POST /v1/messages`, `POST /v1/messages/count_tokens` (Anthropic Messages API)
- `POST /v1/completions`, `POST /completion`, `POST /tokenize`, `POST /detokenize`, `POST /apply-template`

Serving is multi-slot: `--slots N` (1..8) admits up to N concurrent sequences on one engine. `--ctx` is both the per-request context limit and the total KV token budget shared by every slot (16-token pages, per-slot page tables; `--slots N` reserves N spare pages for per-slot page rounding). A single sequence can still use the full `--ctx`; the pool costs ~2 GiB/card on 27B and ~0.7 GiB/card on 35B at `--ctx 65536` (the 35B QSA indexer cache adds ~40 MB per slot per card), independent of slot count.

- Each admission reserves the request's whole prompt up front; idle slots' cached prefixes are evicted to make room, a request that cannot fit beside the active ones returns `503 engine is at capacity` (retryable), and a prompt longer than `--ctx - 1` returns `400`.
- Snapshot pool: with `--slots 2..8`, `finish` snapshots the finished sequence into a 4-entry LRU pool (35B, TP=2, `--ctx 65536`: `4 x 123.7 MiB = 494.9 MiB` across both cards). A snapshot copies the slot's flat recurrent state device-to-device (GDN conv ring and state, QSA indexer tail and committed key groups, PLE conv ring, drafter context rings) and **pins** its KV pages instead of copying them; the partial tail page is stored separately so a branch gets a page of its own to write into. A later request whose prompt extends a snapshotted prefix restores it instead of re-prefilling with token 0 (a 2066-token follow-up turn reused 2039 cached tokens), and restore is bit-identical to the un-restored run for tokens, row logits, `idx_kc` and drafter output. Snapshots give up their pages before a live slot's cached state does, and only when that actually returns room. Limits: a slot restored from a snapshot is charged its whole prefix against `--ctx`, so several branches off one snapshot over-count those shared pages; `--slots 1` keeps no snapshots.
- Decode batches one row per active slot. Speculative decode is on by default when a drafter is loaded (`--draft-n 7`); each update is a batched up-to-64-row verify followed by one batched draft pass across slots. `--no-draft` disables it. `--slots > 1` with a drafter keeps drafting enabled; verify rows are capped at `MAX_VERIFY_ROWS = 64` (8 slots x 8).
- Speculative drafting requires a drafter anchored to the served target (the local DFlash2 drafter is anchored to Qwen4-35B-A3B). Serve Qwen3.8-27B with `--no-draft`; the sibling auto-drafter lookup would otherwise pick the 35B drafter and fail the anchor check. `--slots > 1` is supported for the dense 27B and the MoE+QSA 35B; the Flash-Next path (host-mapped PLE) shares the same code but has no local checkpoint.
- Long-context behaviour: prefills of multiple long prompts serialize (one prefill chunk runs per step, alternating with decode of the other slots), and the pool is a shared `--ctx` budget rather than a per-slot one — see the 64k checks above.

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

The CPU reference oracle (`src/oracle/`) runs on any supported `QwenGeom` via `1337-engine qsa-oracle <model-dir> full 6000` (flags: `parity [N]`, `--out DIR`, `--perturb R`). It is an fp32 reference sharing only the FITQ decoder with the GPU engine.

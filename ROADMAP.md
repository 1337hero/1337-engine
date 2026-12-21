## Framing

Saber Engine beats this engine on the same local Qwen4-35B-A3B-FITQ checkpoint. Same protocol (BetterBench `--quick`, T=0.7, thinking off, TP=2, same pack and same drafter), 2026-12-21: Saber `472.5 tok/s` at `9.2 ms` update p50 against 1337's `334.4 tok/s` at `13.1 ms` — 1.42x the step time at equal acceptance (`4.19` vs `4.08` tok/update). Radiance's `319-381 tok/s` is not a same-checkpoint number: it cannot read `.fitq`, so its Qwen4 arms are IQ8R `.rad` files and never belong in a same-protocol row. The goal is not to match those numbers on one machine — it is the right engine for 1–4 users on RDNA4. Every stage below is scoped to what those users need, not to a leaderboard.

## Guardrails

- Keep a single Cargo crate, three dependencies (`serde_json`, `unicode-general-category`, `unicode-normalization`), and a lean footprint (~35k LOC today across Rust runtime, CPU oracle, in-tree tests, and HIP C++; keep runtime growth tight).
- Keep unified runtime geometry in `src/qwen/` using `QwenGeom` and small block enums instead of `dyn` trait hierarchies or duplicate model crates.
- Stream and execute `.fitq` tensors directly on GPU (`plain8` + split-trellis `t4`/`t6`, universal `rot_in = 128` cut blocks). Do not repack weights on load.
- Require greedy parity against reference oracles before measuring speed at every stage, plus clean `cargo fmt --check`, `cargo clippy -- -D warnings`, and `cargo test`.
- Every step-latency PR reports launches/step alongside ms/step and greedy parity. Launch-count work is a first-class lever on RDNA4, not a side note (see the 2026-12-18 launch-bubble session).

## Target spectrum and R9700 scoreboard

All benchmarks target ArchBox (3x R9700, 96 GB total VRAM, 128 GB DDR4) using local BF16 checkpoints converted with `fitq` (`--role-widths`, `rot_in = 128`).

| Tier | Model | Arch (`3 GDN : 1 Attn`) | Target TP | Current `1337` | Radiance / Saber baseline | Goal |
|---|---|---|---|---|---|---|
| Dense | `Qwen3.8-27B` | 64L (`qwen3_5`), 1-stream RMS, dense GQA, SwiGLU | `TP=1, 2, 3` | Parity verified (`0.99998` cos vs CPU oracle); `plain8` `serve`: `36.4 tok/s` B=1 (`28.3 ms`), `1,708 tok/s` prefill (`TP=2`, HIP graphs) | Radiance `59-74 tok/s` (TP=2) | Match or beat Radiance on TP=2; scale to TP=3 |
| Mid MoE | `Qwen4-35B-A3B` | 40L (`qwen4_moe`), 4-stream HC, QSA, 256 exp, L1 PLE | `TP=2` | `129.6 tok/s` B=1 (`7.72 ms`), `310.4 tok/s` greedy DFlash2 (`11.94 ms/step`), `serve` `T=0.7`: `12.40 ms` update p50 B=8 (Gate 2, `198.5 tok/s`/stream), `3,859 tok/s` prefill `@2k` -> `3,377` `@64k`; same-protocol `334.4 tok/s` @ `13.1 ms` (2026-12-21) | Radiance `319-381 tok/s` (IQ8R, not same checkpoint); Saber FITQ `440-472 tok/s` (`9.2 ms` upd, `9.4k-12.7k` prefill); same-protocol (2026-12-21): Saber `472.5 tok/s` @ `9.2 ms` | `110+ tok/s` B=1, `440+ tok/s` tree spec, `11k+ tok/s` prefill |
| Big MoE | `Qwen3.8-Flash-Next` | 48L (`qwen4_exp`), 4-stream HC, QSA, 512 exp, L1 PLE | `TP=3` | Engine/planner ready (`qwen4_exp`, `TP=3`, host PLE); no local checkpoint yet | Radiance `203.8 tok/s` (TP=2, PCIe-bound) | 100% VRAM experts on TP=3 (`~21 GiB/card`), host-pinned L1 PLE, `250+ tok/s` |

### Reading these numbers

Three protocols, never mixed. **Bench:** `.auto/e2e.sh` (greedy, B=1 and DFlash2, `target/fast`). **Same-protocol vs Saber:** BetterBench `--quick`, temp 0.7, thinking off, TP=2, same checkpoint and drafter — Saber only, since Radiance has no FITQ reader and its Qwen4 numbers are cross-quant. **Served gate:** `.auto/served_bench.sh` (`--no-think`, T=0.7, cold prompts, streaming TTFT, 128 max tokens, ctx 65536). A number without its protocol means nothing.

GPU numbers name their devices. The gates run on the compute cards only (GPUs 1+2, `HIP_VISIBLE_DEVICES` from `gpu-order.sh export --compute-only`) through `.auto/isolated.sh <cmd>` or `.auto/served_bench.sh`, which eject the co-tenant off those cards and restore it on exit. A profile that lands on card 0 (the desktop card) reads ~2.9 ms/step slow and invents a rank desync that does not exist. Scoreboard numbers are current as of 2026-12-20 @ `3ecb8c6`; `HANDOFF.md` holds the full tables and the protocol caveats.

## Stage 1: unified Qwen geometry, `TP=1/2/3`, and BAR1 P2P

> **Status:** Complete for `Qwen4-35B-A3B` and `Qwen3.8-27B` (PRs #6–#11, #10 verified on `TP=1/2/3`). `Qwen3.8-Flash-Next` engine/planner support is landed and unit-tested, awaiting a local checkpoint.

Generalize the Qwen4 TP=2 engine to cover the `qwen4_moe`, `qwen4_exp`, and `qwen3_5` families across one, two, or three GPUs.

- Replace compile-time Qwen4 dimensions in `src/qwen/` with `QwenGeom` parsed from `config.json` and `.fitq` metadata. Parameterize layer execution with closed enums: `ResidualKind::{HyperConn4, RmsNorm}`, `AttnKind::{Qsa, DenseGqa}`, `FfnKind::{MoeRoutedShared, DenseSwiGlu}`, and `Option<PleConfig>`.
- Build `ShardPlan` for `TP=1, 2, 3` on `128`-element FITQ Hadamard cut boundaries:
  - Replicate KV and QSA indexer projections when `kv_heads < tp`.
  - Split grouped GDN heads along whole key-head groups, such as `(6, 5, 5)` k-heads (`(18, 15, 15)` v-heads) on `TP=3`.
  - Support owned-expert MoE sharding (`(171, 171, 170)` whole experts on `TP=3` Flash-Next) alongside intra-expert `128`-block splitting.
  - Add zero-copy host-pinned Layer-1 PLE gather over PCIe (`< 3 us/step` for Flash-Next's `~26.7 GiB` `t4` n-gram table, keeping all 96 GB VRAM free for weights and KV).
- Delete the host-pinned `fk_xchg` DDR4 bounce buffer and replace it with direct BAR1 P2P pull allreduce inside `hc_inject` and `rmsnorm` with atomic step flags for `TP=2` and `TP=3` (no-op on `TP=1`).
- Exit gate: zero-diff greedy parity on `Qwen4-35B-A3B` (`TP=2`), plus oracle parity and end-to-end generation on locally converted `Qwen3.8-27B` (`TP=1/2/3`) and `Qwen3.8-Flash-Next` (`TP=3`).

## Stage 1.A: HIP graphs, RDNA4 occupancy, and ISA gating

> **Status:** Complete (`f1d712e`–`e483cf9`). Hot kernels are at 50–72 VGPR / 0 scratch / 16 waves per SIMD (`build.rs` gated). Per-rank HIP graphs moved `Qwen4-35B-A3B` `TP=2` `B=1` from `11.82` to `11.06 ms/step` (`84.6` -> `90.5 tok/s`, `+7.0%`), DFlash2 greedy from `127.1` to `131.1 tok/s` (`+3.1%`), `N=16` verify to `22.10 ms/step`, and `Qwen3.8-27B` `TP=2` `B=1` from `31.30` to `30.16 ms/step` (`31.9` -> `33.2 tok/s`, `+4.1%`) with zero-diff greedy parity across below- and above-budget QSA.

Cut the ~2400 host kernel launches per `B=1` step (~28 per rank per GDN layer, ~36 per
QSA layer, 40 layers, `TP=2`) and stop guessing at the kernel ISA.

- Replace the per-kernel `hipEventRecord` layer in `src/qwen/profile.rs` with `rocprofv3
  --kernel-trace --stats` plus a `hipcc --save-temps` VGPR/ISA gate (`build.rs` already
  exposes `LEET_KERNEL_FLAGS`). Sum(duration x count) against wall time gives the
  launch-gap fraction; host-side `forward_inner` time against synced wall time says
  whether the step is submission-bound.
- Template `IS_T6` in `k_fitq_moe_pairs_k256` and `k_fitq_moe_grouped_k256`. At `98`
  VGPR the grouped down-projection sits 2 over the 96-VGPR / 12-wave cliff, and the
  runtime `if (is_t6)` blocks load scheduling inside the unrolled K-loop (`2186` insns,
  `16` `v_wmma`, `107` `s_wait_loadcnt`). Target `<= 96` VGPR, 16 waves/SIMD.
- Move `pos0` from a host kernel argument to a device-resident position buffer across
  the 8 Qwen and 3 DFlash2 kernels that take it, so the step becomes shape-fixed.
- Capture fixed-shape HIP Graphs per rank: decode `B=1` (`commit=true`) and verify
  `B=16` (`commit=false`), each in a below-budget and above-budget QSA variant. Keep
  token and PLE row-id uploads, the end-of-step `best` DtoH, and host-driven
  `commit_verify` outside the graph.
- Exit gate: unchanged greedy parity on `Qwen4-35B-A3B` `TP=2` at `B=1` and `N=16`
  verify, `ms/step` recorded before and after the `IS_T6` template and the graph
  capture, and a VGPR table in the PR body.

## Stage 2: RDNA4 decode and prefill speed

> **Status:** Complete. All four deliverables and the `serve` parity fixes landed and passed CPU/GPU/oracle gates (`qwen4_prefill_vs_decode_state_parity` `cos=1.0000000, max_abs=0.0000000`, `qwen4_dflash2_lossless_greedy_parity`, `qwen38_27b_gpu_vs_oracle_and_tp_parity`):
> - Server-admitted `B<=8` decode and `B<=16` verify HIP graphs + graph-captured batched GPU top-K/softmax-stats sampling (`SampleTopK::{None, Top32, Top256}`, `<=2 KB/rank` DtoH for `top_k<=32`, `0 ms` greedy overhead, exact CPU parity) + `StepMode::DecodeOne` in-kernel commit path when `draft_n == 0`.
> - Decode/verify kernel optimization: 1024-thread `hc_norm_quant_inject` & `had_quant_2048`, `BT=4` IU8-WMMA `hc_up_combine` with 0-ULP `BT=1` reduction parity, exact-order `KS=4` `plain8_sdot4`, `BT=4` `bf16_gemm` & `shared_gate_up_swiglu`, zero-barrier wave32 `had_quant_128` & `moe_route_256`, 8-warp `moe_down_unrot_reduce_k8`, 512-thread `float4` `rmsnorm`, and 64-block `argmax_fast` -> `Qwen4-35B-A3B` `B=1` `9.02 ms/step` (`110.8 tok/s`), greedy DFlash2 `192.5 tok/s`; `Qwen3.8-27B` `B=1` `serve` `28.3 ms/step` (`36.4 tok/s`).
> - Dedicated `B>=64` (`MAX_BATCH=512`) prefill path + sliding-window deferred DFlash2 `store_context`: `NW=8` `M=64` plain8 WMMA, dual-tiled HC, 32x32 BF16 WMMA, 1-pass `moe_group`, FP16 SDMA P2P, chunk=64 BF16-WMMA WY GDN, and FP16-WMMA FlashAttention-2 -> `Qwen4-35B-A3B` served TTFT `89.3` -> `53.8 ms`, `T=0.7` update p50 `22.49` -> `18.88 ms`, served prefill `1,675` -> `4,061 tok/s` (`<=6k` depth); `Qwen3.8-27B` served prefill `1,708 tok/s`. These are Stage 2's own gates; the Stage 2.5 and later runs above supersede the Qwen4 numbers.

Hit Radiance-class raw step latency and prefill throughput across all three models at once.

- Extend the Stage 1.A HIP graphs to `B=8` and to the sampled path, so every shape the server admits replays from a graph.
- Move argmax, temperature, top-k, and top-p sampling onto the GPU to eliminate `1 MB/row` FP32 logit DtoH copies during `T > 0` verification.
- Profile and fuse `B=1` and `B=8/16` critical paths across `27B`, `35B`, and `Flash-Next` (`12.3 ms` -> `~8.5-9.0 ms` target on Qwen4 `B=1`).
- Build a dedicated prefill path (`709` -> `10k+ tok/s`):
  - `M=32/64` tiled INT8 WMMA GEMM and grouped MoE prefill so FITQ tiles decode once per prompt tile instead of once per row.
  - Chunked parallel GDN scan (`chunk = 64`).
  - Dense causal attention fast-path when `pos <= 2051` (exact match to QSA below budget 2048) and selective last-token `lm_head`.

## Stage 2.5: Saber-class step latency and long-context prefill

> **Status (2026-12-21 @ `bbe43ed`):** Phase A (serve plumbing) and Phase B (kernel sprint) landed, plus the 2026-12-18 launch-bubble session and the 2026-12-20 fusion batch: the B=8 verify trace is **489.7 launches/rank** (down from 1086; ~660 with the drafter's share). Phase C (prefill) is **not started**. Exits measured on GPUs 1+2: **Gate 2 `12.40 ms` served B=8 DFlash2 update p50**, single-stream weighted `13.1 ms` (target `<= 10.5`, 1.18x off; was 14.41), **Gate 1 `3,859 / 3,823 / 3,701 / 3,577 / 3,377 tok/s`** at 2k / 8k / 16k / 32k / 64k depth (target `10k+`, 2.8-4.3x off; same-protocol BetterBench prefill `3,797 -> 3,331` against Saber's `9,357 -> 12,092`); greedy chain decode `310.4 tok/s` against the gate's `330+`.
>
> **Where the decode gap is, both engines under `rocprofv3` on the same pack, TP=2, w=8** (`.auto/1337_census_*`, `.auto/saber_census_*`, 2026-12-21): 1337 runs **668 verify kernels/rank** at a `4.0 us` per-node dispatch floor (`2.67 ms` bubble) against Saber's **~400**, and **9.40 ms active against their ~7.3**, measured as `12.28 ms` / `10.17 ms` spans. Saber's own served ledger agrees: `7.64 ms` target device span + `0.96 ms` drafter = `9.26 ms` wall, against our `10.98 + 2.03 = 13.01 ms`. Acceptance is already at parity (`4.19` vs `4.08` tok/update), so the whole 1.42x is step time. It decomposes:
>
> | role | 1337 (kernels, ms) | Saber (kernels, ms) | gap |
> |---|---|---|---|
> | HC chain (down + up, per side) | 158, `2.40` (`20.0` + `10.5 us`) | 78, `1.06` (`13.6 us`, one `*_du_combine` launch) | **1.34 ms + 80 nodes** |
> | GDN update (conv, recur, norm) | 90, `0.69` (3 launches/layer) | 30, `0.48` (`*_gdn_fused_update`, 1 launch) | **0.21 ms + 60 nodes** |
> | routed + shared MoE | 120, `3.47` (`back_half` 69.9 us) | ~80, `3.16` (`front` 9.5 + `back` 60 us) | 0.31 ms + 40 nodes |
> | dense projections | 83, `1.53` (`18.4 us`) | 80, `1.90` | -0.37 ms (we win) |
> | drafter | 144, `1.45` | ~25, `0.55` | **0.90 ms + 120 nodes** |
> | small singles (`had_out128` 42, `had_quant_2048` 12, `gdn_conv` 30, `sample_topk` 2, `commit_verify` 1) | 87, `0.48` | - | 0.35 ms of dispatch |
>
> Ordered lever list, all of it a copy of what Saber already runs: (1) fuse the HC down+up into one cooperative launch per side (`-1.34 ms`, `-80` nodes), (2) fuse the GDN conv+recurrent update (`-0.21 ms`, `-60` nodes), (3) slim the drafter from 144 to ~25 launches (`-0.90 ms`, `-120` nodes), (4) fold `shared_down_add` into `moe_back_half` and `moe_route` into the front (`-0.31 ms`, `-40` nodes), (5) fold the small singles into their neighbours (`-0.35 ms`, `-84` nodes). That sums to `~3.6 ms` and lands the served step at `~9.4 ms`. Every bullet below except the QSA prefill item has landed.

Close the remaining `12.40 ms` -> `~9.5 ms` served DFlash2 update p50 (`198 tok/s`/stream) and `1.6k` -> `11k+ tok/s` above-budget QSA prefill gap against Saber Engine on the same `Qwen4-35B-A3B-FITQ` checkpoint before adding tree speculation.

- Store GDN recurrent state in FP16 (`31.5 MB` across two cards so it fits inside RDNA4's 64 MB Infinity Cache) and replace the `504 MB/step` 8-row FP32 verify snapshots and 30-layer `hipMemcpyAsync` commit copies with a single multi-layer state-advance or base+replay launch (`~1.3 ms/step`).
- Shard the 5-layer DFlash2 drafter across `TP=2`, fuse `conv + quant`, `silu + quant`, and `qkv + table RoPE`, and merge the `top16` candidate seam on-card over BAR1 P2P so drafting runs as one `TP=2` graph with a single `28-byte` DtoH readback (`~2.2 ms/step`).
- Replace non-posted BAR1 pull FP32 allreduces with posted BAR1 push BF16 writes fused into `out_proj` and `o_proj` epilogues, stage `rot_in = 128` Hadamard + `int8` quantization inside the trunk GEMM's LDS prologue, and collapse HyperConnection mixing from 4 launches to 2 (`~2.5 ms/step`).
- Quantize `exact` BF16 shared experts (`240 MB`) in memory on load or fuse shared + routed back-half reduction, and use LDS-only `s_barrier` slab prefetch in grouped MoE (`~1.2 ms/step`).
- Build block-union sparse QSA prefill (`pos > 2048`): score and union top-K KV blocks across 64 query rows per tile, run FP16-WMMA FlashAttention over the selected blocks. Sparse QSA alone is 13% of GPU busy at 12k depth (the scalar fallback) and attention + QSA index is 19%, but the gate is the **61% non-GEMM per-token work** (HC chain 15%, residual exchange 15%, MoE 13%, GDN 11%, shared expert 7%, quant/out 7%), so this item cannot close a 3.8x gap on its own. **Chunk size is measured dead** — 512 -> 2048 buys +2%, 8192 is -23% — and a chunk past `pos0 + b > 2048` sends the whole chunk to the scalar path, so making that predicate per-row is the prerequisite for any chunk work rather than a lever itself.
- Exit gate: zero-diff greedy parity (`cos = 1.0000000` prefill-vs-decode and lossless DFlash2 chain parity), `<= 10.5 ms` served `B=8` DFlash2 update p50 (`330+ tok/s` chain decode before Stage 3 tree speculation), and `10k+ tok/s` served prefill from `2k` through `64k` depth.

## Stage 3: tree speculation and native MTP

> **Status:** Not started, and **not the decode gap**: under the same protocol our acceptance is already at parity with Saber (3.91 vs 3.96 tok/update). Tree speculation is an absolute-throughput gain, not a way to close the 1.18x step-time gap.

Increase accepted tokens per target pass and support checkpoints without external drafter files.

- Upgrade DFlash2 from a linear `B=8` chain to a 16-row `K=15` candidate tree verified in a single target pass via a `u16` ancestor bitmask in QSA/GQA and tree-aware GDN state advancement.
- Load built-in 1-layer `mtp.*` weights directly from `.fitq` checkpoints so `Qwen3.8-27B` and `Qwen3.8-Flash-Next` run speculative decoding from a single file. **Loader landed** (2026-12-21): `mtp.fc.weight` presence probe, target-anchor check, shard-plan-driven shapes and rotation validation, and the 15-tensor block uploaded per rank — validated against the real `Qwen3.8-27B-FITQ` header (15 `mtp.*` tensors and the 5 shared `MTP.in.*` sign records); a checkpoint with no `mtp.*` tensors still loads exactly as before. The decode wiring is still open: `mtp.fc` needs `concat(pre_fc_norm_embedding, pre_fc_norm_hidden)` materialised on device (rot_in 2048 over 10240 columns), then one dense layer and the target's shared `lm_head`, so nothing is drafted from it yet.

## Stage 4: paged KV and agentic serving

> **Status:** Not started. The crash that blocked concurrent requests (a bf16 P2P push/recv counter desync) is fixed, so the gate can now be measured honestly. Measured 2026-12-17: 48/48 ok at concurrency 1/2/4/8, but aggregate throughput flat at ~213 t/s against Saber's 342 / 466 / 615 / 768 — `n_slots = 1` serializes (`src/qwen/engine.rs` asserts it).
>
> **Constraint that ordered the work:** the routed-MoE back half, the per-pair counters and the fused HC mix were all gated at `MOE_FUSE_MAX_BATCH = 8`, so 8 slots x 8 verify rows (64) fell back to the unfused sequence. The **routed-MoE window is now 64 rows** (2026-12-21, GPUs 1+2): greedy parity exact at 8 slots x 8 rows, 64-row verify `31.58 -> 30.40 ms/step`, served c=8 DFlash2 `596.0 -> 609.3 tok/s` (+2.2%), `--no-draft` flat at +0.7% (it never takes the 64-row kernel), 320 fewer launches/step at B=64, prefill unchanged. That is ~2%, so drafting at c=8 is still a net loss against no-draft (`609` vs `693`): what is left of the 64-row verify is compute, not launch gap. The **HC mix stays gated at 8** - `fk_hc_norm_quant_inject_down` is held there because the `plain8_sdot4` rowtile mapping is slower past 8 tokens (14.0 vs 32.7 us at B=16), not because of a counter, so widening it is a kernel redesign that needs its own measurement.

Make `1337-engine` a production backend behind `llama-swap` for multi-turn coding harnesses.

- Add a 16-token paged KV cache (FP16 and FP8/i8) for `n_slots = 2..8` continuous batching and shared prefix blocks. The cache lives on GPU with the KV weights (RDNA4's 32 GB per card leaves ~27 GiB headroom for cache at `ctx 65536`); host-RAM paging is not planned.
- Snapshot `(GDN state, conv1d window, PLE n-gram tail)` into a bounded LRU pool at chunk and turn boundaries so branching agent turns reuse prefixes without re-prefilling from token 0. **Turn boundaries landed** (2026-12-21): 4-entry LRU pool, KV pages pinned by reference rather than copied (35B TP=2 `--ctx 65536`: `4 x 123.7 MiB = 494.9 MiB`), restore bit-identical to the un-restored run for tokens, row logits, `idx_kc` and drafter output, served follow-up turn reused 2039 of 2066 prompt tokens. Chunk-boundary snapshots are still open, as is the FP8/i8 KV half of the bullet above; each restored slot is charged its whole prefix against `--ctx`, so several branches off one snapshot over-count the shared pages.
- Define the 1–4 user long-context path: with a 65536-token ceiling and no external store, document the eviction or compression behavior a 4-user agent session will actually run.

## Stage 5: operational signal (post-gate)

The scoreboard is a research artifact (one-time snapshots in `ROADMAP.md` and `HANDOFF.md`). After the Stage 4 exit gate, add a small always-on signal for 1–4 users: a lightweight metrics line in `serve` (requests in flight, tokens/s, TTFT and inter-token percentiles) behind one flag, plus a standing run of the three benchmark protocols that keeps the scoreboard fresh. No dashboards, no multi-user auth, no external store — this stage exists so the next stage's numbers come from a running service, not a one-off measurement.

## Deferred

- GPU SyA trellis kernels (`t2`, `t2p5`, `t3`, `t3p5`, `t5`) for stock sub-4-bit mixed FITQ packs (`3.20 bpw`). `--role-widths` (`t4/t6 + plain8`) covers all Stage 1-4 targets.
- Lazy-loaded `int8row` vision tower (`model.visual.*`) and mRoPE image token injection once text serving is complete.

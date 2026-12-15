#!/usr/bin/env python3
"""QSA indexer oracle — ground truth for the feat/qwen4-qsa-indexer PR.

Runs a long prompt through the REAL transformers Qwen4ExpTextAttention (with its
QSAIndexer) on all 10 QSA layers, plus the stage-2.2-verified manual pipeline for
GDN/MoE/HC/PLE. Because the real indexer+selection code path is what the engine
must replicate, this script is authoritative for:

  * selected group indices per query position (score-ordered, -1 padded),
  * compressed group keys (idx_kc),
  * layer-3 attention output (post o_proj, pre HC-inject),
  * final logits,
  * prefill-vs-decode boundary behavior (single forward over P+S tokens; the
    engine's own prefill/decode parity test covers chunk invariance).

Modes:
  full    (default) T=6000 tokens, dumps layer-3 + logits.
  parity  P=4090 prefill + S=20 decode steps as one forward of P+S tokens;
          dumps per-position data for the decode region.

Every QSA layer (3, 7, ..., 39) is dumped at the final position:
`layer{l}_topk_groups_last.i32`, `layer{l}_after_attn_last.f32`, `layer{l}_idx_kc.f16`;
layer 3 also gets its full-sequence dumps for the older checks.

Environment:
  QSA_OUT=/tmp/qsa_oracle       output directory
  QSA_PERTURB=0                 if >0, add this relative RMS noise to the hidden right
                                after layer 3 (chaos-sensitivity probe)

Requires torch + a transformers build that ships qwen4_exp and the fitq reader
(use the fitq repo venv):
  cd /home/mikekey/Experiments/fitq && .venv/bin/python <repo>/tools/qwen4_qsa_oracle.py full 6000

Outputs:
  /tmp/qsa_oracle/{meta.json, *.f32, *.f16, *.i32}  sidecar for Rust tests
  /tmp/qwen4_qsa_oracle.npz                          full dump (python analysis)
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = Path("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ")
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, "/home/mikekey/Experiments/fitq")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fitq.format.reader import HxFile
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextAttention,
    Qwen4ExpTextRotaryEmbedding,
)
from transformers.cache_utils import DynamicCompressedLayer, DynamicLayer
import tiktoken
from encoding_qwen4 import Qwen4ChatEncoder

import qwen4_oracle as O

DEV = torch.device("cuda:0")
OUT = Path(os.environ.get("QSA_OUT", "/tmp/qsa_oracle"))
PERTURB = float(os.environ.get("QSA_PERTURB", "0"))
OUT.mkdir(exist_ok=True)
QSA_LAYERS = list(range(3, 40, 4))  # 3, 7, ..., 39
BUDGET = 2048  # config.indexer_budget (token budget)
GROUP = 4  # config.indexer_compress_ratio
NGRP = BUDGET // GROUP  # 512 selected groups
IDX_DIM = 128
IDX_HEADS = 4


def build_encoder():
    pat_str = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    ranks = {}
    for line in (MODEL_DIR / "tiktoken.model").read_text("utf-8").splitlines():
        if line.strip():
            b64, r = line.split()
            ranks[base64.b64decode(b64)] = int(r)
    cfg = json.loads((MODEL_DIR / "tokenizer_config.json").read_text("utf-8"))
    known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    first_sp = len(ranks)
    sp = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first_sp, first_sp + 276)}
    return tiktoken.Encoding(name="qwen4", pat_str=pat_str, mergeable_ranks=ranks, special_tokens=sp)


def make_ids(n_tokens: int) -> list[int]:
    """Deterministic ~n_tokens prompt: a long technical passage, repeated with
    paragraph variation so the model has something coherent to condition on."""
    enc = build_encoder()

    class Shim:
        def tokenize_segment(self, t, a):
            return enc.encode(t, allowed_special="all") if a else enc.encode(t, disallowed_special=())

    chat = Qwen4ChatEncoder(Shim())
    body = (
        "The GPU inference engine loads the model file once at startup and memory-maps it so that "
        "weights stream directly from disk during the first forward pass. Each transformer layer "
        "contains a hyper-connection block that mixes four residual streams, an attention block "
        "that either runs a gated delta network recurrence or a grouped-query attention head with "
        "a sparse indexer, and a mixture-of-experts feed-forward network that routes every token "
        "to eight of two hundred fifty-six experts. The sparse indexer compresses the key history "
        "into groups of four tokens, scores every completed group against the current query with a "
        "rectified dot product, and keeps only the highest-scoring groups within a fixed token "
        "budget, which lets attention stay flat in latency as the context grows. Position encoding "
        "uses rotary embeddings on the first sixty-four dimensions of each head with a large base, "
        "and the cache stores compressed keys in half precision to bound memory. During decoding "
        "the engine verifies a block of draft tokens in parallel, commits the accepted prefix, and "
        "rolls back any speculative state so the next step continues exactly where the accepted "
        "tokens end. Benchmarks record prompt throughput and token latency separately, hold the "
        "sampling temperature and seed fixed across arms, and compare builds only under an agreed "
        "protocol so that measured differences reflect real kernel changes. "
    )
    segs = chat.encode(
        [{"role": "user", "content": body}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids: list[int] = []
    for s in segs:
        ids.extend(
            enc.encode(s.text, allowed_special="all") if s.allow_special else enc.encode(s.text, disallowed_special=())
        )
    per = max(1, len(ids))
    reps = n_tokens // per + 1
    while True:
        segs = chat.encode(
            [{"role": "user", "content": body * reps}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = []
        for s in segs:
            ids.extend(
                enc.encode(s.text, allowed_special="all") if s.allow_special else enc.encode(s.text, disallowed_special=())
            )
        if len(ids) >= n_tokens:
            break
        reps += 1
    return ids[:n_tokens]


def load_attention(hx: HxFile, cfg: Qwen4ExpTextConfig, l: int) -> Qwen4ExpTextAttention:
    attn = Qwen4ExpTextAttention(cfg, l).to(DEV).float()
    p = f"model.language_model.layers.{l}.self_attn."
    attn.q_proj.weight.data.copy_(hx.weight(p + "q_proj.weight").to(DEV).float())
    attn.k_proj.weight.data.copy_(hx.exact_tensor(p + "k_proj.weight").to(DEV).float())
    attn.v_proj.weight.data.copy_(hx.exact_tensor(p + "v_proj.weight").to(DEV).float())
    attn.o_proj.weight.data.copy_(hx.weight(p + "o_proj.weight").to(DEV).float())
    attn.q_norm.weight.data.copy_(hx.exact_tensor(p + "q_norm.weight").to(DEV).float())
    attn.k_norm.weight.data.copy_(hx.exact_tensor(p + "k_norm.weight").to(DEV).float())
    ix = p + "indexer."
    attn.indexer.index_qk_proj.weight.data.copy_(hx.exact_tensor(ix + "index_qk_proj.weight").to(DEV).float())
    attn.indexer.q_layernorm.weight.data.copy_(hx.exact_tensor(ix + "q_layernorm.weight").to(DEV).float())
    attn.indexer.k_layernorm.weight.data.copy_(hx.exact_tensor(ix + "k_layernorm.weight").to(DEV).float())
    return attn


def compression_counts(t: int, past: int) -> torch.Tensor:
    """Cumulative valid-token counts for a single unpadded sequence, matching
    create_compression_mask with attention_mask=None: [past, past+t]."""
    return torch.arange(past, past + t + 1, dtype=torch.long, device=DEV).unsqueeze(0)


def run_pipeline(
    hx: HxFile,
    cfg: Qwen4ExpTextConfig,
    ids: list[int],
    attns: dict[int, Qwen4ExpTextAttention],
) -> dict:
    """Full layer-by-layer forward. QSA layers use the real attention module;
    GDN/MoE/HC/PLE use the verified stage-2.2 manual replicas."""
    t0 = time.time()
    dev = DEV
    T = len(ids)
    dumps: dict[str, np.ndarray] = {}

    # RoPE: real rotary embedding, cross-checked against the manual formula.
    pos = torch.arange(T, dtype=torch.float32, device=dev)
    position_ids = pos.view(1, T).expand(3, 1, T).contiguous()
    rot = Qwen4ExpTextRotaryEmbedding(cfg).to(dev)
    cos, sin = rot(torch.zeros(1, T, cfg.hidden_size, device=dev), position_ids)
    cos = cos.reshape(T, -1)[..., :64]
    sin = sin.reshape(T, -1)[..., :64]
    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    # fp32 angle rounding grows with position (~2.4e-4 at 6k); layout is what we verify.
    print(f"rope check: max|cos diff|={(cos - emb.cos()).abs().max().item():.2e}", flush=True)
    assert torch.allclose(cos, emb.cos(), atol=1e-3), "rope mismatch vs manual formula"
    assert torch.allclose(sin, emb.sin(), atol=1e-3), "rope mismatch vs manual formula"
    cos3, sin3 = cos.unsqueeze(0), sin.unsqueeze(0)  # [1, T, 64] for the module

    from transformers.cache_utils import DynamicCache

    cache = DynamicCache(config=cfg)
    for l in attns:
        while len(cache.layers) <= l:
            cache.layers.append(DynamicLayer())
        if not isinstance(cache.layers[l], DynamicCompressedLayer):
            cache.layers[l] = DynamicCompressedLayer()
    print(f"cache layer3 type: {type(cache.layers[3]).__name__}", flush=True)

    captured = {}

    def mk_hook(l):
        def hook(_mod, _inp, out):
            captured[l] = out.detach()

        return hook

    for l, m in attns.items():
        m.indexer.register_forward_hook(mk_hook(l))

    emb_t = hx.table_rows("model.language_model.embed_tokens.weight", ids).to(dev).float()
    hidden = emb_t.repeat(1, 4)  # [T, 8192]
    dumps["embed"] = emb_t.cpu().numpy()

    for l in range(cfg.num_hidden_layers):
        lp = f"model.language_model.layers.{l}."
        if l == 1:
            ple_out = O.run_ple(hx, hidden, ids, 248046, dev)
            hidden = hidden + ple_out
        ahc = lp + "attn_hyper_connection."
        mixed, inj = O.hc_mix(
            hidden,
            hx.exact_tensor(ahc + "hc_norm.weight").to(dev),
            hx.weight(ahc + "input_mix_weight_down.weight").to(dev),
            hx.weight(ahc + "input_mix_weight_up.weight").to(dev),
            hx.exact_tensor(ahc + "block_inject_weight.weight").to(dev),
        )
        if l in attns:
            counts = compression_counts(T, 0)
            out = attns[l](mixed.unsqueeze(0), position_embeddings=(cos3, sin3), attention_mask=counts, cache=cache)[
                0
            ][0]
            attn_out = out  # [T, 2048] post o_proj
            if l == 3:
                dumps["layer3_attn_out"] = attn_out.cpu().numpy()
        else:
            attn_out = O.run_gdn(hx, l, mixed, dev)
        hidden = O.hc_inject(hidden, attn_out, inj)
        if l == 3 and PERTURB > 0:
            g = torch.Generator(device=dev).manual_seed(1234)
            scale = PERTURB * hidden.pow(2).mean(dim=-1, keepdim=True).sqrt()
            hidden = hidden + scale * torch.randn(hidden.shape, generator=g, device=dev)
            print(f"perturbed hidden after layer 3: rel rms {PERTURB}", flush=True)
        if l == 3:
            dumps["layer3_after_attn"] = hidden.cpu().numpy()
        if l in attns:
            dumps[f"layer{l}_after_attn_last"] = hidden[-1].cpu().numpy().astype(np.float32)

        mhc = lp + "mlp_hyper_connection."
        mixed, inj = O.hc_mix(
            hidden,
            hx.exact_tensor(mhc + "hc_norm.weight").to(dev),
            hx.weight(mhc + "input_mix_weight_down.weight").to(dev),
            hx.weight(mhc + "input_mix_weight_up.weight").to(dev),
            hx.exact_tensor(mhc + "block_inject_weight.weight").to(dev),
        )
        mlp_out = O.run_moe(hx, l, mixed, dev)
        hidden = O.hc_inject(hidden, mlp_out, inj)

        if l in (0, 3, 39):
            print(f"L{l:02d} done ({time.time()-t0:.1f}s)", flush=True)

    fhc = "model.language_model.hyper_connection_mixer."
    final_mix, _ = O.hc_mix(
        hidden,
        hx.exact_tensor(fhc + "hc_norm.weight").to(dev),
        hx.exact_tensor(fhc + "input_mix_weight_down.weight").to(dev),
        hx.exact_tensor(fhc + "input_mix_weight_up.weight").to(dev),
        None,
    )
    dumps["final_mix"] = final_mix.cpu().numpy()

    w_head = hx.weight("lm_head.weight").to(dev).float()
    logits = F.linear(final_mix, w_head)  # [T, V]
    dumps["logits_last"] = logits[-1].cpu().numpy()
    top_v, top_i = torch.topk(logits, 10, dim=-1)
    dumps["top10_ids"] = top_i.cpu().numpy()
    dumps["top10_vals"] = top_v.cpu().numpy()

    # Indexer captures: selected token indices [1, T, 2051] per QSA layer.
    for l, tk in captured.items():
        tk = tk[0]  # [T, 2051]
        n_sel_tok = int((tk[-1] >= 0).sum())
        print(f"layer {l}: last-pos selected tokens={n_sel_tok} (budget+tail {BUDGET + 3})", flush=True)
        if l == 3:
            dumps["layer3_topk"] = tk.cpu().numpy().astype(np.int32)
            # Ordered-unique selected group ids per position (score order, -1 padded
            # to NGRP). Group part = first BUDGET flattened entries (512 groups x 4).
            gpart = tk[:, :BUDGET]
            gidx = torch.where(gpart >= 0, gpart // GROUP, torch.full_like(gpart, -1))
            first = torch.ones_like(gidx, dtype=torch.bool)
            first[:, 1:] = gidx[:, 1:] != gidx[:, :-1]
            rows = []
            for i in range(T):
                sel = gidx[i][first[i] & (gpart[i] >= 0)]
                row = torch.full((NGRP,), -1, dtype=torch.int32)
                row[: sel.numel()] = sel.to(torch.int32)
                rows.append(row)
            dumps["layer3_topk_groups"] = torch.stack(rows).cpu().numpy().astype(np.int32)
            n_at_last = int((gidx[-1] >= 0).sum())
            print(f"layer3 last-pos selected groups={n_at_last}", flush=True)
        # Per-QSA-layer selection at the final position (score order, -1 padded to NGRP).
        gpart = tk[-1:, :BUDGET]
        gidx = torch.where(gpart >= 0, gpart // GROUP, torch.full_like(gpart, -1))
        first = torch.ones_like(gidx, dtype=torch.bool)
        first[:, 1:] = gidx[:, 1:] != gidx[:, :-1]
        sel = gidx[0][first[0] & (gpart[0] >= 0)]
        row = torch.full((NGRP,), -1, dtype=torch.int32)
        row[: sel.numel()] = sel.to(torch.int32)
        dumps[f"layer{l}_topk_groups_last"] = row.cpu().numpy().astype(np.int32)
        print(f"layer {l}: last-pos selected groups={int(sel.numel())}", flush=True)

    for l in attns:
        kc = cache.layers[l].compressed_states.get("indexer")
        if kc is not None:
            dumps[f"layer{l}_idx_kc"] = kc[0].cpu().numpy().astype(np.float16)
            print(f"layer {l} idx_kc shape {tuple(kc.shape)}", flush=True)
            if l == 3:
                dumps["layer3_idx_kc"] = dumps[f"layer{l}_idx_kc"]

    return dumps


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "full"
    torch.set_grad_enabled(False)
    n_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else (6000 if mode == "full" else 4110)
    cfg_full = json.loads((MODEL_DIR / "config.json").read_text())["text_config"]
    cfg = Qwen4ExpTextConfig(**cfg_full)
    cfg._attn_implementation = "eager"
    assert cfg.indexer_budget == BUDGET and cfg.indexer_compress_ratio == GROUP

    ids = make_ids(n_tokens)
    print(f"mode={mode} tokens={len(ids)}", flush=True)

    hx = HxFile(str(MODEL_DIR / "model.fitq"), device="cuda:0")
    attns = {l: load_attention(hx, cfg, l) for l in QSA_LAYERS}
    dumps = run_pipeline(hx, cfg, ids, attns)

    meta = {
        "mode": mode,
        "n_tokens": len(ids),
        "ids": ids,
        "qsa_layers": QSA_LAYERS,
        "budget": BUDGET,
        "group": GROUP,
        "n_groups_budget": NGRP,
        "head_dim": IDX_DIM,
    }
    (OUT / "meta.json").write_text(json.dumps(meta))
    np.savez(f"/tmp/qwen4_qsa_oracle{'_perturbed' if PERTURB else ''}.npz", **dumps)

    def save(name, arr):
        a = np.ascontiguousarray(arr)
        a.tofile(OUT / name)

    save("layer3_attn_out.f32", dumps["layer3_attn_out"].astype(np.float32))
    save("layer3_after_attn.f32", dumps["layer3_after_attn"].astype(np.float32))
    save("logits_last.f32", dumps["logits_last"].astype(np.float32))
    tk = dumps["layer3_topk"]
    save("layer3_topk.i32", tk.astype(np.int32))
    save("layer3_topk_groups.i32", dumps["layer3_topk_groups"])
    save("layer3_idx_kc.f16", dumps["layer3_idx_kc"])
    for l in QSA_LAYERS:
        save(f"layer{l}_after_attn_last.f32", dumps[f"layer{l}_after_attn_last"])
        save(f"layer{l}_topk_groups_last.i32", dumps[f"layer{l}_topk_groups_last"])
        save(f"layer{l}_idx_kc.f16", dumps[f"layer{l}_idx_kc"])
    if mode == "parity":
        p = n_tokens - 20
        save("parity_top10_ids.i32", dumps["top10_ids"][p:].astype(np.int32))
        save("parity_top10_vals.f32", dumps["top10_vals"][p:].astype(np.float32))
        save("parity_attn.f32", dumps["layer3_attn_out"][p:].astype(np.float32))
        save("parity_topk.i32", tk[p:].astype(np.int32))
        meta["parity_pos0"] = p
        (OUT / "meta.json").write_text(json.dumps(meta))
    print(f"wrote {OUT} + /tmp/qwen4_qsa_oracle.npz", flush=True)
    hx.close()


if __name__ == "__main__":
    main()
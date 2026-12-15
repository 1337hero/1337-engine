#!/usr/bin/env python3
"""Stage 2.2 layer-by-layer Python oracle for Qwen4-35B-A3B-FITQ.

Runs the exact PyTorch Qwen4ExpTextModel forward pass layer-by-layer on GPU 0
directly from `model.fitq` (no BF16 safetensors required) and saves reference
hidden states + logits to `/tmp/qwen4_oracle.npz` and summary to stdout.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MODEL_DIR = Path("/home/mikekey/models/fitq-qwen4/Qwen4-35B-A3B-FITQ")
sys.path.insert(0, str(MODEL_DIR))
sys.path.insert(0, "/home/mikekey/Experiments/fitq")

from fitq.format.reader import HxFile
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)

# 16-token prompt: Qwen4 chat prompt for "What is 2 + 2?" (thinking off)
# Let's tokenize directly with tiktoken + Qwen4ChatEncoder so token IDs match Rust 1:1.
import base64
import tiktoken
from encoding_qwen4 import Qwen4ChatEncoder


def make_prompt_ids() -> list[int]:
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
    enc = tiktoken.Encoding(name="qwen4", pat_str=pat_str, mergeable_ranks=ranks, special_tokens=sp)

    def encode_seg(text, allow_special):
        return enc.encode(text, allowed_special="all") if allow_special else enc.encode(text, disallowed_special=())

    class Shim:
        def tokenize_segment(self, t, a):
            return encode_seg(t, a)

    chat = Qwen4ChatEncoder(Shim())
    segs = chat.encode(
        [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = []
    for s in segs:
        ids.extend(encode_seg(s.text, s.allow_special))
    return ids


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, zero_centered: bool = True, group_size: int | None = None) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    if group_size is not None and x.shape[-1] != group_size:
        xf = xf.reshape(*x.shape[:-1], x.shape[-1] // group_size, group_size)
        var = xf.pow(2).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + eps)
        xf = xf.reshape(x.shape)
    else:
        var = xf.pow(2).mean(-1, keepdim=True)
        xf = xf * torch.rsqrt(var + eps)
    scale = (1.0 + w.float()) if zero_centered else w.float()
    return (xf * scale).to(orig_dtype)


def hc_mix(x: torch.Tensor, hc_norm_w: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, w_inj: torch.Tensor | None, eps: float = 1e-6):
    # x: [T, 8192]
    normed = rms_norm(x, hc_norm_w, eps=eps, zero_centered=True, group_size=2048)
    scaled = normed * 0.25
    lora = F.silu(F.linear(scaled.float(), w_down.float()))  # [T, 256]
    mix_w = torch.sigmoid(F.linear(lora, w_up.float()))  # [T, 8192]
    mixed = (mix_w.view(-1, 4, 2048) * normed.float().view(-1, 4, 2048)).mean(dim=1)  # [T, 2048]
    inj = None
    if w_inj is not None:
        inj = 2.0 * torch.sigmoid(F.linear(scaled.float(), w_inj.float()))  # [T, 4]
    return mixed, inj


def hc_inject(x: torch.Tensor, sub_out: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    # x: [T, 8192], sub_out: [T, 2048], inj: [T, 4]
    return (x.float().view(-1, 4, 2048) + sub_out.float().unsqueeze(1) * inj.unsqueeze(-1)).reshape(-1, 8192)


def ple_lookup(hx: HxFile, input_ids: list[int], eos_id: int, dev: torch.device) -> torch.Tensor:
    base = "model.language_model.layers.1.ple.ple_embedding."
    mult = hx.exact_tensor(base + "layer_multipliers").long()  # [3]
    sizes = hx.exact_tensor(base + "ngram_heads_vocab_sizes").long()  # [16]
    offs = hx.exact_tensor(base + "ngram_heads_offsets").long()  # [16]

    T = len(input_ids)
    # Match Qwen4ExpTextNGramEmbedding: shift resets across eos_id
    hist = [eos_id, eos_id] + list(input_ids)
    # Compute shifted sequences for s = 0, 1, 2 (for positions in hist)
    # Note: for position i in hist, in_seg is distance since last eos strictly before i.
    H = len(hist)
    prev_eos = -1
    sh = [[eos_id] * H for _ in range(3)]
    for i in range(H):
        in_seg = i - (prev_eos + 1)
        sh[0][i] = hist[i]
        sh[1][i] = hist[i - 1] if (in_seg >= 1 and i >= 1) else eos_id
        sh[2][i] = hist[i - 2] if (in_seg >= 2 and i >= 2) else eos_id
        if hist[i] == eos_id:
            prev_eos = i

    row_ids = np.zeros((T, 16), dtype=np.int64)
    m0, m1, m2 = int(mult[0]), int(mult[1]), int(mult[2])
    for t in range(T):
        i = t + 2
        s0, s1, s2 = sh[0][i], sh[1][i], sh[2][i]
        # 2-gram (heads 0..8)
        mix2 = (s0 * m0) ^ (s1 * m1)
        for h in range(8):
            row_ids[t, h] = (mix2 % int(sizes[h])) + int(offs[h])
        # 3-gram (heads 8..16)
        mix3 = mix2 ^ (s2 * m2)
        for h in range(8, 16):
            row_ids[t, h] = (mix3 % int(sizes[h])) + int(offs[h])

    # Gather from 128 packedrow shards (each 1_250_028 rows x 128 dims)
    shard_rows = 1_250_028
    flat = row_ids.reshape(-1)
    out = torch.empty((flat.size, 128), dtype=torch.float32)
    sh_idx, lo_idx = np.divmod(flat, shard_rows)
    for s in np.unique(sh_idx):
        mask = sh_idx == s
        tname = f"{base}ngram_embedding.shard_{int(s)}.weight"
        rows = hx.table_rows(tname, lo_idx[mask]).float()
        out[mask] = rows
    return out.reshape(T, 2048).to(dev)


def run_ple(hx: HxFile, hidden: torch.Tensor, input_ids: list[int], eos_id: int, dev: torch.device) -> torch.Tensor:
    p = "model.language_model.layers.1.ple."
    emb = ple_lookup(hx, input_ids, eos_id, dev)  # [T, 2048]
    w_key = hx.weight(p + "key_proj.weight").to(dev).float()
    w_val = hx.weight(p + "value_proj.weight").to(dev).float()
    n_key = hx.exact_tensor(p + "norm_key.weight").to(dev).float()
    n_qry = hx.exact_tensor(p + "norm_query.weight").to(dev).float()
    n_conv = hx.exact_tensor(p + "norm_conv.weight").to(dev).float()
    conv_w = hx.exact_tensor(p + "conv1d.weight").to(dev).float().squeeze(1)  # [8192, 4]

    key = rms_norm(F.linear(emb, w_key), n_key, group_size=2048).view(-1, 4, 2048)
    val = F.linear(emb, w_val)  # [T, 2048]
    qry = rms_norm(hidden.float(), n_qry, group_size=2048).view(-1, 4, 2048)

    gate = (key * qry).sum(dim=-1, keepdim=True) / (2048.0 ** 0.5)  # [T, 4, 1]
    gate = torch.sqrt(torch.clamp(gate.abs(), min=1e-6)) * torch.sign(gate)
    gated_val = (torch.sigmoid(gate) * val.unsqueeze(1)).reshape(-1, 8192)  # [T, 8192]

    gv_norm = rms_norm(gated_val, n_conv, group_size=2048)  # [T, 8192]
    T = hidden.shape[0]
    # Causal depthwise conv1d, kernel=4, dilation=3, activation=silu
    short_conv = torch.zeros_like(gv_norm)
    for k in range(4):
        shift = (3 - k) * 3  # k=3 -> shift 0, k=2 -> shift 3, k=1 -> shift 6, k=0 -> shift 9
        if shift < T:
            short_conv[shift:] += gv_norm[: T - shift] * conv_w[:, k].unsqueeze(0)
    short_conv = F.silu(short_conv)
    return gated_val + short_conv


def run_gdn(hx: HxFile, l: int, x: torch.Tensor, dev: torch.device) -> torch.Tensor:
    p = f"model.language_model.layers.{l}.linear_attn."
    w_qkv = hx.weight(p + "in_proj_qkv.weight").to(dev).float()
    w_z = hx.weight(p + "in_proj_z.weight").to(dev).float()
    w_a = hx.exact_tensor(p + "in_proj_a.weight").to(dev).float()
    w_b = hx.exact_tensor(p + "in_proj_b.weight").to(dev).float()
    conv_w = hx.exact_tensor(p + "conv1d.weight").to(dev).float().squeeze(1)  # [8192, 4]
    A_log = hx.exact_tensor(p + "A_log").to(dev).float()  # [32]
    dt_bias = hx.exact_tensor(p + "dt_bias").to(dev).float()  # [32]
    norm_w = hx.exact_tensor(p + "norm.weight").to(dev).float()  # [128]
    w_out = hx.weight(p + "out_proj.weight").to(dev).float()

    T = x.shape[0]
    qkv = F.linear(x, w_qkv)  # [T, 8192]
    z = F.linear(x, w_z).view(T, 32, 128)
    a = F.linear(x, w_a)  # [T, 32]
    b = F.linear(x, w_b)  # [T, 32]

    # Causal depthwise conv1d k=4, dilation=1, silu
    conv_out = torch.zeros_like(qkv)
    for k in range(4):
        shift = 3 - k
        if shift < T:
            conv_out[shift:] += qkv[: T - shift] * conv_w[:, k].unsqueeze(0)
    conv_out = F.silu(conv_out)

    q = conv_out[:, :2048].view(T, 16, 128)
    k = conv_out[:, 2048:4096].view(T, 16, 128)
    v = conv_out[:, 4096:].view(T, 32, 128)

    # L2 norm on q, k (eps=1e-6), scale q by 1/sqrt(128), repeat_interleave 2 for 32 v-heads
    q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
    k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
    q = q.repeat_interleave(2, dim=1)  # [T, 32, 128]
    k = k.repeat_interleave(2, dim=1)

    beta = torch.sigmoid(b)  # [T, 32]
    g = -A_log.exp() * F.softplus(a + dt_bias)  # [T, 32]

    # Exact sequential delta rule recurrence in fp32
    state = torch.zeros((32, 128, 128), dtype=torch.float32, device=dev)
    out = torch.empty((T, 32, 128), dtype=torch.float32, device=dev)
    for t in range(T):
        state = state * g[t].exp().view(32, 1, 1)
        kv_mem = (state * k[t].unsqueeze(-1)).sum(dim=-2)  # [32, 128]
        delta = (v[t] - kv_mem) * beta[t].unsqueeze(-1)  # [32, 128]
        state = state + k[t].unsqueeze(-1) * delta.unsqueeze(-2)
        out[t] = (state * q[t].unsqueeze(-1)).sum(dim=-2)

    # Plain RMSNorm (NOT zero-centered!) * sigmoid(z)
    out = rms_norm(out, norm_w, eps=1e-6, zero_centered=False) * torch.sigmoid(z)
    return F.linear(out.reshape(T, 4096), w_out)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, H, 256], cos/sin: [T, 1, 64]
    rot = cos.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    half = rot // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return torch.cat((x_rot * cos + rotated * sin, x_pass), dim=-1)


def run_qsa(hx: HxFile, l: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, dev: torch.device) -> torch.Tensor:
    p = f"model.language_model.layers.{l}.self_attn."
    w_q = hx.weight(p + "q_proj.weight").to(dev).float()
    w_k = hx.exact_tensor(p + "k_proj.weight").to(dev).float()
    w_v = hx.exact_tensor(p + "v_proj.weight").to(dev).float()
    w_o = hx.weight(p + "o_proj.weight").to(dev).float()
    q_nw = hx.exact_tensor(p + "q_norm.weight").to(dev).float()
    k_nw = hx.exact_tensor(p + "k_norm.weight").to(dev).float()

    T = x.shape[0]
    qg = F.linear(x, w_q).view(T, 16, 512)
    q, gate = qg[..., :256], qg[..., 256:]
    k = F.linear(x, w_k).view(T, 2, 256)
    v = F.linear(x, w_v).view(T, 2, 256)

    q = rms_norm(q, q_nw, eps=1e-6, zero_centered=True)
    k = rms_norm(k, k_nw, eps=1e-6, zero_centered=True)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)

    # GQA 16:2 (8 Q heads per KV head), T <= 4096 => exact dense causal attention
    k_rep = k.repeat_interleave(8, dim=1)  # [T, 16, 256]
    v_rep = v.repeat_interleave(8, dim=1)
    # scores: [16, T, T]
    scores = torch.einsum("thd,shd->hts", q, k_rep) * (256.0 ** -0.5)
    mask = torch.triu(torch.full((T, T), float("-inf"), device=dev), diagonal=1)
    probs = F.softmax(scores + mask, dim=-1)
    attn = torch.einsum("hts,shd->thd", probs, v_rep)
    attn = attn * torch.sigmoid(gate)
    return F.linear(attn.reshape(T, 4096), w_o)


def run_moe(hx: HxFile, l: int, x: torch.Tensor, dev: torch.device) -> torch.Tensor:
    p = f"model.language_model.layers.{l}.mlp."
    w_router = hx.exact_tensor(p + "gate.weight").to(dev).float()  # [256, 2048]
    logits = F.linear(x, w_router)  # [T, 256]
    probs = F.softmax(logits, dim=-1)
    top_w, top_i = torch.topk(probs, k=8, dim=-1)
    top_w = top_w / top_w.sum(dim=-1, keepdim=True)  # norm_topk_prob = True

    T = x.shape[0]
    out = torch.zeros_like(x)
    active_experts = sorted(set(top_i.reshape(-1).tolist()))
    for e in active_experts:
        w_gu = hx.weight(f"{p}experts.{e}.gate_up").to(dev).float()  # [1024, 2048]
        w_dn = hx.weight(f"{p}experts.{e}.down").to(dev).float()  # [2048, 512]
        tok_idx, slot_idx = torch.where(top_i == e)
        xe = x[tok_idx]  # [M, 2048]
        gu = F.linear(xe, w_gu)
        g, u = gu[:, :512], gu[:, 512:]
        ye = F.linear(F.silu(g) * u, w_dn)
        out.index_add_(0, tok_idx, ye * top_w[tok_idx, slot_idx].unsqueeze(-1))

    # Shared expert
    w_sg = hx.exact_tensor(p + "shared_expert.gate_proj.weight").to(dev).float()
    w_su = hx.exact_tensor(p + "shared_expert.up_proj.weight").to(dev).float()
    w_sd = hx.exact_tensor(p + "shared_expert.down_proj.weight").to(dev).float()
    w_sgate = hx.exact_tensor(p + "shared_expert_gate.weight").to(dev).float()
    shared = F.linear(F.silu(F.linear(x, w_sg)) * F.linear(x, w_su), w_sd)
    out = out + torch.sigmoid(F.linear(x, w_sgate)) * shared
    return out


def main():
    t0 = time.time()
    dev = torch.device("cuda:0")
    ids = make_prompt_ids()
    T = len(ids)
    print(f"Prompt ({T} tokens): {ids}", flush=True)

    # Precompute RoPE cos/sin for rot_dim=64, rope_theta=10_000_000
    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=dev) / 64.0))
    pos = torch.arange(T, dtype=torch.float32, device=dev)
    freqs = torch.outer(pos, inv_freq)  # [T, 32]
    emb_f = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # [T, 1, 64]
    cos, sin = emb_f.cos(), emb_f.sin()

    hx = HxFile(str(MODEL_DIR / "model.fitq"), device="cuda:0")
    dumps = {"token_ids": np.array(ids, dtype=np.int64)}

    # Embed
    emb = hx.table_rows("model.language_model.embed_tokens.weight", ids).to(dev).float()  # [T, 2048]
    dumps["embed"] = emb.cpu().numpy()
    hidden = emb.repeat(1, 4)  # [T, 8192]
    print(f"embed norm={emb[-1].norm().item():.4f}", flush=True)

    for l in range(40):
        lp = f"model.language_model.layers.{l}."
        if l == 1:
            ple_out = run_ple(hx, hidden, ids, 248046, dev)
            dumps["layer_1_ple_out"] = ple_out.cpu().numpy()
            hidden = hidden + ple_out
            dumps["layer_1_after_ple"] = hidden.cpu().numpy()
            print(f"L1 PLE norm={ple_out[-1].norm().item():.4f} hidden={hidden[-1].norm().item():.4f}", flush=True)

        # Attention HC
        ahc = lp + "attn_hyper_connection."
        mixed, inj = hc_mix(
            hidden,
            hx.exact_tensor(ahc + "hc_norm.weight").to(dev),
            hx.weight(ahc + "input_mix_weight_down.weight").to(dev),
            hx.weight(ahc + "input_mix_weight_up.weight").to(dev),
            hx.exact_tensor(ahc + "block_inject_weight.weight").to(dev),
        )
        if (l + 1) % 4 == 0:
            attn_out = run_qsa(hx, l, mixed, cos, sin, dev)
        else:
            attn_out = run_gdn(hx, l, mixed, dev)
        hidden = hc_inject(hidden, attn_out, inj)
        if l in (0, 3):
            dumps[f"layer_{l}_after_attn"] = hidden.cpu().numpy()

        # MLP HC
        mhc = lp + "mlp_hyper_connection."
        mixed, inj = hc_mix(
            hidden,
            hx.exact_tensor(mhc + "hc_norm.weight").to(dev),
            hx.weight(mhc + "input_mix_weight_down.weight").to(dev),
            hx.weight(mhc + "input_mix_weight_up.weight").to(dev),
            hx.exact_tensor(mhc + "block_inject_weight.weight").to(dev),
        )
        mlp_out = run_moe(hx, l, mixed, dev)
        hidden = hc_inject(hidden, mlp_out, inj)

        if l in (0, 1, 2, 3, 19, 39):
            dumps[f"layer_{l}"] = hidden.cpu().numpy()
            print(f"L{l:02d} done ({time.time()-t0:.1f}s) hidden_last_norm={hidden[-1].norm().item():.4f}", flush=True)

    # Final hyper_connection_mixer
    fhc = "model.language_model.hyper_connection_mixer."
    final_mix, _ = hc_mix(
        hidden,
        hx.exact_tensor(fhc + "hc_norm.weight").to(dev),
        hx.exact_tensor(fhc + "input_mix_weight_down.weight").to(dev),
        hx.exact_tensor(fhc + "input_mix_weight_up.weight").to(dev),
        None,
    )
    dumps["final_mix"] = final_mix.cpu().numpy()

    # lm_head (last token + all tokens for NLL)
    w_head = hx.weight("lm_head.weight").to(dev).float()  # [248320, 2048]
    logits = F.linear(final_mix, w_head)  # [T, 248320]
    last_logits = logits[-1]
    top_v, top_i = torch.topk(last_logits, 10)
    dumps["logits_last"] = last_logits.cpu().numpy()
    dumps["top10_ids"] = top_i.cpu().numpy()
    dumps["top10_vals"] = top_v.cpu().numpy()

    # Prompt NLL (scoring tokens 1..T from logits 0..T-1)
    log_probs = F.log_softmax(logits[:-1], dim=-1)
    targets = torch.tensor(ids[1:], dtype=torch.long, device=dev)
    nll = -log_probs[torch.arange(T - 1, device=dev), targets].mean().item()
    dumps["prompt_nll"] = np.array([nll], dtype=np.float64)

    np.savez("/tmp/qwen4_oracle.npz", **dumps)
    print(f"\nDone in {time.time()-t0:.1f}s! Prompt NLL={nll:.6f}")
    print("Top-10 next tokens:")
    # Decode with tiktoken for quick human sanity check!
    pat_str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ranks = {base64.b64decode(l.split()[0]): int(l.split()[1]) for l in (MODEL_DIR / "tiktoken.model").read_text("utf-8").splitlines() if l.strip()}
    cfg = json.loads((MODEL_DIR / "tokenizer_config.json").read_text("utf-8"))
    known = {int(k): v["content"] for k, v in cfg["added_tokens_decoder"].items()}
    sp = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), len(ranks) + 276)}
    enc = tiktoken.Encoding(name="qwen4", pat_str=pat_str, mergeable_ranks=ranks, special_tokens=sp)
    for rank, (tid, val) in enumerate(zip(top_i.tolist(), top_v.tolist())):
        print(f"  #{rank+1}: id={tid:6d} logit={val:8.4f} text={enc.decode([tid])!r}")
    hx.close()


if __name__ == "__main__":
    main()

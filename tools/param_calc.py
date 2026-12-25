#!/usr/bin/env python3
"""Parameter + size calculator for Param Golf submissions.
LLMs can't arithmetic — this tool can. Feed it a config, get exact param count + MB.

Usage:
  python tools/param_calc.py --preset mythos_micro  # uses built-in preset
  python tools/param_calc.py --json config.json     # load Spec fields from JSON
  python tools/param_calc.py --dim 512 --n_heads 8 --n_layers 6 ...
"""
import argparse, json
from dataclasses import dataclass, asdict
from typing import Optional

BYTES = {"fp32":4, "fp16":2, "bf16":2, "int8":1, "int4":0.5, "fp8":1}

@dataclass
class Spec:
    vocab_size: int = 4096
    dim: int = 512
    seq_len: int = 1024
    # Transformer structure
    n_layers: int = 0            # dense layers (excludes prelude/coda/recurrent loops)
    prelude_layers: int = 0
    coda_layers: int = 0
    # Recurrent-Depth
    max_loop_iters: int = 0      # 0 = no recurrent block. Shared params, iters don't multiply size
    # Attention
    attn_type: str = "mha"       # mha | gqa | mla
    n_heads: int = 8
    head_dim: Optional[int] = None  # default = dim // n_heads
    n_kv_heads: int = 0          # GQA/MQA; 0 => = n_heads
    # MLA specific
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_rope_head_dim: int = 0
    qk_nope_head_dim: int = 0
    v_head_dim: int = 0
    # FFN
    ffn_type: str = "swiglu"     # mlp | swiglu | moe
    ffn_dim: int = 0             # dense FFN hidden dim; default = 4*dim
    # MoE
    n_experts: int = 0
    n_shared_experts: int = 0
    expert_dim: int = 0
    # LoRA adapters on attn projections (applied per layer)
    lora_rank: int = 0
    lora_targets: int = 3        # how many proj matrices get LoRA (Q,K,V = 3; all incl O = 4)
    # Other
    tie_embeddings: bool = True  # share input embed + output head
    positional: str = "rope"     # rope | learned | none
    dtype: str = "fp16"          # for artifact size


def attn_params(s: Spec) -> dict:
    d = s.dim
    hd = s.head_dim or (d // s.n_heads)
    out = {}
    if s.attn_type == "mha":
        # Q,K,V,O each (d x d)
        out["Q"] = d * (s.n_heads * hd)
        out["K"] = d * (s.n_heads * hd)
        out["V"] = d * (s.n_heads * hd)
        out["O"] = (s.n_heads * hd) * d
    elif s.attn_type == "gqa":
        kv_h = s.n_kv_heads or s.n_heads
        out["Q"] = d * (s.n_heads * hd)
        out["K"] = d * (kv_h * hd)
        out["V"] = d * (kv_h * hd)
        out["O"] = (s.n_heads * hd) * d
    elif s.attn_type == "mla":
        # DeepSeek MLA: latent projections
        # Q path: d -> q_lora -> (n_heads * (qk_rope + qk_nope))
        # KV path: d -> kv_lora + qk_rope_shared -> (n_heads * (qk_nope + v_head_dim))
        # Output: (n_heads * v_head_dim) -> d
        q_head = s.qk_rope_head_dim + s.qk_nope_head_dim
        if s.q_lora_rank:
            out["Q_down"] = d * s.q_lora_rank
            out["Q_up"] = s.q_lora_rank * (s.n_heads * q_head)
        else:
            out["Q"] = d * (s.n_heads * q_head)
        out["KV_down"] = d * (s.kv_lora_rank + s.qk_rope_head_dim)
        out["KV_up"] = s.kv_lora_rank * (s.n_heads * (s.qk_nope_head_dim + s.v_head_dim))
        out["O"] = (s.n_heads * s.v_head_dim) * d
    # LoRA adapters
    if s.lora_rank > 0:
        out[f"lora_x{s.lora_targets}"] = s.lora_targets * 2 * d * s.lora_rank
    return out


def ffn_params(s: Spec) -> dict:
    d = s.dim
    out = {}
    if s.ffn_type == "mlp":
        h = s.ffn_dim or 4 * d
        out["W1"] = d * h
        out["W2"] = h * d
    elif s.ffn_type == "swiglu":
        h = s.ffn_dim or 4 * d
        out["W_gate"] = d * h
        out["W_up"] = d * h
        out["W_down"] = h * d
    elif s.ffn_type == "moe":
        eh = s.expert_dim or 4 * d
        # Each expert is a SwiGLU (3 matrices)
        per_expert = 3 * d * eh
        out["experts_routed"] = s.n_experts * per_expert
        if s.n_shared_experts:
            out["experts_shared"] = s.n_shared_experts * per_expert
        out["router"] = d * s.n_experts
    return out


def layer_params(s: Spec) -> dict:
    ap = attn_params(s)
    fp = ffn_params(s)
    ln = {"ln_pre_attn": s.dim, "ln_pre_ffn": s.dim}
    return {**{f"attn.{k}": v for k, v in ap.items()},
            **{f"ffn.{k}": v for k, v in fp.items()},
            **ln}


def total_params(s: Spec) -> dict:
    emb = s.vocab_size * s.dim
    pos = s.seq_len * s.dim if s.positional == "learned" else 0
    layer_p = sum(layer_params(s).values())
    prelude = s.prelude_layers * layer_p
    coda = s.coda_layers * layer_p
    dense_layers = s.n_layers * layer_p
    # Recurrent block: params stored ONCE regardless of iters; but if max_loop_iters > 0, count as 1 layer-worth (shared)
    recurrent = layer_p if s.max_loop_iters > 0 else 0
    head = 0 if s.tie_embeddings else s.vocab_size * s.dim
    final_ln = s.dim
    total = emb + pos + prelude + coda + dense_layers + recurrent + head + final_ln
    return {
        "embeddings": emb,
        "positional": pos,
        "prelude_total": prelude,
        "recurrent_shared (iter'd %d)" % s.max_loop_iters: recurrent,
        "coda_total": coda,
        "dense_layers": dense_layers,
        "lm_head": head,
        "final_ln": final_ln,
        "per_layer_block": layer_p,
        "TOTAL_params": total,
    }


def fmt_size(params: int, dtype: str) -> str:
    b = params * BYTES[dtype]
    mb = b / 1024 / 1024
    return f"{params:,} params × {BYTES[dtype]}B ({dtype}) = {b:,} bytes = {mb:.3f} MB"


PRESETS = {
    "mythos_micro": Spec(
        vocab_size=4096, dim=512, seq_len=1024,
        prelude_layers=1, coda_layers=1, max_loop_iters=4,
        attn_type="mla", n_heads=8,
        q_lora_rank=64, kv_lora_rank=32,
        qk_rope_head_dim=16, qk_nope_head_dim=16, v_head_dim=16,
        ffn_type="moe", n_experts=4, n_shared_experts=1, expert_dim=1024,
        lora_rank=4, lora_targets=3,
        tie_embeddings=True, positional="rope", dtype="fp16",
    ),
    "jepa_v1": Spec(
        vocab_size=2048, dim=384, seq_len=512,
        n_layers=4, attn_type="mha", n_heads=6,
        ffn_type="swiglu", ffn_dim=1024,
        tie_embeddings=True, dtype="fp16",
    ),
}


def main():
    ap = argparse.ArgumentParser(description="Transformer param calc for Param Golf 16MB budget")
    ap.add_argument("--preset", choices=list(PRESETS.keys()))
    ap.add_argument("--json", help="JSON config path")
    # Allow any field override
    for f in Spec.__dataclass_fields__:
        t = Spec.__dataclass_fields__[f].type
        ap.add_argument(f"--{f}", default=None)
    args = ap.parse_args()

    if args.preset:
        s = PRESETS[args.preset]
    elif args.json:
        s = Spec(**json.load(open(args.json)))
    else:
        s = Spec()
    # Apply CLI overrides
    for f in Spec.__dataclass_fields__:
        v = getattr(args, f)
        if v is None: continue
        curr = getattr(s, f)
        if isinstance(curr, bool):
            v = v.lower() in ("1","true","yes","y")
        elif isinstance(curr, int):
            v = int(v)
        elif isinstance(curr, float):
            v = float(v)
        setattr(s, f, v)

    print("=" * 60)
    print(f"CONFIG: {json.dumps(asdict(s), indent=2, default=str)}")
    print("=" * 60)
    print("\n-- per-block breakdown --")
    for k, v in layer_params(s).items():
        print(f"  {k:30s} {v:>12,}")
    print(f"  {'PER_LAYER_TOTAL':30s} {sum(layer_params(s).values()):>12,}")
    print("\n-- totals --")
    totals = total_params(s)
    for k, v in totals.items():
        if v: print(f"  {k:40s} {v:>15,}")
    print("\n-- artifact size --")
    total = totals["TOTAL_params"]
    for dt in ["fp32","fp16","bf16","int8","int4"]:
        mb = total * BYTES[dt] / 1024 / 1024
        flag = "  ✅ fits 16MB" if mb <= 16 else "  ❌ > 16MB budget"
        print(f"  {dt:6s}: {mb:7.3f} MB{flag}")


if __name__ == "__main__":
    main()

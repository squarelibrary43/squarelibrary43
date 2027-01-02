"""Quick zero-API-key local demo of Mini-River-1 (runs in ~2s on CPU)."""

from __future__ import annotations
import numpy as np

from mini_river1.config import (
    MiniRiver1Config,
    river1_kv_cache_bytes_per_token,
    latent_moe_dispatch_savings,
)
from mini_river1.attention import clipped_ssmax_scale, apply_xsa
from mini_river1.dsmhc import sinkhorn_knopp
from mini_river1.model import MiniRiver1LM
from mini_river1.dataset import generate_batch


def main() -> None:
    print("=" * 72)
    print("Mini-River-1: Local CPU Recreation of River-1-Base Core Mechanisms")
    print("=" * 72)

    cfg = MiniRiver1Config(
        d_model=48, d_latent=24, n_layers=4, n_heads=4, n_kv_heads=2,
        d_mla_latent=12, n_experts=16, top_k=2, d_expert_hidden=32,
        routing_mode="loss_free", bias_lr=0.06, seed=42,
    )
    model = MiniRiver1LM(cfg)
    counts = model.parameter_counts()
    print(f"Model params : {counts['total_params']:,} total | {counts['active_params']:,} active/tok ({counts['sparsity_ratio']:.2f}x sparsity)")
    print(f"  - Engram   : {counts['engram_params']:,} params (2/3/4-gram prime-hash tables)")
    print(f"  - LatentMoE: {counts['moe_params']:,} params (16 routed + 1 shared expert/layer)")

    # 1. River-1-Base scale math checks
    kv = river1_kv_cache_bytes_per_token()
    disp = latent_moe_dispatch_savings()
    print(f"\n[1] River-1-Base Bandwidth & KV Cache Compression:")
    print(f"  - Latent MoE dispatch (8192 -> 4096): {disp['traffic_reduction_ratio']:.1f}x reduction (-{disp['traffic_saved_pct']:.0f}% NVLink traffic)")
    print(f"  - Global Projected MLA FP8 KV cache : {kv['mla_fp8_bytes_per_token']:.0f} B/tok vs {kv['gqa_fp8_bytes_per_token']:.0f} B/tok GQA ({kv['compression_ratio']:.2f}x reduction)")

    # 2. Clipped 10th-root SSMax curve
    positions = np.array([0, 2047, 4095, 16383, 262143, 1048575])
    scales = clipped_ssmax_scale(positions, window_size=2048)
    print("\n[2] Global NoPE + Clipped 10th-Root SSMax Scale s(p):")
    for p, s in zip(positions, scales):
        print(f"  - pos {p+1:>9,d}: s(p) = {s:.4f}")

    # 3. 4-Stream DS-mHC Sinkhorn-Knopp norm preservation
    P, _ = sinkhorn_knopp(model.blocks[0].mhc_attn.log_H, steps=20)
    sval_max = float(np.linalg.svd(P, compute_uv=False)[0])
    print(f"\n[3] 4-Stream DS-mHC (20-step Sinkhorn-Knopp):")
    print(f"  - Row sums : {np.round(P.sum(axis=1), 6).tolist()}")
    print(f"  - Col sums : {np.round(P.sum(axis=0), 6).tolist()}")
    print(f"  - Spectral norm sigma_max(P) = {sval_max:.6f} (guaranteed <= 1.0)")

    # 4. XSA orthogonality check
    rng = np.random.default_rng(0)
    o = rng.normal(0.0, 1.0, (1, 4, 8, 12))
    v = rng.normal(0.0, 1.0, (1, 4, 8, 12))
    o_xsa, _, _ = apply_xsa(o, v)
    max_self_dot = float(np.max(np.abs(np.sum(o_xsa * v, axis=-1))))
    print(f"\n[4] Exclusive Self-Attention (XSA) Self-Value Projection:")
    print(f"  - Max |<o_xsa, v_t>| = {max_self_dot:.2e} (exact orthogonality to self-value)")

    # 5. Live 30-step local training on mixed API-recall + long-range KV retrieval
    print("\n[5] Live 30-Step CPU Training (API N-gram Recall + Long-Range KV Retrieval):")
    tr_rng = np.random.default_rng(42)
    x_val, y_val, m_val, m_api, m_kv = generate_batch(32, seq_len=32, rng=np.random.default_rng(999))
    for step in range(1, 31):
        x, y, m_all, _, _ = generate_batch(24, seq_len=32, rng=tr_rng)
        res = model.loss_and_backward(x, y, m_all)
        model.step_optimizer(lr=8e-3)
        if step in (1, 10, 20, 30):
            stats = model.expert_load_stats()
            print(
                f"  step {step:2d} | loss={res['ce_loss']:.3f} | acc={res['accuracy']*100:5.1f}% | "
                f"max/mean_load={stats['max_to_mean_load']:.2f}x | active_experts={stats['active_experts_avg']:.1f}/16"
            )

    logits, _ = model.forward(x_val)
    preds = np.argmax(logits, axis=-1)
    api_acc = float(np.sum((preds == y_val) * m_api) / np.sum(m_api)) * 100.0
    kv_acc = float(np.sum((preds == y_val) * m_kv) / np.sum(m_kv)) * 100.0
    print(f"\nQuick Eval -> API N-gram Recall: {api_acc:.1f}% | Long-Range KV Retrieval: {kv_acc:.1f}%")
    print("Run 'python3 benchmark.py' for full 5-way ablation benchmark & SVG charts.")


if __name__ == "__main__":
    main()

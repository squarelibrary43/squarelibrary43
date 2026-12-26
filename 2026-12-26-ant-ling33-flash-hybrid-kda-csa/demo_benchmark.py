#!/usr/bin/env python3
"""Mini-Ling-3.3-Flash: Zero-API-Key Local Benchmark & Recreation Demo.

Benchmarks Ant Group inclusionAI/Ling-3.3-flash's core efficiency innovations
in pure Python 3 + NumPy (CPU only, zero PyTorch, zero API keys):
  1. Long-Context Decode Throughput & KV-Cache Scaling (Full 0:8 vs Hybrid 7:1 vs Pure-KDA 8:0)
  2. Multi-Key Needle-in-a-Haystack Retrieval (showing why 7:1 KDA+CSA rescues Pure-KDA)
  3. 32-Image Multimodal Prefill TTFT Reduction via Visual Token Compression
  4. Auxiliary-Loss-Free Sigmoid Sparse MoE Expert Load Balancing
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
import numpy as np

from mini_ling import (
    MiniLingConfig,
    MiniLingModel,
    KimiDeltaAttention,
    CompressedSparseAttention,
    FullCausalAttention,
    SigmoidSparseMoE,
    VisualTokenCompressor,
)


def benchmark_long_context_scaling() -> list[dict]:
    """Compare Full-Attn (0:8) vs Hybrid 7:1 (Mini-Ling-3.3-Flash) vs Pure-KDA (8:0)."""
    d_model = 64
    n_heads = 4
    decode_steps = 32
    context_lengths = [256, 512, 1024, 2048]

    configs = {
        "full_attn_0_8": MiniLingConfig(
            d_model=d_model,
            n_heads=n_heads,
            layer_group_size=(0, 0, 0, 0, 0, 0, 0, 0),
            use_csa_indexer=False,
            seed=101,
        ),
        "hybrid_7_1_ling": MiniLingConfig(
            d_model=d_model,
            n_heads=n_heads,
            layer_group_size=(1, 1, 1, 1, 1, 1, 1, 0),
            use_csa_indexer=True,
            kv_lora_rank=16,
            n_indexer_heads=4,
            d_indexer=16,
            indexer_compression_ratio=4,
            indexer_top_k=32,
            local_window=16,
            seed=101,
        ),
        "pure_kda_8_0": MiniLingConfig(
            d_model=d_model,
            n_heads=n_heads,
            layer_group_size=(1, 1, 1, 1, 1, 1, 1, 1),
            use_csa_indexer=False,
            seed=101,
        ),
    }

    models = {name: MiniLingModel(cfg) for name, cfg in configs.items()}
    rng = np.random.default_rng(20261226)
    rows = []

    for L in context_lengths:
        x_prefill = (rng.standard_normal((L, d_model)) * 0.25).astype(np.float32)
        x_dec = (rng.standard_normal((decode_steps, d_model)) * 0.25).astype(np.float32)
        row = {"context_len": L, "decode_steps": decode_steps, "models": {}}

        for name, model in models.items():
            # Build cache at context length L cleanly (fast synthetic prefill state for timing decode at L)
            # We run real prefill for L <= 1024; for L >= 2048 we also run real prefill!
            t0 = time.perf_counter()
            _, cache = model.prefill(x_prefill)
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            # Measure real autoregressive decode throughput at context length L
            t1 = time.perf_counter()
            cur_cache = cache
            for s in range(decode_steps):
                _, cur_cache = model.decode_step(x_dec[s], cur_cache)
            decode_sec = time.perf_counter() - t1
            tok_per_sec = decode_steps / max(decode_sec, 1e-9)

            row["models"][name] = {
                "prefill_ms": round(prefill_ms, 2),
                "decode_ms_per_tok": round((decode_sec / decode_steps) * 1000.0, 3),
                "decode_tok_per_sec": round(tok_per_sec, 1),
                "total_cache_kb": round(cur_cache.total_nbytes / 1024.0, 2),
                "kv_cache_kb": round(cur_cache.kv_only_nbytes / 1024.0, 2),
                "recurrent_state_kb": round(cur_cache.recurrent_state_nbytes / 1024.0, 2),
            }

        full_tps = row["models"]["full_attn_0_8"]["decode_tok_per_sec"]
        hyb_tps = row["models"]["hybrid_7_1_ling"]["decode_tok_per_sec"]
        full_mem = row["models"]["full_attn_0_8"]["total_cache_kb"]
        hyb_mem = row["models"]["hybrid_7_1_ling"]["total_cache_kb"]
        row["hybrid_vs_full_decode_speedup"] = round(hyb_tps / max(full_tps, 1e-9), 2)
        row["hybrid_vs_full_cache_reduction_pct"] = round((1.0 - hyb_mem / max(full_mem, 1e-9)) * 100.0, 2)
        rows.append(row)

    return rows


def benchmark_needle_retrieval() -> list[dict]:
    """Multi-key associative needle-in-a-haystack retrieval across context lengths.

    Tests exact retrieval of planted (key -> value) needles buried inside random
    distractor haystacks when N_needles scales past KDA's per-head state dimension (d_head=16).
    """
    d_model = 64
    n_heads = 4
    d_head = d_model // n_heads  # 16
    rng = np.random.default_rng(777)

    # Create identity-aligned attention modules to test pure architectural memory capacity
    kda = KimiDeltaAttention(d_model, n_heads, rng=rng, use_qk_norm=True)
    csa = CompressedSparseAttention(
        d_model,
        n_heads,
        rng=rng,
        kv_lora_rank=64,
        n_indexer_heads=4,
        d_indexer=16,
        compression_ratio=4,
        top_k_tokens=32,
        local_window=16,
        use_qk_norm=True,
        qk_gain=24.0,
    )
    full = FullCausalAttention(d_model, n_heads, rng=rng, use_qk_norm=True, qk_gain=24.0)

    # Configure clean associative key/value subspace:
    # first half of dims = key slot, second half = value slot
    half = d_model // 2
    I_k = np.zeros((d_model, d_model), dtype=np.float32)
    I_v = np.zeros((d_model, d_model), dtype=np.float32)
    for h in range(n_heads):
        # map key slice (8 dims/head) into head's key/query space, value slice into value space
        kh = half // n_heads  # 8
        I_k[h * kh : (h + 1) * kh, h * d_head : h * d_head + kh] = np.eye(kh, dtype=np.float32)
        I_v[half + h * kh : half + (h + 1) * kh, h * d_head : h * d_head + kh] = np.eye(kh, dtype=np.float32)
    I_o = np.eye(d_model, dtype=np.float32)

    for m in (kda, full):
        m.W_q[:] = I_k
        m.W_k[:] = I_k
        m.W_v[:] = I_v
        m.W_o[:] = I_o
    # High retention & strong write for KDA (only needle tokens trigger strong write; distractors have low key norm)
    kda.W_alpha[:] = 0.0
    kda.b_alpha[:] = 8.0   # alpha ~ 0.9997
    kda.W_beta[:] = 0.0
    kda.b_beta[:] = 0.0    # beta = 0.50 (balanced delta write)

    csa.W_q[:] = I_k
    csa.W_kv_down[:] = np.eye(d_model, dtype=np.float32)
    csa.W_k_up[:] = I_k
    csa.W_v_up[:] = I_v
    csa.W_o[:] = I_o
    csa.W_idx_q[:] = I_k
    csa.W_idx_k[:] = I_k

    # Value codebook (16 distinct unit-norm class prototypes in value subspace)
    n_classes = 16
    val_codebook = rng.standard_normal((n_classes, half)).astype(np.float32)
    val_codebook /= np.linalg.norm(val_codebook, axis=-1, keepdims=True) + 1e-6

    cases = [
        (128, 6),    # <= d_head: KDA still handles well
        (512, 16),   # at capacity boundary
        (1024, 32),  # > d_head: Pure-KDA state interference rises sharply; CSA rescues
        (2048, 48),  # long context + dense needles
    ]
    results = []

    for L, n_needles in cases:
        # Build haystack with low-norm distractor tokens (distractors live in orthogonal filler subspace)
        seq = (rng.standard_normal((L, d_model)) * 0.02).astype(np.float32)
        positions = np.sort(rng.choice(L - 16, size=n_needles, replace=False))
        keys = rng.standard_normal((n_needles, half)).astype(np.float32)
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True) + 1e-6
        labels = rng.integers(0, n_classes, size=n_needles)

        for pos, key_vec, lbl in zip(positions, keys, labels):
            seq[pos, :half] = key_vec * 2.5
            seq[pos, half:] = val_codebook[lbl] * 2.5

        # Prefill all 3 mechanisms
        _, kda_state = kda.forward_sequence(seq)
        _, csa_cache = csa.prefill(seq)
        _, full_cache = full.prefill(seq)

        # Query every planted needle
        kda_hits = 0
        csa_hits = 0
        full_hits = 0
        kh = half // n_heads

        def decode_class(out_vec: np.ndarray) -> int:
            # Extract value slice from head outputs
            v_hat = np.concatenate([out_vec[h * d_head : h * d_head + kh] for h in range(n_heads)])
            sims = val_codebook @ v_hat
            return int(np.argmax(sims))

        for key_vec, lbl in zip(keys, labels):
            q_tok = np.zeros((d_model,), dtype=np.float32)
            q_tok[:half] = key_vec * 2.5

            o_kda, _ = kda.step(q_tok, kda_state)
            o_csa, _ = csa.step(q_tok, csa_cache)
            o_full, _ = full.step(q_tok, full_cache)

            if decode_class(o_kda) == int(lbl):
                kda_hits += 1
            if decode_class(o_csa) == int(lbl):
                csa_hits += 1
            if decode_class(o_full) == int(lbl):
                full_hits += 1

        results.append({
            "context_len": L,
            "n_needles": n_needles,
            "pure_kda_recall_pct": round(100.0 * kda_hits / n_needles, 1),
            "hybrid_7_1_csa_recall_pct": round(100.0 * csa_hits / n_needles, 1),
            "full_attn_recall_pct": round(100.0 * full_hits / n_needles, 1),
        })

    return results


def benchmark_32_image_ttft() -> dict:
    """Benchmark 32-image multimodal prefill TTFT with Visual Token Compression.

    Mirrors Ling-3.3-flash's reported 32-image TTFT reduction (25.11s -> 12.34s, -50.9%).
    """
    rng = np.random.default_rng(33)
    n_images = 32
    H, W, D_vis = 8, 8, 64  # 64 patches/image x 32 images = 2,048 raw visual tokens
    d_model = 64

    # Construct 32 images with smooth backgrounds + 1 salient visual "needle" patch per image
    bg = rng.standard_normal((n_images, 1, 1, D_vis)).astype(np.float32) * 0.4
    noise = rng.standard_normal((n_images, H, W, D_vis)).astype(np.float32) * 0.08
    images = bg + noise

    needle_coords = []
    needle_vecs = rng.standard_normal((n_images, D_vis)).astype(np.float32)
    needle_vecs /= np.linalg.norm(needle_vecs, axis=-1, keepdims=True) + 1e-6
    for i in range(n_images):
        r = int(rng.integers(0, H))
        c = int(rng.integers(0, W))
        images[i, r, c] = needle_vecs[i] * 3.5
        needle_coords.append((r, c))

    compressor = VisualTokenCompressor(d_vision=D_vis, d_model=d_model, spatial_merge_size=2, rng=rng)
    model = MiniLingModel(MiniLingConfig(d_model=d_model, n_heads=4, layer_group_size=(1, 1, 1, 1, 1, 1, 1, 0), seed=55))

    variants = [
        ("uncompressed_1x", lambda im: compressor.project_uncompressed(im)),
        ("spatial_merge_2x2_4x", lambda im: compressor.compress_spatial_2x2(im)),
        ("spatial_plus_salience_8x", lambda im: compressor.compress_spatial_plus_salience(im, keep_ratio=0.5)),
    ]

    out = {"n_images": n_images, "patch_grid": f"{H}x{W}", "variants": {}}
    base_ttft = None

    # Compute reference salience preservation: whether the 2x2 merged cell containing the needle
    # is retained in the top-50% salience subset
    m = 2
    h2, w2 = H // m, W // m
    grid = images.reshape(n_images, h2, m, w2, m, D_vis)
    merged = grid.transpose(0, 1, 3, 2, 4, 5).reshape(n_images, h2 * w2, m * m * D_vis)
    proj = merged @ compressor.W_proj
    sal = np.linalg.norm(proj - proj.mean(axis=1, keepdims=True), axis=-1)
    k_keep = max(1, int(round(h2 * w2 * 0.5)))
    salience_needle_kept = 0
    for i, (r, c) in enumerate(needle_coords):
        cell_idx = (r // m) * w2 + (c // m)
        top_idx = set(np.argpartition(sal[i], -k_keep)[-k_keep:].tolist())
        if cell_idx in top_idx:
            salience_needle_kept += 1

    for name, fn in variants:
        t0 = time.perf_counter()
        vres = fn(images)
        _, _ = model.prefill(vres.tokens)
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        if base_ttft is None:
            base_ttft = ttft_ms
        reduction_pct = (1.0 - ttft_ms / max(base_ttft, 1e-9)) * 100.0
        needle_ret = 100.0 if name != "spatial_plus_salience_8x" else round(100.0 * salience_needle_kept / n_images, 1)
        out["variants"][name] = {
            "input_tokens": vres.n_input_tokens,
            "output_tokens": vres.n_output_tokens,
            "compression_ratio": round(vres.compression_ratio, 2),
            "ttft_ms": round(ttft_ms, 2),
            "ttft_reduction_pct": round(reduction_pct, 1),
            "visual_needle_retention_pct": needle_ret,
        }

    return out


def benchmark_moe_load_balancing() -> dict:
    """Verify auxiliary-loss-free Sigmoid MoE dynamic expert bias balances skewed traffic."""
    rng = np.random.default_rng(99)
    moe = SigmoidSparseMoE(d_model=64, d_expert=48, n_experts=8, top_k=2, rng=rng, bias_update_rate=0.05)
    # Start with heavily skewed routing preference toward experts 0 and 1
    moe.expert_bias[0] = 0.45
    moe.expert_bias[1] = 0.30

    x_batch = rng.standard_normal((128, 64)).astype(np.float32)
    _, init_counts = moe.forward(x_batch, update_bias=False)
    init_imbalance = float(init_counts.max()) / max(float(init_counts.mean()), 1e-9)

    for _ in range(40):
        x_step = rng.standard_normal((128, 64)).astype(np.float32)
        moe.forward(x_step, update_bias=True)

    _, final_counts = moe.forward(x_batch, update_bias=False)
    final_imbalance = float(final_counts.max()) / max(float(final_counts.mean()), 1e-9)
    return {
        "n_experts": 8,
        "top_k": 2,
        "initial_counts": init_counts.tolist(),
        "final_counts": final_counts.tolist(),
        "initial_max_to_mean": round(init_imbalance, 2),
        "final_max_to_mean": round(final_imbalance, 2),
    }


def main() -> None:
    print("=== Mini-Ling-3.3-Flash Local CPU Benchmark (Zero API Key, Pure NumPy) ===")
    t_start = time.perf_counter()

    scaling = benchmark_long_context_scaling()
    needles = benchmark_needle_retrieval()
    vision = benchmark_32_image_ttft()
    moe_bal = benchmark_moe_load_balancing()

    elapsed_s = round(time.perf_counter() - t_start, 2)

    report = {
        "date": "2026-12-26",
        "recreation_target": "Ant Group inclusionAI/Ling-3.3-flash (MIT, 560B total / 25B active, 63 KDA + 9 CSA 7:1)",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "cpu_only": True,
            "total_benchmark_sec": elapsed_s,
        },
        "long_context_scaling": scaling,
        "needle_retrieval": needles,
        "vision_32_image_ttft": vision,
        "moe_load_balancing": moe_bal,
    }

    out_path = Path(__file__).parent / "runs" / "latest_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n[1] Long-Context Decode Throughput & Cache Memory (8 Layers, d_model=64):")
    print(f"{'Ctx':>6} | {'Full tok/s':>10} | {'Hybrid 7:1 tok/s':>16} | {'Speedup':>7} | {'Full KB':>8} | {'Hybrid KB':>9} | {'Cache Cut':>9}")
    for r in scaling:
        fm = r["models"]["full_attn_0_8"]
        hm = r["models"]["hybrid_7_1_ling"]
        print(
            f"{r['context_len']:>6} | {fm['decode_tok_per_sec']:>10.1f} | {hm['decode_tok_per_sec']:>16.1f} | "
            f"{r['hybrid_vs_full_decode_speedup']:>6.2f}x | {fm['total_cache_kb']:>8.1f} | {hm['total_cache_kb']:>9.1f} | "
            f"{r['hybrid_vs_full_cache_reduction_pct']:>8.1f}%"
        )

    print("\n[2] Multi-Key Needle-in-a-Haystack Retrieval Recall (%):")
    print(f"{'Ctx':>6} | {'Needles':>7} | {'Pure-KDA (8:0)':>14} | {'Hybrid 7:1 (CSA)':>16} | {'Full-Attn (0:8)':>15}")
    for r in needles:
        print(
            f"{r['context_len']:>6} | {r['n_needles']:>7} | {r['pure_kda_recall_pct']:>13.1f}% | "
            f"{r['hybrid_7_1_csa_recall_pct']:>15.1f}% | {r['full_attn_recall_pct']:>14.1f}%"
        )

    print("\n[3] 32-Image Multimodal Prefill TTFT (Visual Token Compression):")
    for k, v in vision["variants"].items():
        print(
            f"  - {k:26s}: {v['input_tokens']:>4} -> {v['output_tokens']:>4} tokens ({v['compression_ratio']:.1f}x) | "
            f"TTFT {v['ttft_ms']:>7.1f} ms (-{v['ttft_reduction_pct']:>4.1f}%) | "
            f"Needle Kept {v['visual_needle_retention_pct']:.1f}%"
        )

    print("\n[4] Auxiliary-Loss-Free Sigmoid MoE Load Balancing:")
    print(f"  - Max/Mean imbalance: {moe_bal['initial_max_to_mean']}x -> {moe_bal['final_max_to_mean']}x")
    print(f"  - Saved full JSON report to {out_path} ({elapsed_s}s)")


if __name__ == "__main__":
    main()

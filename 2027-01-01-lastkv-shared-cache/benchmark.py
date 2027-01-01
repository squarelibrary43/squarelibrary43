"""End-to-end reproducible benchmark for Mini-LastKV (10-layer pure-NumPy Transformer).

Compares:
  1. Full-KV Transformer (10 layers, 10 global KV caches)
  2. Naive Zero-Shot Drop (Full-KV weights evaluated with last-layer KV only, no adaptation)
  3. LastKV Retrofit (Full-KV weights retrofitted to LastKV with 25% compute)
  4. LastKV From Scratch (trained natively with shared last-layer KV + learned boundary gate)
  5. LastKV No-Blend Ablation (boundary gate disabled: alpha = 1.0)

Also measures true streaming KV-cache memory scaling from T=64 to T=4096 tokens and
saves benchmark_results.json + kv_scaling.svg to outputs/.
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from mini_lastkv.data import VOCAB, build_dataset
from mini_lastkv.model import LastKVConfig, MiniLastKV
from mini_lastkv.train import evaluate_model, retrofit_to_lastkv, train_model
from mini_lastkv.cache_sim import measure_kv_scaling, streaming_forward


def _render_kv_svg(scaling_rows, out_path: str) -> None:
    """Render a clean standalone SVG chart comparing Full-KV vs LastKV cache size (KiB, BF16)."""
    w, h = 720, 360
    pad_l, pad_r, pad_t, pad_b = 80, 36, 56, 60
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_kib = max(r["full_kv_bf16_bytes"] / 1024.0 for r in scaling_rows) * 1.12
    n = len(scaling_rows)
    group_w = plot_w / n
    bar_w = group_w * 0.30

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="12"/>',
        '<text x="80" y="30" fill="#f0f6fc" font-family="system-ui,sans-serif" font-size="16" font-weight="700">Mini-LastKV (10 Layers, C=8): Persistent KV Cache Memory (BF16 KiB)</text>',
        '<rect x="495" y="18" width="12" height="12" fill="#f85149" rx="2"/><text x="513" y="29" fill="#c9d1d9" font-family="system-ui,sans-serif" font-size="12">Full-KV (10L)</text>',
        '<rect x="605" y="18" width="12" height="12" fill="#3fb950" rx="2"/><text x="623" y="29" fill="#c9d1d9" font-family="system-ui,sans-serif" font-size="12">LastKV (1L+bnd)</text>',
    ]

    # Grid lines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        val = max_kib * frac
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#21262d" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" fill="#8b949e" font-family="monospace" font-size="11">{val:.0f}</text>')

    for i, r in enumerate(scaling_rows):
        cx = pad_l + group_w * (i + 0.5)
        full_kib = r["full_kv_bf16_bytes"] / 1024.0
        last_kib = r["lastkv_bf16_bytes"] / 1024.0
        fh = (full_kib / max_kib) * plot_h
        lh = (last_kib / max_kib) * plot_h
        fy = pad_t + plot_h - fh
        ly = pad_t + plot_h - lh

        lines.append(f'<rect x="{cx - bar_w - 4:.1f}" y="{fy:.1f}" width="{bar_w:.1f}" height="{fh:.1f}" fill="#f85149" rx="3"/>')
        lines.append(f'<text x="{cx - bar_w/2 - 4:.1f}" y="{fy - 6:.1f}" text-anchor="middle" fill="#ffa198" font-family="monospace" font-size="10">{full_kib:.1f}</text>')

        lines.append(f'<rect x="{cx + 4:.1f}" y="{ly:.1f}" width="{bar_w:.1f}" height="{lh:.1f}" fill="#3fb950" rx="3"/>')
        lines.append(f'<text x="{cx + bar_w/2 + 4:.1f}" y="{ly - 6:.1f}" text-anchor="middle" fill="#7ee787" font-family="monospace" font-size="10">{last_kib:.1f}</text>')

        lines.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 22:.1f}" text-anchor="middle" fill="#c9d1d9" font-family="monospace" font-size="12">T={r["seq_len"]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{pad_t + plot_h + 40:.1f}" text-anchor="middle" fill="#58a6ff" font-family="monospace" font-size="11">-{r["reduction_pct"]:.1f}% ({r["compression_ratio"]:.2f}x)</text>')

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    t_start = time.time()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(out_dir, exist_ok=True)

    cfg = LastKVConfig(
        vocab_size=len(VOCAB),
        d_model=24,
        n_heads=4,
        n_layers=10,   # 10 layers -> asymptotic 10x / -90.0% KV cache reduction (matching Qwen4's 10 global KV layers)
        d_ff=48,
        chunk_size=8,
        max_seq_len=4096,
        seed=42,
    )
    ds = build_dataset(n_train=900, n_test=180, seed=42)
    train_tokens = ds["train_tokens"]
    test_tokens = ds["test_tokens"]

    base_steps = 440
    retrofit_steps = 110  # 25% of pretraining steps

    print(f"[Mini-LastKV] Config: L={cfg.n_layers}, d_model={cfg.d_model}, n_heads={cfg.n_heads}, C={cfg.chunk_size}, T=64")
    print(f"[Mini-LastKV] Train={len(train_tokens)} seqs, Test={len(test_tokens)} seqs (random chance = 12.5%)")

    # 1. Full-KV Baseline
    t0 = time.time()
    full_model = MiniLastKV(cfg)
    print(f"[1/4] Training Full-KV ({full_model.num_params():,} params, {base_steps} steps)...")
    full_res = train_model(full_model, train_tokens, test_tokens, mode="full_kv", steps=base_steps, batch_size=32, lr=7e-3, seed=101)
    t_full = time.time() - t0
    print(f"      Full-KV test acc: {full_res['final']['overall_query_acc']*100:.1f}% ({t_full:.1f}s)")

    # 2. Naive Zero-Shot Drop (inference-only trick on frozen Full-KV)
    naive_metrics = evaluate_model(full_model, test_tokens, mode="lastkv_no_blend")
    print(f"[2/4] Naive Zero-Shot Drop acc: {naive_metrics['overall_query_acc']*100:.1f}% (retired={naive_metrics['retired_long_range_acc']*100:.1f}%)")

    # 3. LastKV Retrofit (starting from Full-KV checkpoint, 25% compute)
    t0 = time.time()
    print(f"[3/4] Retrofitting Full-KV -> LastKV ({retrofit_steps} steps = 25% compute)...")
    retro_model, retro_res = retrofit_to_lastkv(
        full_model, train_tokens, test_tokens, retrofit_steps=retrofit_steps, batch_size=32, lr=7e-3, seed=202
    )
    t_retro = time.time() - t0
    print(f"      LastKV Retrofit test acc: {retro_res['final']['overall_query_acc']*100:.1f}% ({t_retro:.1f}s)")

    # 4. LastKV From Scratch
    t0 = time.time()
    scratch_model = MiniLastKV(cfg)
    print(f"[4/4] Training LastKV From Scratch ({base_steps} steps)...")
    scratch_res = train_model(scratch_model, train_tokens, test_tokens, mode="lastkv", steps=base_steps, batch_size=32, lr=7e-3, seed=303)
    t_scratch = time.time() - t0
    print(f"      LastKV Scratch test acc: {scratch_res['final']['overall_query_acc']*100:.1f}% ({t_scratch:.1f}s)")

    # 5. Ablation: LastKV No-Blend (boundary gate disabled)
    t0 = time.time()
    noblend_model = MiniLastKV(cfg)
    print(f"[Ablation] Training LastKV No-Blend ({base_steps} steps, alpha=1.0)...")
    noblend_res = train_model(noblend_model, train_tokens, test_tokens, mode="lastkv_no_blend", steps=base_steps, batch_size=32, lr=7e-3, seed=404)
    t_noblend = time.time() - t0
    print(f"           LastKV No-Blend test acc: {noblend_res['final']['overall_query_acc']*100:.1f}% ({t_noblend:.1f}s)")

    # Verify streaming equivalence on the trained LastKV model
    sample = test_tokens[:4]
    diff_stream = float(np.max(np.abs(
        scratch_model.forward(sample, mode="lastkv") - streaming_forward(scratch_model, sample, mode="lastkv").logits
    )))

    # Measure true streaming KV-cache memory scaling up to T=4096
    scaling = measure_kv_scaling(scratch_model, lengths=[64, 256, 1024, 4096])

    # Save checkpoints and outputs
    full_model.save(os.path.join(out_dir, "full_kv_ckpt.npz"))
    retro_model.save(os.path.join(out_dir, "lastkv_retrofit_ckpt.npz"))
    scratch_model.save(os.path.join(out_dir, "lastkv_scratch_ckpt.npz"))
    _render_kv_svg(scaling, os.path.join(out_dir, "kv_scaling.svg"))

    alphas_retro = retro_model.boundary_alphas()[:-1]  # layers 0..L-2
    alphas_scratch = scratch_model.boundary_alphas()[:-1]

    summary = {
        "config": {
            "n_layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "d_ff": cfg.d_ff,
            "chunk_size": cfg.chunk_size,
            "seq_len": 64,
            "num_params": full_model.num_params(),
            "base_steps": base_steps,
            "retrofit_steps": retrofit_steps,
            "n_train": len(train_tokens),
            "n_test": len(test_tokens),
        },
        "models": {
            "full_kv": {**full_res["final"], "train_sec": round(t_full, 2)},
            "naive_zero_shot_drop": naive_metrics,
            "lastkv_retrofit": {
                **retro_res["final"],
                "train_sec": round(t_retro, 2),
                "mean_boundary_alpha": round(float(np.mean(alphas_retro)), 4),
            },
            "lastkv_scratch": {
                **scratch_res["final"],
                "train_sec": round(t_scratch, 2),
                "mean_boundary_alpha": round(float(np.mean(alphas_scratch)), 4),
            },
            "lastkv_no_blend": {**noblend_res["final"], "train_sec": round(t_noblend, 2)},
        },
        "streaming_max_abs_diff": diff_stream,
        "kv_memory_scaling": scaling,
        "total_runtime_sec": round(time.time() - t_start, 2),
    }

    with open(os.path.join(out_dir, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY TABLE (Held-out Test Set: 180 seqs / 1,080 queries) ===")
    print(f"{'Model':<22} {'Overall':>8} {'Boundary':>9} {'Retired':>8} {'2-Hop':>8} {'Q-Loss':>8}")
    for name in ("full_kv", "naive_zero_shot_drop", "lastkv_retrofit", "lastkv_scratch", "lastkv_no_blend"):
        m = summary["models"][name]
        print(
            f"{name:<22} {m['overall_query_acc']*100:7.1f}% {m['boundary_acc']*100:8.1f}% "
            f"{m['retired_long_range_acc']*100:7.1f}% {m['two_hop_acc']*100:7.1f}% {m['query_loss']:8.3f}"
        )

    print("\n=== TRUE STREAMING KV-CACHE SCALING (10 Layers, C=8, BF16) ===")
    for r in scaling:
        print(
            f"T={r['seq_len']:4d}: Full-KV={r['full_kv_bf16_bytes']/1024:6.1f} KiB "
            f"-> LastKV={r['lastkv_bf16_bytes']/1024:5.1f} KiB "
            f"(-{r['reduction_pct']:5.2f}%, {r['compression_ratio']:.2f}x smaller)"
        )
    print(f"\nStreaming vs Chunked max abs diff: {diff_stream:.2e}")
    print(f"Total benchmark runtime: {summary['total_runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()

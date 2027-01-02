"""Reproducible 5-way ablation benchmark + SVG chart generator for Mini-River-1."""

from __future__ import annotations
import json
import os
import time
import numpy as np

from mini_river1.config import (
    MiniRiver1Config,
    river1_kv_cache_bytes_per_token,
    latent_moe_dispatch_savings,
)
from mini_river1.model import MiniRiver1LM
from mini_river1.dataset import generate_batch


def evaluate(model: MiniRiver1LM, x: np.ndarray, y: np.ndarray, m_all: np.ndarray, m_api: np.ndarray, m_kv: np.ndarray) -> dict[str, float]:
    logits, _ = model.forward(x)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
    B, T, V = logits.shape
    nll = -np.log(np.clip(probs.reshape(B * T, V)[np.arange(B * T), y.reshape(B * T)], 1e-12, 1.0)).reshape(B, T)
    preds = np.argmax(logits, axis=-1)

    ce_all = float(np.sum(nll * m_all) / np.sum(m_all))
    ce_api = float(np.sum(nll * m_api) / np.sum(m_api))
    ce_kv = float(np.sum(nll * m_kv) / np.sum(m_kv))
    acc_all = float(np.sum((preds == y) * m_all) / np.sum(m_all))
    acc_api = float(np.sum((preds == y) * m_api) / np.sum(m_api))
    acc_kv = float(np.sum((preds == y) * m_kv) / np.sum(m_kv))
    return {
        "val_ce_all": round(ce_all, 4),
        "val_ce_api": round(ce_api, 4),
        "val_ce_kv": round(ce_kv, 4),
        "val_acc_all_pct": round(acc_all * 100.0, 2),
        "val_acc_api_pct": round(acc_api * 100.0, 2),
        "val_acc_kv_pct": round(acc_kv * 100.0, 2),
    }


def run_variant(
    name: str,
    cfg: MiniRiver1Config,
    train_batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    val_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    lr: float = 7e-3,
) -> dict:
    t0 = time.perf_counter()
    model = MiniRiver1LM(cfg)
    for x, y, m_all in train_batches:
        model.loss_and_backward(x, y, m_all)
        model.step_optimizer(lr=lr)
    elapsed = time.perf_counter() - t0

    # Evaluate on held-out validation batch
    ev = evaluate(model, *val_data)
    # Measure expert load distribution on validation batch
    load_stats = model.expert_load_stats()
    # Average histogram across layers for plotting
    mean_hist = np.mean([blk.moe.last_load_histogram for blk in model.blocks], axis=0)
    dispatch_b = model.blocks[0].moe.dispatch_bytes_per_token(bytes_per_elem=2)
    counts = model.parameter_counts()

    return {
        "name": name,
        "elapsed_s": round(elapsed, 2),
        "params": counts,
        "dispatch_bytes_per_token_bf16": int(dispatch_b),
        "metrics": ev,
        "routing": {
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in load_stats.items()},
            "mean_histogram": [round(float(v), 5) for v in mean_hist],
        },
    }


def write_router_balance_svg(results: list[dict], out_path: str) -> None:
    """Plot expert load histograms for No-Balance vs Aux-Loss vs Loss-Free."""
    by_name = {r["name"]: r for r in results}
    series = [
        ("No-Balance Routing", "#dc2626", by_name["No-Balance Routing"]),
        ("Aux-Loss Routing", "#d97706", by_name["Aux-Loss Routing"]),
        ("River-1 Loss-Free Routing", "#059669", by_name["Mini-River-1 (Full)"]),
    ]
    W, H = 880, 360
    pad_l, pad_r, pad_t, pad_b = 64, 30, 56, 62
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b
    n_exp = 16
    uniform = 1.0 / n_exp
    max_y = max(max(max(s[2]["routing"]["mean_histogram"]) for s in series), 0.16) * 1.12

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="440" y="28" text-anchor="middle" font-family="system-ui,sans-serif" font-size="16" font-weight="700" fill="#0f172a">Mini-River-1 Expert Load Distribution (16 Experts, Top-2)</text>',
        '<text x="440" y="46" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11.5" fill="#475569">Loss-Free FP32 Histogram Routing achieves near-uniform load without aux-loss interference</text>',
    ]
    # Axes & grid
    for frac in [0.0, 0.05, 0.10, 0.15, 0.20]:
        if frac > max_y:
            continue
        y = pad_t + plot_h * (1.0 - frac / max_y)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10.5" fill="#64748b">{frac*100:.0f}%</text>')

    # Uniform target dashed line
    y_uni = pad_t + plot_h * (1.0 - uniform / max_y)
    lines.append(f'<line x1="{pad_l}" y1="{y_uni:.1f}" x2="{W - pad_r}" y2="{y_uni:.1f}" stroke="#0f172a" stroke-width="1.2" stroke-dasharray="5,4"/>')
    lines.append(f'<text x="{W - pad_r - 4}" y="{y_uni - 5:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10.5" font-weight="600" fill="#0f172a">Ideal Uniform (6.25%)</text>')

    group_w = plot_w / n_exp
    bar_w = (group_w - 8) / len(series)
    for e in range(n_exp):
        gx = pad_l + e * group_w + 4
        for si, (_, color, rec) in enumerate(series):
            val = rec["routing"]["mean_histogram"][e]
            bh = plot_h * (val / max_y)
            bx = gx + si * bar_w
            by = pad_t + plot_h - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 1:.1f}" height="{bh:.1f}" rx="2" fill="{color}" opacity="0.88"/>')
        lines.append(f'<text x="{gx + (group_w - 8)/2:.1f}" y="{H - pad_b + 16}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10.5" fill="#475569">E{e}</text>')

    # Legend
    lx = pad_l
    ly = H - 18
    for label, color, rec in series:
        cv = rec["routing"]["load_cv"]
        mx = rec["routing"]["max_to_mean_load"]
        text = f"{label} (CV={cv:.2f}, max/mean={mx:.2f}x)"
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{color}"/>')
        lines.append(f'<text x="{lx + 16}" y="{ly}" font-family="system-ui,sans-serif" font-size="11" fill="#1e293b">{text}</text>')
        lx += 275

    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def write_ablation_svg(results: list[dict], out_path: str) -> None:
    """Plot API Recall & Long-Range KV Retrieval accuracy across all 5 variants."""
    W, H = 880, 360
    pad_l, pad_r, pad_t, pad_b = 64, 30, 56, 76
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="440" y="28" text-anchor="middle" font-family="system-ui,sans-serif" font-size="16" font-weight="700" fill="#0f172a">Mini-River-1 5-Way Ablation: API N-gram Recall vs Long-Range KV Retrieval</text>',
        '<text x="440" y="46" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11.5" fill="#475569">Identical 120-step training budget on CPU (pure NumPy, zero API key)</text>',
    ]
    for pct in [0, 25, 50, 75, 100]:
        y = pad_t + plot_h * (1.0 - pct / 100.0)
        lines.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{W - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="10.5" fill="#64748b">{pct}%</text>')

    n = len(results)
    group_w = plot_w / n
    bar_w = min(38.0, (group_w - 26) / 2.0)
    for i, r in enumerate(results):
        cx = pad_l + (i + 0.5) * group_w
        api = r["metrics"]["val_acc_api_pct"]
        kv = r["metrics"]["val_acc_kv_pct"]
        for bi, (val, color) in enumerate([(api, "#2563eb"), (kv, "#10b981")]):
            bh = plot_h * (val / 100.0)
            bx = cx - bar_w - 2 + bi * (bar_w + 4)
            by = pad_t + plot_h - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
            lines.append(f'<text x="{bx + bar_w/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10.5" font-weight="600" fill="#1e293b">{val:.1f}%</text>')

        short_label = r["name"].replace(" (Full)", "").replace(" Ablation", "")
        lines.append(f'<text x="{cx:.1f}" y="{H - pad_b + 18}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="11" font-weight="600" fill="#0f172a">{short_label}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H - pad_b + 34}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" fill="#64748b">CE={r["metrics"]["val_ce_all"]:.3f} | {r["dispatch_bytes_per_token_bf16"]}B/tok</text>')

    # Legend
    lines.append(f'<rect x="{pad_l}" y="{H - 22}" width="12" height="12" rx="2" fill="#2563eb"/>')
    lines.append(f'<text x="{pad_l + 18}" y="{H - 12}" font-family="system-ui,sans-serif" font-size="11.5" fill="#1e293b">API 3-gram Recall Acc (%)</text>')
    lines.append(f'<rect x="{pad_l + 220}" y="{H - 22}" width="12" height="12" rx="2" fill="#10b981"/>')
    lines.append(f'<text x="{pad_l + 238}" y="{H - 12}" font-family="system-ui,sans-serif" font-size="11.5" fill="#1e293b">Long-Range KV Retrieval Acc (%) [dist &gt; W=8]</text>')
    lines.append("</svg>")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    steps = 120
    batch_size = 24
    seq_len = 32

    # Pre-generate identical training stream & held-out validation batch for all variants
    tr_rng = np.random.default_rng(20270102)
    train_batches = []
    for _ in range(steps):
        x, y, m_all, _, _ = generate_batch(batch_size, seq_len=seq_len, rng=tr_rng)
        train_batches.append((x, y, m_all))
    val_data = generate_batch(128, seq_len=seq_len, rng=np.random.default_rng(99999))

    base_kwargs = dict(
        d_model=48, d_latent=24, n_layers=4, n_heads=4, n_kv_heads=2,
        d_mla_latent=12, window_size=8, n_experts=16, top_k=2, d_expert_hidden=32,
        engram_primes=(257, 509, 1009), engram_dim=16, seed=42,
    )

    variants = [
        ("Mini-River-1 (Full)", MiniRiver1Config(**base_kwargs, use_engram=True, use_latent_moe=True, routing_mode="loss_free", bias_lr=0.06)),
        ("No-Engram Ablation", MiniRiver1Config(**base_kwargs, use_engram=False, use_latent_moe=True, routing_mode="loss_free", bias_lr=0.06)),
        ("No-Balance Routing", MiniRiver1Config(**base_kwargs, use_engram=True, use_latent_moe=True, routing_mode="none")),
        ("Aux-Loss Routing", MiniRiver1Config(**base_kwargs, use_engram=True, use_latent_moe=True, routing_mode="aux_loss", aux_loss_coef=0.15)),
        ("Full-Width MoE", MiniRiver1Config(**base_kwargs, use_engram=True, use_latent_moe=False, routing_mode="loss_free", bias_lr=0.06)),
    ]

    results = []
    print(f"Running 5-way Mini-River-1 ablation ({steps} steps x batch {batch_size}, seq_len={seq_len})...")
    for name, cfg in variants:
        r = run_variant(name, cfg, train_batches, val_data)
        results.append(r)
        m = r["metrics"]
        rt = r["routing"]
        print(
            f"  {name:<22s} | CE={m['val_ce_all']:.4f} | API={m['val_acc_api_pct']:5.1f}% | "
            f"KV={m['val_acc_kv_pct']:5.1f}% | max/mean={rt['max_to_mean_load']:.2f}x | "
            f"CV={rt['load_cv']:.2f} | disp={r['dispatch_bytes_per_token_bf16']}B/tok | {r['elapsed_s']:.1f}s"
        )

    payload = {
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "river1_scale_math": {
            "kv_cache": river1_kv_cache_bytes_per_token(),
            "latent_dispatch": latent_moe_dispatch_savings(),
        },
        "variants": results,
    }
    with open("outputs/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    write_router_balance_svg(results, "outputs/router_balance.svg")
    write_ablation_svg(results, "outputs/ablation_summary.svg")
    print("\nSaved outputs/benchmark_results.json, outputs/router_balance.svg, outputs/ablation_summary.svg")


if __name__ == "__main__":
    main()

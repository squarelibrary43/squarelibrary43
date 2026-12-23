#!/usr/bin/env python3
"""One-command runnable benchmark for Mini-Nested-MoE (arXiv:2612.37744v1).

Runs:
1. Pretraining full-capacity Teacher MoE T_0 (L=3, E=16, top-k=2) in pure NumPy float32
2. Stage 1 (Training-Free) across B = [16, 12, 8, 4]:
   - Frequency Pruning (static)
   - Routing-Mass / Norm Pruning (static)
   - Width-Sliced Supernet
   - Static Backward Ordering (no recalibration, no ending-position constraint)
   - Nested-MoE Stage 1 (Recalibrated + Signed Interactions + Ending-Position Constraint)
3. Stage 2 (Lightweight Recovery) across B = [16, 12, 8, 4] on identical steps/data:
   - Width-Sliced Supernet + Joint KD
   - Conventional Sandwich / Joint KD (Stage 1 order, NO verifier masking)
   - Nested-MoE Stage 2 (Stage 1 order + Verifier-Protected Joint Distillation)
4. Prefix Checkpoint Export Audit (1 shared vs 4 standalone checkpoints, bit-exact check)

Writes structured results to runs/latest_report.json.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence
import numpy as np

from mini_nested_moe import (
    NestedMoEConfig,
    NestedMoEModel,
    Vocab,
    apply_expert_permutation,
    build_datasets,
    build_teacher_cache,
    evaluate_model,
    evaluate_width_sliced_supernet,
    export_and_audit_prefixes,
    frequency_ordering,
    recalibrated_backward_ordering,
    routing_norm_ordering,
    static_backward_ordering,
    train_teacher,
    train_width_sliced_joint_kd,
    verifier_protected_joint_distillation,
)
from mini_nested_moe.baselines import measure_order_end_retention


def eval_ordered_method(
    teacher: NestedMoEModel,
    orders: Sequence[Sequence[int]],
    cal_samples: List[Any],
    test_samples: List[Any],
    vocab: Vocab,
    budget_ladder: Sequence[int],
) -> Dict[int, Dict[str, float]]:
    reordered = apply_expert_permutation(teacher, orders)
    end_rets = measure_order_end_retention(teacher, cal_samples, vocab, orders, budget_ladder)
    full_bytes = teacher.routed_expert_bytes(budget=teacher.cfg.n_experts)
    out: Dict[int, Dict[str, float]] = {}
    for b in budget_ladder:
        m = evaluate_model(reordered, test_samples, vocab, budget=b)
        r_bytes = reordered.routed_expert_bytes(budget=b)
        m["routed_kb"] = round(r_bytes / 1024.0, 2)
        m["routed_reduction_pct"] = round(100.0 * (1.0 - r_bytes / full_bytes), 2)
        m["end_retention"] = round(end_rets[b], 4)
        out[b] = m
    return out


def eval_stage2_model(
    model: NestedMoEModel,
    test_samples: List[Any],
    vocab: Vocab,
    budget_ladder: Sequence[int],
    teacher_acc: float,
    width_sliced: bool = False,
) -> Dict[int, Dict[str, float]]:
    E = model.cfg.n_experts
    full_bytes = model.routed_expert_bytes(budget=E)
    out: Dict[int, Dict[str, float]] = {}
    for b in budget_ladder:
        if width_sliced:
            ratio = b / float(E)
            m = evaluate_model(model, test_samples, vocab, budget=E, width_ratio=ratio)
            r_bytes = model.routed_expert_bytes(budget=E, width_ratio=ratio)
        else:
            m = evaluate_model(model, test_samples, vocab, budget=b)
            r_bytes = model.routed_expert_bytes(budget=b)
        m["routed_kb"] = round(r_bytes / 1024.0, 2)
        m["routed_reduction_pct"] = round(100.0 * (1.0 - r_bytes / full_bytes), 2)
        m["teacher_acc_retention_pct"] = round(100.0 * (m["exact_match"] / max(1e-9, teacher_acc)), 2)
        out[b] = m
    return out


def format_pct(v: float) -> str:
    return f"{v * 100.0:5.1f}%"


def main() -> None:
    t0_all = time.perf_counter()
    budget_ladder = (16, 12, 8, 4)

    vocab = Vocab()
    splits = build_datasets(
        vocab,
        n_train=1800,
        n_cal=128,
        n_distill=640,
        n_test=200,
        seed=20261223,
    )

    cfg = NestedMoEConfig(
        vocab_size=vocab.size,
        max_seq_len=24,
        d_model=48,
        n_heads=4,
        n_layers=3,
        n_experts=16,
        top_k=2,
        d_ff=32,
        budget_ladder=budget_ladder,
    )

    print("=== Mini-Nested-MoE (Pure NumPy Recreation of arXiv:2612.37744v1) ===")
    print(f"Architecture: L={cfg.n_layers}, E={cfg.n_experts}, top-k={cfg.top_k}, d_model={cfg.d_model}, d_ff={cfg.d_ff}")
    print(f"Splits: train={len(splits['train'])}, cal={len(splits['cal'])}, distill={len(splits['distill'])}, test={len(splits['test'])}")

    # 1. Pretrain full-capacity teacher MoE T_0
    t_pre = time.perf_counter()
    teacher = NestedMoEModel(cfg, seed=2026)
    pretrain_info = train_teacher(
        teacher,
        splits["train"],
        vocab,
        steps=380,
        batch_size=64,
        lr=4.5e-3,
        aux_coef=0.03,
        seed=123,
    )
    teacher_eval = evaluate_model(teacher, splits["test"], vocab, budget=16)
    pretrain_sec = time.perf_counter() - t_pre
    print(
        f"[Teacher T_0] loss {pretrain_info['first_loss']:.3f} -> {pretrain_info['final_loss']:.3f} "
        f"| test exact-match={format_pct(teacher_eval['exact_match'])} "
        f"| closure={format_pct(teacher_eval['closure_rate'])} ({pretrain_sec:.2f}s)"
    )

    # 2. Stage 1 (Training-Free) Comparison
    t_s1 = time.perf_counter()
    freq_orders = frequency_ordering(teacher, splits["cal"], vocab)
    norm_orders = routing_norm_ordering(teacher, splits["cal"], vocab)
    static_bw_res = static_backward_ordering(teacher, splits["cal"], vocab, budget_ladder)
    nested_s1_res = recalibrated_backward_ordering(
        teacher,
        splits["cal"],
        vocab,
        budget_ladder=budget_ladder,
        use_recalibration=True,
        use_end_constraint=True,
    )

    stage1_results: Dict[str, Dict[int, Dict[str, float]]] = {
        "frequency_pruning": eval_ordered_method(
            teacher, freq_orders, splits["cal"], splits["test"], vocab, budget_ladder
        ),
        "routing_norm_pruning": eval_ordered_method(
            teacher, norm_orders, splits["cal"], splits["test"], vocab, budget_ladder
        ),
        "width_sliced_supernet": evaluate_width_sliced_supernet(
            teacher, splits["test"], vocab, budget_ladder
        ),
        "static_backward_ablation": eval_ordered_method(
            teacher, static_bw_res.orders, splits["cal"], splits["test"], vocab, budget_ladder
        ),
        "nested_moe_stage1": eval_ordered_method(
            teacher, nested_s1_res.orders, splits["cal"], splits["test"], vocab, budget_ladder
        ),
    }
    stage1_sec = time.perf_counter() - t_s1

    print(f"\n--- Stage 1 (Training-Free) [{stage1_sec:.2f}s] ---")
    print(f"{'Method':<28} | {'M16 (EM/Cl)':>13} | {'M12 (EM/Cl)':>13} | {'M8 (EM/Cl)':>13} | {'M4 (EM/Cl)':>13}")
    for name, res in stage1_results.items():
        cols = [
            f"{res[b]['exact_match']*100:5.1f}/{res[b]['closure_rate']*100:5.1f}%"
            for b in budget_ladder
        ]
        print(f"{name:<28} | {cols[0]:>13} | {cols[1]:>13} | {cols[2]:>13} | {cols[3]:>13}")

    # 3. Stage 2 (Lightweight Recovery) Comparison on identical steps/data
    t_s2 = time.perf_counter()
    teacher_cache = build_teacher_cache(teacher, splits["distill"], vocab)
    s1_model = apply_expert_permutation(teacher, nested_s1_res.orders)

    s2_steps = 80
    s2_batch = 24
    s2_lr = 1.8e-3

    ws_s2_model = train_width_sliced_joint_kd(
        teacher, teacher_cache, budget_ladder=budget_ladder,
        steps=s2_steps, batch_size=s2_batch, lr=s2_lr, seed=2026
    )
    conv_s2_model, conv_stats = verifier_protected_joint_distillation(
        s1_model, teacher_cache, vocab, budget_ladder=budget_ladder,
        steps=s2_steps, batch_size=s2_batch, lr=s2_lr,
        use_verifier_mask=False, seed=2026
    )
    nested_s2_model, nested_stats = verifier_protected_joint_distillation(
        s1_model, teacher_cache, vocab, budget_ladder=budget_ladder,
        steps=s2_steps, batch_size=s2_batch, lr=s2_lr,
        use_verifier_mask=True, seed=2026
    )

    t_acc = teacher_eval["exact_match"]
    stage2_results: Dict[str, Dict[int, Dict[str, float]]] = {
        "width_sliced_joint_kd": eval_stage2_model(
            ws_s2_model, splits["test"], vocab, budget_ladder, t_acc, width_sliced=True
        ),
        "conventional_joint_kd": eval_stage2_model(
            conv_s2_model, splits["test"], vocab, budget_ladder, t_acc, width_sliced=False
        ),
        "nested_moe_stage2": eval_stage2_model(
            nested_s2_model, splits["test"], vocab, budget_ladder, t_acc, width_sliced=False
        ),
    }
    stage2_sec = time.perf_counter() - t_s2

    print(f"\n--- Stage 2 (Lightweight Recovery, {s2_steps} steps) [{stage2_sec:.2f}s] ---")
    print(f"{'Method':<28} | {'M16 (EM/Cl)':>13} | {'M12 (EM/Cl)':>13} | {'M8 (EM/Cl)':>13} | {'M4 (EM/Cl)':>13}")
    for name, res in stage2_results.items():
        cols = [
            f"{res[b]['exact_match']*100:5.1f}/{res[b]['closure_rate']*100:5.1f}%"
            for b in budget_ladder
        ]
        print(f"{name:<28} | {cols[0]:>13} | {cols[1]:>13} | {cols[2]:>13} | {cols[3]:>13}")

    print(
        f"[Verifier Protection] Conventional disruptions: {conv_stats.small_budget_disruptions}/{conv_stats.disruption_checks} "
        f"| Nested-MoE disruptions: {nested_stats.small_budget_disruptions}/{nested_stats.disruption_checks} "
        f"| Mask activation rate: {nested_stats.mask_activation_rate*100:.1f}%"
    )

    # 4. Prefix Checkpoint Export Audit
    runs_dir = Path(__file__).resolve().parent / "runs"
    export_audit = export_and_audit_prefixes(
        nested_s2_model, splits["test"], vocab, runs_dir, budget_ladder=budget_ladder
    )
    total_sec = time.perf_counter() - t0_all

    print(
        f"\n[Export Audit] 1 shared={export_audit['shared_kb']} KB vs 4 separate={export_audit['four_separate_kb']} KB "
        f"(saved {export_audit['storage_saved_pct']}%) | max_abs_logit_diff={export_audit['max_abs_logit_diff_overall']} "
        f"| bit_exact={export_audit['all_bit_exact']}"
    )
    print(f"Total runtime: {total_sec:.2f}s")

    # Serialize Stage 1 Gram diagnostics for visualizer
    gram_diag = []
    for d in nested_s1_res.diagnostics:
        gram_diag.append({
            "layer": d.layer,
            "order_pi": d.order_pi,
            "deletion_sequence": d.deletion_sequence,
            "negative_offdiag_pairs": d.negative_offdiag_pairs,
            "fallback_steps": d.fallback_steps,
            "retention_by_budget": {str(k): v for k, v in d.retention_by_budget.items()},
            "gram_matrix": np.round(d.gram_initial, 4).tolist(),
        })

    report = {
        "meta": {
            "date": "2026-12-23",
            "paper": "Nested-MoE: Learning a Model Family Across Memory Budgets from One Pretrained MoE (arXiv:2612.37744v1)",
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "runtime_seconds": {
                "pretrain": round(pretrain_sec, 2),
                "stage1": round(stage1_sec, 2),
                "stage2": round(stage2_sec, 2),
                "total": round(total_sec, 2),
            },
        },
        "config": {
            "vocab_size": cfg.vocab_size,
            "d_model": cfg.d_model,
            "n_heads": cfg.n_heads,
            "n_layers": cfg.n_layers,
            "n_experts": cfg.n_experts,
            "top_k": cfg.top_k,
            "d_ff": cfg.d_ff,
            "budget_ladder": list(budget_ladder),
            "splits": {k: len(v) for k, v in splits.items()},
        },
        "teacher": {
            "pretrain": pretrain_info,
            "test_eval": teacher_eval,
            "offline_cache_verified_rate": round(teacher_cache.teacher_verified_rate, 4),
        },
        "stage1": {
            name: {str(b): metrics for b, metrics in res.items()}
            for name, res in stage1_results.items()
        },
        "stage1_diagnostics": gram_diag,
        "stage2": {
            name: {str(b): metrics for b, metrics in res.items()}
            for name, res in stage2_results.items()
        },
        "stage2_protection_stats": {
            "conventional_joint_kd": {
                "steps": conv_stats.steps,
                "first_loss": round(conv_stats.first_loss, 4),
                "final_loss": round(conv_stats.final_loss, 4),
                "mask_activation_rate": round(conv_stats.mask_activation_rate, 4),
                "small_budget_disruptions": conv_stats.small_budget_disruptions,
                "disruption_checks": conv_stats.disruption_checks,
            },
            "nested_moe_stage2": {
                "steps": nested_stats.steps,
                "first_loss": round(nested_stats.first_loss, 4),
                "final_loss": round(nested_stats.final_loss, 4),
                "mask_activation_rate": round(nested_stats.mask_activation_rate, 4),
                "small_budget_disruptions": nested_stats.small_budget_disruptions,
                "disruption_checks": nested_stats.disruption_checks,
            },
        },
        "export_audit": export_audit,
    }

    report_path = runs_dir / "latest_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()

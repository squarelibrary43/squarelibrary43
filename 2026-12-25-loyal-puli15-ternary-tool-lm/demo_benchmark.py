#!/usr/bin/env python3
"""End-to-end local recreation of Loyal Puli 1.5 (2026-12-24):
Ternary (-1, 0, +1) weight compression with STE QAT + Teacher KL distillation,
2-bit (8x) and 5-trit/byte (10x) bit-packing, multiplication-free inference, and Q8 KV cache.
"""

from __future__ import annotations

import json
import os
import time
import numpy as np

from mini_puli.data import build_datasets
from mini_puli.model import MiniPuliLM, ModelConfig
from mini_puli.train import evaluate_model, train_model


def main() -> None:
    t_total = time.perf_counter()
    os.makedirs("runs", exist_ok=True)

    train_data, test_data = build_datasets(seed=20261225)
    cfg = ModelConfig(d_model=64, n_heads=4, n_layers=3, d_ff=192, max_seq_len=40)
    teacher = MiniPuliLM(cfg, seed=42)
    param_info = teacher.parameter_breakdown()

    print("=== Mini-Puli-1.5 Local Ternary Compression Benchmark ===")
    print(
        f"Dataset: {len(train_data)} train / {len(test_data)} unseen test "
        f"(TOOL + RULE + REASON) | Params: {param_info['total_params']:,} "
        f"({param_info['ternary_share_pct']}% ternary-eligible linear weights)"
    )

    # 1. Pretrain FP32/FP16 Teacher (analogous to Muse Glimmer 1.5 30B @ 16-bit)
    print("\n[1/5] Pretraining FP16 Teacher baseline...")
    teacher_train = train_model(
        teacher, train_data, steps=540, batch_size=48, lr=5.0e-3, quant_mode="fp32", seed=101
    )
    fp16_eval = evaluate_model(teacher, test_data, quant_mode="fp16")
    fp16_bytes = teacher.export_fp16("runs/teacher_fp16.bin")
    print(
        f"  Teacher done in {teacher_train['elapsed_sec']}s | loss {teacher_train['initial_loss']} -> {teacher_train['final_loss']} "
        f"| Exact={fp16_eval['overall']['exact_pct']}% Tool={fp16_eval['overall']['tool_pct']}% "
        f"| Size={fp16_bytes / 1024:.1f} KB"
    )

    # 2. Naive Post-Training Ternary (PTQ) - shows why naive ternary collapses without QAT+distillation
    print("\n[2/5] Evaluating Naive PTQ Ternary (no QAT / no distillation)...")
    ptq_tern_eval = evaluate_model(teacher, test_data, quant_mode="ternary")
    print(
        f"  Naive PTQ Ternary | Exact={ptq_tern_eval['overall']['exact_pct']}% "
        f"Tool={ptq_tern_eval['overall']['tool_pct']}% Format={ptq_tern_eval['overall']['format_pct']}%"
    )

    # 3. Plain PTQ INT4 (Q4) baseline - answers 'how does ternary compare to plain Q4?'
    print("\n[3/5] Evaluating Plain PTQ INT4 (Q4, group_size=16) baseline...")
    ptq_q4_eval = evaluate_model(teacher, test_data, quant_mode="int4")
    q4_bytes = teacher.export_q4("runs/baseline_q4.bin", group_size=16)
    print(
        f"  Plain PTQ Q4      | Exact={ptq_q4_eval['overall']['exact_pct']}% "
        f"Tool={ptq_q4_eval['overall']['tool_pct']}% | Size={q4_bytes / 1024:.1f} KB "
        f"({fp16_bytes / q4_bytes:.2f}x smaller than FP16)"
    )

    # 4. Mini-Puli-1.5: STE Ternary QAT + Teacher Forward-KL Distillation
    print("\n[4/5] Running Mini-Puli-1.5 Ternary QAT (STE) + Teacher KL Distillation...")
    student = teacher.clone()
    qat_train = train_model(
        student,
        train_data,
        steps=340,
        batch_size=48,
        lr=2.5e-3,
        quant_mode="ternary",
        teacher=teacher,
        kl_alpha=0.5,
        seed=202,
    )
    puli_2bit_bytes = student.export_ternary("runs/mini_puli_2bit.puli2b", packing="2bit")
    puli_5trit_bytes = student.export_ternary("runs/mini_puli_5trit.puli5t", packing="5trit")

    # Reload from disk and run multiplication-free add/sub ternary inference
    loaded_2bit = MiniPuliLM.load_ternary("runs/mini_puli_2bit.puli2b")
    loaded_5trit = MiniPuliLM.load_ternary("runs/mini_puli_5trit.puli5t")

    puli_eval = evaluate_model(loaded_2bit, test_data, quant_mode="ternary", q8_kv=False, use_addsub=True)
    puli_q8kv_eval = evaluate_model(loaded_2bit, test_data, quant_mode="ternary", q8_kv=True, use_addsub=True)
    print(
        f"  Mini-Puli-1.5 done in {qat_train['elapsed_sec']}s | loss {qat_train['initial_loss']} -> {qat_train['final_loss']}"
    )
    print(
        f"  Mini-Puli-1.5 (add/sub)       | Exact={puli_eval['overall']['exact_pct']}% "
        f"Tool={puli_eval['overall']['tool_pct']}% | 2-bit={puli_2bit_bytes / 1024:.1f} KB ({fp16_bytes / puli_2bit_bytes:.2f}x) "
        f"| 5-trit={puli_5trit_bytes / 1024:.1f} KB ({fp16_bytes / puli_5trit_bytes:.2f}x)"
    )
    print(
        f"  Mini-Puli-1.5 (+ Q8 KV Cache) | Exact={puli_q8kv_eval['overall']['exact_pct']}% "
        f"Tool={puli_q8kv_eval['overall']['tool_pct']}%"
    )

    # 5. Bit-exactness audit: 2-bit vs 5-trit & add/sub vs float matmul
    print("\n[5/5] Auditing bit-exactness of packed checkpoints & multiplication-free add/sub inference...")
    sample_inp = np.array([ex.encode_prompt() for ex in test_data[:12] if len(ex.encode_prompt()) == len(test_data[0].encode_prompt())], dtype=np.int64)
    logits_float, _ = loaded_2bit.forward(sample_inp, quant_mode="ternary", use_addsub=False)
    logits_addsub, _ = loaded_2bit.forward(sample_inp, quant_mode="ternary", use_addsub=True)
    logits_5trit, _ = loaded_5trit.forward(sample_inp, quant_mode="ternary", use_addsub=True)
    diff_addsub = float(np.max(np.abs(logits_float - logits_addsub)))
    diff_5trit = float(np.max(np.abs(logits_addsub - logits_5trit)))
    sparsity = student.sparsity_report()

    # Theoretical linear-only compression ratios
    lin_fp16_bytes = param_info["ternary_linear_params"] * 2
    lin_2bit_bytes = (param_info["ternary_linear_params"] + 3) // 4
    lin_5trit_bytes = (param_info["ternary_linear_params"] + 4) // 5

    def kept_pct(val: float, ref: float) -> float:
        return round(100.0 * val / max(ref, 1e-6), 1)

    total_sec = round(time.perf_counter() - t_total, 2)
    report = {
        "date": "2026-12-25",
        "total_elapsed_sec": total_sec,
        "config": cfg.__dict__,
        "parameters": param_info,
        "training": {
            "teacher_fp32": teacher_train,
            "puli_qat_kl": qat_train,
        },
        "artifacts": {
            "fp16_bytes": fp16_bytes,
            "q4_bytes": q4_bytes,
            "puli_2bit_bytes": puli_2bit_bytes,
            "puli_5trit_bytes": puli_5trit_bytes,
            "total_ratio_q4": round(fp16_bytes / q4_bytes, 2),
            "total_ratio_2bit": round(fp16_bytes / puli_2bit_bytes, 2),
            "total_ratio_5trit": round(fp16_bytes / puli_5trit_bytes, 2),
            "linear_only_ratio_2bit": round(lin_fp16_bytes / lin_2bit_bytes, 2),
            "linear_only_ratio_5trit": round(lin_fp16_bytes / lin_5trit_bytes, 2),
        },
        "audit": {
            "max_abs_diff_addsub_vs_float": diff_addsub,
            "max_abs_diff_5trit_vs_2bit": diff_5trit,
            "sparsity_overall": sparsity["overall"],
            "sparsity_per_tensor": sparsity["per_tensor"],
        },
        "results": {
            "fp16_teacher": fp16_eval,
            "ptq_naive_ternary": ptq_tern_eval,
            "ptq_plain_q4": ptq_q4_eval,
            "mini_puli_ternary": puli_eval,
            "mini_puli_ternary_q8kv": puli_q8kv_eval,
        },
        "retention_vs_fp16": {
            "exact_pct_kept": kept_pct(puli_eval["overall"]["exact_pct"], fp16_eval["overall"]["exact_pct"]),
            "tool_pct_kept": kept_pct(puli_eval["overall"]["tool_pct"], fp16_eval["overall"]["tool_pct"]),
            "by_task_exact_kept": {
                t: kept_pct(puli_eval["by_task"][t]["exact_pct"], fp16_eval["by_task"][t]["exact_pct"])
                for t in ("TOOL", "RULE", "REASON")
            },
            "by_task_tool_kept": {
                t: kept_pct(puli_eval["by_task"][t]["tool_pct"], fp16_eval["by_task"][t]["tool_pct"])
                for t in ("TOOL", "RULE", "REASON")
            },
        },
    }

    with open("runs/latest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== Summary Table ===")
    print(f"{'Model Variant':<28} | {'Size (KB)':>9} | {'Ratio':>6} | {'Exact%':>6} | {'Tool%':>6} | {'TOOL':>6} | {'RULE':>6} | {'REASON':>6}")
    print("-" * 92)
    rows = [
        ("FP16 Teacher (16-bit)", fp16_bytes, 1.0, fp16_eval),
        ("Plain PTQ Q4 (4-bit)", q4_bytes, fp16_bytes / q4_bytes, ptq_q4_eval),
        ("Naive PTQ Ternary (no QAT)", puli_2bit_bytes, fp16_bytes / puli_2bit_bytes, ptq_tern_eval),
        ("Mini-Puli-1.5 (2-bit add/sub)", puli_2bit_bytes, fp16_bytes / puli_2bit_bytes, puli_eval),
        ("Mini-Puli-1.5 (+ Q8 KV)", puli_2bit_bytes, fp16_bytes / puli_2bit_bytes, puli_q8kv_eval),
    ]
    for label, sz, ratio, ev in rows:
        print(
            f"{label:<28} | {sz / 1024:>9.1f} | {ratio:>5.2f}x | "
            f"{ev['overall']['exact_pct']:>5.1f}% | {ev['overall']['tool_pct']:>5.1f}% | "
            f"{ev['by_task']['TOOL']['exact_pct']:>5.1f}% | "
            f"{ev['by_task']['RULE']['exact_pct']:>5.1f}% | "
            f"{ev['by_task']['REASON']['exact_pct']:>5.1f}%"
        )
    print(
        f"\nAudit: max|addsub - float| = {diff_addsub:.2e}, max|5trit - 2bit| = {diff_5trit:.2e} | "
        f"Sparsity (-1/0/+1) = {sparsity['overall']['neg_frac']*100:.1f}% / "
        f"{sparsity['overall']['zero_frac']*100:.1f}% / {sparsity['overall']['pos_frac']*100:.1f}%"
    )
    print(f"Total runtime: {total_sec}s | Saved runs/latest_report.json")


if __name__ == "__main__":
    main()

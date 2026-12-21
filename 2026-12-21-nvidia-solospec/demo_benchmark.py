#!/usr/bin/env python3
"""Run Mini-SoloSpec benchmark comparing AR baseline vs SoloSpec ablations.

Completely free, zero API keys, zero external dependencies (Python 3 stdlib only).
Writes detailed trace to runs/latest_trace.json for visualizer.html.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from mini_solospec import (
    EVAL_PROMPTS,
    LoRAAdapter,
    SimpleTokenizer,
    build_pretrained_base,
    decode_ar,
    decode_solospec,
    train_solospec_lora,
)


def main() -> None:
    tok = SimpleTokenizer()
    base = build_pretrained_base(tok)
    base_params = base.param_count()

    # 1) Untrained LoRA
    lora_untrained = LoRAAdapter(d_model=base.d_model, vocab_size=tok.vocab_size, rank=6, seed=42)
    lora_params = lora_untrained.param_count()
    param_ratio_pct = 100.0 * lora_params / max(1, base_params)

    # 2) CE-only trained LoRA
    lora_ce = LoRAAdapter(d_model=base.d_model, vocab_size=tok.vocab_size, rank=6, seed=42)
    metrics_ce = train_solospec_lora(base, tok, lora_ce, block_size=4, epochs=24, lr=0.18, objective="ce_only")

    # 3) Expected-Length + CE trained LoRA (SoloSpec objective)
    lora_el = LoRAAdapter(d_model=base.d_model, vocab_size=tok.vocab_size, rank=6, seed=42)
    metrics_el = train_solospec_lora(
        base, tok, lora_el, block_size=4, epochs=24, lr=0.18, objective="expected_length_ce"
    )

    configs = [
        ("AR Baseline (1 tok/pass)", "ar", None, {}),
        ("SoloSpec (Untrained LoRA)", "ss", lora_untrained, {"block_size": 4}),
        ("SoloSpec (CE-only LoRA)", "ss", lora_ce, {"block_size": 4}),
        ("SoloSpec (ExpLen LoRA)", "ss", lora_el, {"block_size": 4}),
        ("SoloSpec + PredCarry + LiteTree", "ss", lora_el, {"block_size": 4, "use_prediction_carry": True, "use_litetree": True}),
        ("SoloSpec + Lossy INT4 Draft", "ss", lora_el, {"block_size": 4, "use_prediction_carry": True, "use_litetree": True, "lossy_draft": True}),
        ("SoloSpec One-Pass (Full)", "ss", lora_el, {"block_size": 4, "use_prediction_carry": True, "use_litetree": True, "one_pass": True}),
    ]

    # Collect AR reference outputs first
    ar_refs = [decode_ar(base, tok, p, max_new_tokens=n, temperature=0.0) for p, n in EVAL_PROMPTS]
    ar_total_passes = sum(r.forward_passes for r in ar_refs)
    ar_total_tokens = sum(r.tokens_generated for r in ar_refs)

    summary_rows = []
    detailed_traces = {}

    print("=" * 92)
    print("Mini-SoloSpec Benchmark (arXiv:2612.23239) — Zero API Key / Pure Python 3 Stdlib")
    print("=" * 92)
    print(f"Frozen AR base params : {base_params:,} (checksum: {base.weight_checksum()})")
    print(f"Self-draft LoRA params: {lora_params:,} ({param_ratio_pct:.2f}% of base — ~{base_params / lora_params:.1f}x smaller than external drafter)")
    print(f"Training (CE-only)    : E[L] {metrics_ce.initial_expected_len:.2f} -> {metrics_ce.final_expected_len:.2f} | loss {metrics_ce.initial_loss:.2f} -> {metrics_ce.final_loss:.2f}")
    print(f"Training (ExpLen+CE)  : E[L] {metrics_el.initial_expected_len:.2f} -> {metrics_el.final_expected_len:.2f} | loss {metrics_el.initial_loss:.2f} -> {metrics_el.final_loss:.2f}")
    print("-" * 92)
    print(f"{'Mode':<34} | {'Tok':>4} | {'Passes':>6} | {'Tok/Pass':>8} | {'Speedup':>7} | {'MeanAcc':>7} | {'ExactAR':>7}")
    print("-" * 92)

    for label, kind, adapter, kwargs in configs:
        results = []
        exact_matches = 0
        for idx, (prompt, max_new) in enumerate(EVAL_PROMPTS):
            if kind == "ar":
                res = ar_refs[idx]
            else:
                res = decode_solospec(
                    base, tok, adapter, prompt, max_new_tokens=max_new, temperature=0.0, mode_name=label, **kwargs
                )
            if res.generated_ids == ar_refs[idx].generated_ids:
                exact_matches += 1
            results.append(res)

        tot_tok = sum(r.tokens_generated for r in results)
        tot_pass = sum(r.forward_passes for r in results)
        tok_per_pass = tot_tok / max(1, tot_pass)
        speedup = ar_total_passes / max(1, tot_pass)
        mean_acc = sum(r.mean_accepted_draft_tokens for r in results) / len(results)
        exact_str = f"{exact_matches}/{len(EVAL_PROMPTS)}"

        print(f"{label:<34} | {tot_tok:>4} | {tot_pass:>6} | {tok_per_pass:>8.2f} | {speedup:>6.2f}x | {mean_acc:>7.2f} | {exact_str:>7}")

        summary_rows.append(
            {
                "mode": label,
                "total_tokens": tot_tok,
                "total_forward_passes": tot_pass,
                "tokens_per_pass": round(tok_per_pass, 3),
                "pass_speedup_vs_ar": round(speedup, 3),
                "mean_accepted_draft_tokens": round(mean_acc, 3),
                "exact_ar_match": exact_str,
                "all_exact": exact_matches == len(EVAL_PROMPTS),
            }
        )
        detailed_traces[label] = [dataclasses.asdict(r) for r in results]

    print("=" * 92)
    out_path = Path(__file__).parent / "runs" / "latest_trace.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "project": "Mini-SoloSpec",
        "source_paper": "https://arxiv.org/abs/2612.23239",
        "source_page": "https://nvlabs.github.io/SoloSpec/",
        "base_params": base_params,
        "lora_params": lora_params,
        "param_overhead_pct": round(param_ratio_pct, 2),
        "param_reduction_factor": round(base_params / max(1, lora_params), 1),
        "base_checksum": base.weight_checksum(),
        "train_metrics": {
            "ce_only": dataclasses.asdict(metrics_ce),
            "expected_length_ce": dataclasses.asdict(metrics_el),
        },
        "summary": summary_rows,
        "traces": detailed_traces,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved trace to: {out_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Benchmark all four decoding modes on held-out prompts."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import argparse
import json
import platform
import statistics
from datetime import datetime, timedelta, timezone

import mini_llada3  # noqa: F401 -- configure numerical threads before importing NumPy
import numpy as np
import PIL

from mini_llada3.data import GEN_LEN, decode, load_dataset
from mini_llada3.decode import MODES, generate
from mini_llada3.render import render_card
from mini_llada3.train import DEFAULT_CKPT, load_or_train


def summarize(results, references, examples):
    n = len(results)
    tokens = sum(len(r.tokens) for r in results)
    passes = sum(r.backbone_passes for r in results)
    cycles = sum(r.cycles for r in results)
    mode = results[0].mode
    verified = mode in ("self_spec_base", "self_spec_full")
    accepted = sum(r.accepted_draft_tokens for r in results)
    proposed = sum(r.proposed_draft_tokens for r in results)
    return {
        "generated_tokens": tokens,
        "backbone_passes": passes,
        "draft_passes": sum(r.draft_passes for r in results),
        "verify_passes": sum(r.verify_passes for r in results),
        "cycles": cycles,
        "tokens_per_backbone_pass": tokens / max(1, passes),
        "tokens_per_verify_cycle": tokens / max(1, cycles) if verified else None,
        "accepted_draft_tokens": accepted,
        "mean_accepted_tokens_per_cycle": accepted / max(1, cycles) if verified else 0.0,
        "draft_acceptance_rate": accepted / proposed if verified and proposed else None,
        "wall_clock_ms": sum(r.wall_clock_ms for r in results),
        "exact_ar_match_rate": sum(r.tokens == ref.tokens for r, ref in zip(results, references)) / n,
        "gold_exact_match_rate": sum(r.tokens == list(e.target) for r, e in zip(results, examples)) / n,
        "gold_token_accuracy": (
            sum(sum(a == b for a, b in zip(r.tokens, e.target)) for r, e in zip(results, examples))
            / max(1, tokens)
        ),
        "correction_changes": sum(r.correction_changes for r in results),
    }


def run_set(model, examples, mode, length, block_size, **kwargs):
    return [generate(model, e.prompt, mode=mode, max_new_tokens=length,
                     block_size=block_size, **kwargs) for e in examples]


def format_table(report):
    header = (
        f"{'Mode':<24} {'Exact AR':>9} {'Tok/Pass':>9} {'Tok/Verify':>11} "
        f"{'Accept/Cyc':>11} {'Passes':>8} {'Time(ms)':>10} {'Speedup':>9}"
    )
    lines = [header, "-" * len(header)]

    def add(name, r):
        tv = "-" if r["tokens_per_verify_cycle"] is None else f"{r['tokens_per_verify_cycle']:.3f}"
        ac = "-" if r["tokens_per_verify_cycle"] is None else f"{r['mean_accepted_tokens_per_cycle']:.3f}"
        sp = "-" if r.get("wall_clock_speedup") is None else f"{r['wall_clock_speedup']:.2f}x"
        tm = "-" if r.get("wall_clock_ms") is None else f"{r['wall_clock_ms']:.1f}"
        lines.append(
            f"{name:<24} {100*r['exact_ar_match_rate']:>8.1f}% "
            f"{r['tokens_per_backbone_pass']:>9.3f} {tv:>11} {ac:>11} "
            f"{r['backbone_passes']:>8d} {tm:>10} {sp:>9}"
        )

    for mode in MODES:
        add(mode, report["modes"][mode])
    if report.get("ablations"):
        lines.append("-" * len(header))
        for name, r in report["ablations"].items():
            add(name, r)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true", help="retrain before benchmarking")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    ap.add_argument("--num-prompts", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=GEN_LEN)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=3, help="timing repetitions; median is reported")
    args = ap.parse_args()

    if args.max_new_tokens < 1 or args.max_new_tokens > GEN_LEN:
        ap.error(f"--max-new-tokens must be between 1 and {GEN_LEN}")
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")
    _, test = load_dataset()
    if not 1 <= args.num_prompts <= len(test):
        ap.error(f"--num-prompts must be between 1 and {len(test)}")
    examples = test[:args.num_prompts]

    model = load_or_train(args.checkpoint, retrain=args.train, verbose=True)
    before = model.fingerprint()

    # Warm up each mode on one prompt.
    for mode in MODES:
        generate(model, examples[0].prompt, mode, max_new_tokens=args.max_new_tokens,
                 block_size=args.block_size)

    runs = {mode: [] for mode in MODES}
    for rep in range(args.repeats):
        order = MODES if rep % 2 == 0 else tuple(reversed(MODES))
        for mode in order:
            runs[mode].append(run_set(model, examples, mode, args.max_new_tokens, args.block_size))

    refs = runs["standard_ar"][0]
    modes = {}
    for mode in MODES:
        summary = summarize(runs[mode][0], refs, examples)
        timings = [sum(r.wall_clock_ms for r in run) for run in runs[mode]]
        summary["wall_clock_ms"] = statistics.median(timings)
        summary["wall_clock_runs_ms"] = timings
        # Every repetition must remain deterministic.
        for run in runs[mode][1:]:
            if [r.tokens for r in run] != [r.tokens for r in runs[mode][0]]:
                raise RuntimeError(f"nondeterministic output in {mode}")
        modes[mode] = summary
    for mode in MODES:
        modes[mode]["wall_clock_speedup"] = (
            modes["standard_ar"]["wall_clock_ms"] / max(modes[mode]["wall_clock_ms"], 1e-9)
        )

    ablation_runs = run_set(
        model, examples, "self_spec_full", args.max_new_tokens, args.block_size,
        use_soldiff=False, use_correction=True,
    )
    ablation = summarize(ablation_runs, refs, examples)
    ablation["wall_clock_speedup"] = (
        modes["standard_ar"]["wall_clock_ms"] / max(ablation["wall_clock_ms"], 1e-9)
    )

    after = model.fingerprint()
    base, full = modes["self_spec_base"], modes["self_spec_full"]
    checks = {
        "same_weights": before == after,
        "self_spec_base_exact": base["exact_ar_match_rate"] == 1.0,
        "self_spec_full_exact": full["exact_ar_match_rate"] == 1.0,
        "naive_diffusion_drift": modes["naive_block_diffusion"]["exact_ar_match_rate"] < 1.0,
        "full_over_2_tokens_per_pass": full["tokens_per_backbone_pass"] > 2.0,
        "full_higher_acceptance": full["mean_accepted_tokens_per_cycle"] > base["mean_accepted_tokens_per_cycle"],
        "full_fewer_passes": full["backbone_passes"] < base["backbone_passes"],
    }
    now = datetime.now(timezone(timedelta(hours=8)))
    report = {
        "timestamp": now.isoformat(timespec="seconds"),
        "environment": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pillow": PIL.__version__, "device": "CPU",
        },
        "checkpoint_sha256": before,
        "parameters": model.num_params(),
        "test_prompts": len(examples),
        "max_new_tokens": args.max_new_tokens,
        "block_size": args.block_size,
        "timing_repeats": args.repeats,
        "training": {
            k: model.metadata.get(k)
            for k in ("seed", "steps", "refine_steps", "batch_size", "train_seconds", "train_size")
        },
        "modes": modes,
        "ablations": {"full_without_soldiff": ablation},
        "checks": checks,
        "examples": [
            {
                "prompt": e.prompt_text,
                "gold": e.target_text,
                **{mode: decode(runs[mode][0][i].tokens) for mode in MODES},
            }
            for i, e in enumerate(examples)
        ],
    }

    print()
    print(format_table(report))
    print()
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "benchmark_results.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    card = render_card(report, args.output_dir / "benchmark_card.png")
    print(f"\nwrote {json_path}\nwrote {card}")

    default_eval = (
        args.num_prompts == len(test) and args.max_new_tokens == GEN_LEN and args.block_size == 8
    )
    required = checks if default_eval else {
        k: checks[k] for k in ("same_weights", "self_spec_base_exact", "self_spec_full_exact")
    }
    return 0 if all(required.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

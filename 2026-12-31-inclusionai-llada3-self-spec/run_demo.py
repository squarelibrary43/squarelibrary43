#!/usr/bin/env python3
"""Interactive-free CLI demo showing a step-by-step Self-Spec trace."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import mini_llada3  # noqa: F401 -- configure numerical threads before importing NumPy

from mini_llada3.data import BOS, GEN_LEN, STOI, TOKENS, decode, encode, load_dataset
from mini_llada3.decode import MODES, generate
from mini_llada3.train import DEFAULT_CKPT, load_or_train, train_model


def tok(i):
    return TOKENS[int(i)]


def print_trace(result):
    print(f"\n=== {result.mode} trace ===")
    for c in result.trace:
        print(f"\nCycle {c['cycle']} | absolute position {c['position']}")
        if c.get("tail"):
            print(f"  Last token: single AR pass -> {decode(c['committed'])}")
            continue
        if result.mode == "standard_ar":
            print(f"  AR token: {decode(c['committed'])}")
            continue

        print(f"  Initial BD draft : {decode(c['initial_draft'])}")
        if "scores" in c:
            print("  SOLDIFF scores   : " + " ".join(f"{v:.2f}" for v in c["scores"]))
            print("  Reveal order     : " + " -> ".join(f"{i}({tok(c['before_correction'][i])})" for i in c["reveal_order"]))
            print("  SOLDIFF anchors  : " + ", ".join(f"{i}={tok(c['before_correction'][i])}" for i in c["anchors"]))
            if c.get("second_diffusion_pass"):
                print(f"  Second BD draft  : {decode(c['before_correction'])}")
            if c["fixes"]:
                changes = ", ".join(
                    f"{i}: {tok(c['before_correction'][i])} -> {tok(c['corrected'][i])}"
                    for i in c["fixes"]
                )
            else:
                changes = "none"
            print(f"  Correction fixes : {changes}")
            print(f"  Corrected draft  : {decode(c['corrected'])}")

        if result.mode == "naive_block_diffusion":
            print(f"  Committed        : {decode(c['committed'])} (no verification)")
            continue

        k = c["accepted"]
        draft = c["draft"]
        print(f"  AR predictions   : {decode(c['ar_predictions'])}")
        print(f"  Accepted prefix  : {k}/{len(draft)}" + (f" -> {decode(draft[:k])}" if k else ""))
        if c["bonus"] is not None:
            kind = "bonus" if k == len(draft) else "AR correction"
            print(f"  Next token       : {tok(c['bonus'])} ({kind})")
        print(f"  Committed        : {decode(c['committed'])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="store_true", help="train a fresh model and save the checkpoint")
    ap.add_argument("--steps", type=int, default=None, help="joint training steps (use with --train)")
    ap.add_argument("--seed", type=int, default=7, help="training seed")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--prompt-idx", type=int, default=None, help="index of a held-out prompt, 0..39")
    ap.add_argument("--prompt", type=str, default=None,
                    help='custom prompt, e.g. "calc 2 3 1" (<bos> is added automatically)')
    ap.add_argument("--mode", choices=MODES, default="self_spec_full")
    ap.add_argument("--max-new-tokens", type=int, default=GEN_LEN)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--adaptive-redraft", action="store_true",
                    help="enable optional extra diffusion round for low-confidence blocks")
    ap.add_argument("--compare", action="store_true", help="also run all four decoding modes")
    ap.add_argument("--save-trace", type=Path, default=None, help="write the trace to a JSON file")
    ap.add_argument("--quiet-train", action="store_true")
    args = ap.parse_args()

    _, test = load_dataset()
    if args.prompt is not None and args.prompt_idx is not None:
        ap.error("--prompt and --prompt-idx cannot be used together")
    if args.steps is not None and (not args.train or args.steps < 1):
        ap.error("--steps requires --train and must be positive")

    example = None
    if args.prompt is not None:
        words = args.prompt.split()
        if words and words[0] == "<bos>":
            words = words[1:]
        if len(words) != 4 or words[0] not in ("calc", "json", "code"):
            ap.error('prompt must have the form: "<calc|json|code> <a> <b> <c>"')
        if any(w not in [str(i) for i in range(8)] for w in words[1:3]) or words[3] not in list("0123") or len(words[3]) != 1:
            ap.error("a and b must be integers 0..7; c must be 0..3")
        prompt = [BOS] + encode(words)
    else:
        idx = 2 if args.prompt_idx is None else args.prompt_idx
        if not 0 <= idx < len(test):
            ap.error(f"--prompt-idx must be between 0 and {len(test)-1}")
        example = test[idx]
        prompt = list(example.prompt)
        print(f"Held-out prompt #{idx}")

    if args.train:
        kwargs = {} if args.steps is None else {"steps": args.steps}
        model = train_model(seed=args.seed, checkpoint=args.checkpoint,
                            verbose=not args.quiet_train, **kwargs)
    else:
        model = load_or_train(args.checkpoint, verbose=True)

    print(f"Prompt : {decode(prompt)}")
    if example is not None:
        print(f"Gold   : {example.target_text}")

    try:
        reference = generate(model, prompt, "standard_ar", max_new_tokens=args.max_new_tokens,
                             block_size=args.block_size, trace=args.mode == "standard_ar")
        if args.mode == "standard_ar":
            result = reference
        else:
            result = generate(model, prompt, args.mode, max_new_tokens=args.max_new_tokens,
                              block_size=args.block_size, trace=True,
                              adaptive_redraft=args.adaptive_redraft)
    except ValueError as e:
        ap.error(str(e))

    print_trace(result)
    print(f"\nOutput       : {decode(result.tokens)}")
    print(f"Standard AR  : {decode(reference.tokens)}")
    print(f"Exact AR match: {result.tokens == reference.tokens}")
    print(
        f"Backbone passes: {result.backbone_passes} "
        f"(draft={result.draft_passes}, verify={result.verify_passes})"
        if args.mode != "standard_ar" else f"Backbone passes: {result.backbone_passes}"
    )
    print(f"Tokens / backbone pass: {result.tokens_per_backbone_pass:.3f}")
    print(f"Wall clock: {result.wall_clock_ms:.2f} ms")

    if args.compare:
        print("\nMode                      Exact AR   Passes   Tok/Pass    Time(ms)")
        for mode in MODES:
            r = generate(model, prompt, mode, max_new_tokens=args.max_new_tokens,
                         block_size=args.block_size, adaptive_redraft=args.adaptive_redraft)
            print(f"{mode:<25} {str(r.tokens == reference.tokens):<10} "
                  f"{r.backbone_passes:>6} {r.tokens_per_backbone_pass:>10.3f} {r.wall_clock_ms:>11.2f}")

    if args.save_trace:
        args.save_trace.parent.mkdir(parents=True, exist_ok=True)
        args.save_trace.write_text(
            json.dumps({"prompt": decode(prompt), **result.to_dict()}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Saved trace: {args.save_trace}")

    if result.mode in ("self_spec_base", "self_spec_full") and result.tokens != reference.tokens:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

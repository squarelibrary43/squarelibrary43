"""End-to-end benchmark & trace generator for Mini-Loch-Ericht.

Reproduces key experiments from Vals AI's "A Language Model Built by Hand" (2026-12-21):
1. Weight Sparsity & Zero-Training Audit (pure NumPy float32, no PyTorch, no gradients)
2. Position-Free BOS Counting & IEEE-754 Float32 Wash-Out Erasure (+-2^124)
3. Exact Multi-Digit Arithmetic via Silent Tokens (100 random problems, 5 to 40 digits)
4. Novel-Word "Zorvantis" In-Context Bit Drop Test
5. Byte-Level Compression (bpb): Uniform vs Per-Chunk gzip vs Prior-Only vs Full Hand-Built Transformer
"""

from __future__ import annotations

import gzip
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

from mini_loch_ericht import (
    SIL_DONE_TOKEN,
    compile_mini_loch_ericht,
    decode_visible,
    encode_bytes,
    is_sil_digit_token,
)
from mini_loch_ericht.compiler import (
    C_POS_T,
    C_WASHOUT_PROTECTED,
    C_WASHOUT_SCRATCH,
)

WIKI_PASSAGE = (
    b"The northern highland town of Zorvantis sits beside the Zorvantis River, "
    b"where the stone bridges of Zorvantis connect the old market to the river valley. "
    b"In 1894, historians recorded that the stone bridges of Zorvantis carried wool and timber "
    b"across the Zorvantis River throughout the winter months. Today, travelers who visit "
    b"the stone bridges of Zorvantis often note that the old market of Zorvantis still follows "
    b"the same seasonal rhythm beside the Zorvantis River."
)

STRUCTURED_TEXT = (
    b"<page><title>Loch Ericht</title><text>Loch Ericht is a freshwater loch on the border "
    b"between Perthshire and Inverness-shire. Loch Ericht runs northeast to southwest, and "
    b"the waters of Loch Ericht flow into the River Ericht. On the border between Perthshire "
    b"and Inverness-shire, Loch Ericht remains one of the highest large freshwater lochs.</text></page>"
)

ZORVANTIS_PARA = (
    b"In the northern highlands lies Zorvantis, a quiet stone village known for its cedar bridges. "
    b"Travelers who visit Zorvantis in autumn often stay for weeks."
)


def gzip_bpb(data: bytes) -> float:
    return (len(gzip.compress(data, compresslevel=9)) * 8.0) / max(len(data), 1)


def main() -> None:
    t0 = time.perf_counter()
    model = compile_mini_loch_ericht(enable_induction=True)
    prior_only = compile_mini_loch_ericht(enable_induction=False)
    compile_ms = (time.perf_counter() - t0) * 1000.0

    summary = model.parameter_summary()
    print("=" * 72)
    print("Mini-Loch-Ericht: Zero-Training Hand-Compiled Byte-Level Transformer")
    print("=" * 72)
    print(f"Compile time: {compile_ms:.1f} ms (Pure NumPy float32, ZERO PyTorch, ZERO gradients)")
    print(
        f"Parameters  : {summary['total_params']:,} total | "
        f"{summary['nonzero_params']:,} non-zero | "
        f"{summary['sparsity_pct']:.2f}% zeros"
    )
    print(f"Architecture: {summary['num_layers']} layers, d_model={summary['d_model']}, {summary['total_heads']} attention heads, NO pos-emb, NO LayerNorm")

    # 1. BOS Position Counting & Float32 +-2^124 Wash-Out Check
    probe_tokens = encode_bytes("Loch Ericht zero-training transformer position probe " * 4)
    _, hiddens = model.forward(probe_tokens, return_hidden=True)
    pos_err = float(np.max(np.abs(hiddens[1][:, C_POS_T] - np.arange(len(probe_tokens)))))
    scratch_before = float(hiddens[3][1, C_WASHOUT_SCRATCH])
    scratch_after = float(hiddens[4][1, C_WASHOUT_SCRATCH])
    prot_before = float(hiddens[3][1, C_WASHOUT_PROTECTED])
    prot_after = float(hiddens[4][1, C_WASHOUT_PROTECTED])

    print("\n[1] Position-Free BOS Counting & IEEE-754 Float32 +-2^124 Wash-Out")
    print(f"  BOS position max abs error (T={len(probe_tokens)}): {pos_err:.6f}")
    print(f"  Wash-out scratch channel  : {scratch_before:.3f} -> {scratch_after:.3f} (erased via +-2^124)")
    print(f"  Wash-out protected channel: {prot_before:.3f} -> {prot_after:.3f} (intact)")

    # 2. Exact Multi-Digit Arithmetic via Silent Tokens (100 problems, 5 to 40 digits)
    rng = random.Random(20261222)
    arith_cases = [
        (58392, 47189),
        (99999999999999999999, 1),
        (123456789012345678901234567890, 987654321098765432109876543210),
        (int("9" * 40), int("9" * 40)),
    ]
    while len(arith_cases) < 100:
        da = rng.randint(5, 40)
        db = rng.randint(5, 40)
        a = rng.randint(10 ** (da - 1), 10 ** da - 1)
        b = rng.randint(10 ** (db - 1), 10 ** db - 1)
        arith_cases.append((a, b))

    t_arith = time.perf_counter()
    correct = 0
    total_silent = 0
    sample_traces: List[Dict[str, object]] = []
    for idx, (a, b) in enumerate(arith_cases):
        prompt = f"{a}+{b}="
        gen = model.generate_greedy(encode_bytes(prompt), max_new_tokens=160, stop_token=10)
        sil_toks = [t for t in gen if is_sil_digit_token(t) or t == SIL_DONE_TOKEN]
        vis = decode_visible(gen).strip()
        expected = str(a + b)
        ok = vis == expected
        if ok:
            correct += 1
        total_silent += len(sil_toks)
        if idx < 4:
            sample_traces.append(
                {
                    "prompt": prompt,
                    "expected": expected,
                    "predicted": vis,
                    "exact_match": ok,
                    "silent_token_count": len(sil_toks),
                    "digits_a": len(str(a)),
                    "digits_b": len(str(b)),
                }
            )
    arith_sec = time.perf_counter() - t_arith

    print(f"\n[2] Exact Multi-Digit Arithmetic via Silent Tokens (5-40 digits)")
    print(f"  Accuracy: {correct}/{len(arith_cases)} ({100.0 * correct / len(arith_cases):.1f}%) in {arith_sec:.2f}s | avg silent tokens: {total_silent / len(arith_cases):.1f}")
    for tr in sample_traces[:3]:
        print(f"  Sample: {tr['prompt']}{tr['predicted']} (silent={tr['silent_token_count']}, ok={tr['exact_match']})")

    # 3. Novel-Word "Zorvantis" Test
    zorv_bpb, zorv_bits = model.byte_bpb(ZORVANTIS_PARA)
    i1 = ZORVANTIS_PARA.index(b"Zorvantis")
    i2 = ZORVANTIS_PARA.index(b"Zorvantis", i1 + 1)
    bits_1st = float(sum(zorv_bits[i1 : i1 + 9]))
    bits_2nd = float(sum(zorv_bits[i2 : i2 + 9]))
    reduction_pct = 100.0 * (1.0 - bits_2nd / bits_1st)

    print(f"\n[3] Novel-Word 'Zorvantis' In-Context Compression Test (Fixed Weights)")
    print(f"  1st appearance of 'Zorvantis': {bits_1st:.2f} bits")
    print(f"  2nd appearance of 'Zorvantis': {bits_2nd:.2f} bits (-{reduction_pct:.1f}%)")

    # 4. Byte-Level Compression Benchmark (bpb, lower is better)
    rand_rng = np.random.default_rng(20261222)
    random_bytes = bytes(rand_rng.integers(0, 256, size=256, dtype=np.uint8).tolist())

    corpora = [
        ("Wikipedia-Style Passage (454 B)", WIKI_PASSAGE),
        ("Structured Wiki XML (341 B)", STRUCTURED_TEXT),
        ("Zorvantis Short Paragraph (154 B)", ZORVANTIS_PARA),
        ("Uniform Random Bytes (256 B)", random_bytes),
    ]
    bpb_rows = []
    print(f"\n[4] Byte-Level Compression Benchmark (bits per byte, lower = better)")
    print(f"  {'Dataset':<36} {'Uniform':>8} {'gzip-9':>8} {'PriorOnly':>10} {'FullModel':>10}")
    for name, data in corpora:
        gz = gzip_bpb(data)
        p_bpb, _ = prior_only.byte_bpb(data)
        f_bpb, _ = model.byte_bpb(data)
        bpb_rows.append(
            {
                "name": name,
                "bytes": len(data),
                "uniform_bpb": 8.0,
                "gzip_bpb": round(gz, 3),
                "prior_only_bpb": round(p_bpb, 3),
                "full_model_bpb": round(f_bpb, 3),
            }
        )
        print(f"  {name:<36} {8.000:>8.3f} {gz:>8.3f} {p_bpb:>10.3f} {f_bpb:>10.3f}")

    # Save structured JSON report for visualizer.html
    report = {
        "model": summary,
        "compile_ms": round(compile_ms, 2),
        "position_and_washout": {
            "sequence_len": len(probe_tokens),
            "max_pos_abs_error": pos_err,
            "scratch_before": scratch_before,
            "scratch_after": scratch_after,
            "protected_before": prot_before,
            "protected_after": prot_after,
        },
        "arithmetic": {
            "total": len(arith_cases),
            "correct": correct,
            "accuracy_pct": round(100.0 * correct / len(arith_cases), 2),
            "avg_silent_tokens": round(total_silent / len(arith_cases), 2),
            "elapsed_sec": round(arith_sec, 2),
            "samples": sample_traces,
        },
        "zorvantis": {
            "text": ZORVANTIS_PARA.decode("utf-8"),
            "first_start": i1,
            "second_start": i2,
            "first_bits": round(bits_1st, 2),
            "second_bits": round(bits_2nd, 2),
            "reduction_pct": round(reduction_pct, 1),
            "per_char_bits": [round(x, 3) for x in zorv_bits],
        },
        "compression_bpb": bpb_rows,
    }
    out_path = Path(__file__).parent / "runs" / "latest_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved report to {out_path}")


if __name__ == "__main__":
    main()

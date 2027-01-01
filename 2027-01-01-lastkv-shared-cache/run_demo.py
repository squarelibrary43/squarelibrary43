"""Quick interactive demo: runs streaming inference on a held-out sample comparing
Full-KV, Naive Zero-Shot Drop, LastKV Retrofit, and LastKV From Scratch.
"""

from __future__ import annotations

import json
import os
import numpy as np

from mini_lastkv.data import (
    ALL_QUERY_POS,
    ID_TO_TOKEN,
    VOCAB,
    build_dataset,
    decode_tokens,
)
from mini_lastkv.model import LastKVConfig, MiniLastKV
from mini_lastkv.cache_sim import streaming_forward


def main() -> None:
    root = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(root, "outputs")
    full_ckpt = os.path.join(out_dir, "full_kv_ckpt.npz")
    retro_ckpt = os.path.join(out_dir, "lastkv_retrofit_ckpt.npz")
    scratch_ckpt = os.path.join(out_dir, "lastkv_scratch_ckpt.npz")

    if not os.path.exists(scratch_ckpt):
        print("Checkpoints not found in outputs/. Run 'python3 benchmark.py' first.")
        return

    cfg = LastKVConfig(
        vocab_size=len(VOCAB),
        d_model=24,
        n_heads=4,
        n_layers=10,
        d_ff=48,
        chunk_size=8,
        max_seq_len=4096,
        seed=42,
    )
    ds = build_dataset(n_train=900, n_test=180, seed=42)
    sample = ds["test_tokens"][0:1]

    m_full = MiniLastKV(cfg); m_full.load(full_ckpt)
    m_retro = MiniLastKV(cfg); m_retro.load(retro_ckpt)
    m_scratch = MiniLastKV(cfg); m_scratch.load(scratch_ckpt)

    r_full = streaming_forward(m_full, sample, mode="full_kv")
    r_naive = streaming_forward(m_full, sample, mode="lastkv_no_blend")
    r_retro = streaming_forward(m_retro, sample, mode="lastkv")
    r_scratch = streaming_forward(m_scratch, sample, mode="lastkv")

    print("=== HELD-OUT SAMPLE SEQUENCE (8 chunks x 8 tokens = 64 tokens) ===")
    for c in range(8):
        print(f"  Chunk {c}: {decode_tokens(sample[0, c*8:(c+1)*8])}")

    labels = ["boundary(k6)", "retired(Q1)", "retired(k7)", "retired(Q2)", "2-hop(p0)", "2-hop(p1)"]
    trace = []
    print("\n=== QUERY PREDICTIONS ===")
    print(f"{'Query':<14} {'Gold':>5} {'Full-KV':>8} {'NaiveDrop':>10} {'Retrofit':>9} {'Scratch':>8}")
    for pos, lbl in zip(ALL_QUERY_POS, labels):
        gold = ID_TO_TOKEN[int(sample[0, pos + 1])]
        pf = ID_TO_TOKEN[int(np.argmax(r_full.logits[0, pos]))]
        pn = ID_TO_TOKEN[int(np.argmax(r_naive.logits[0, pos]))]
        pr = ID_TO_TOKEN[int(np.argmax(r_retro.logits[0, pos]))]
        ps = ID_TO_TOKEN[int(np.argmax(r_scratch.logits[0, pos]))]
        print(f"{lbl:<14} {gold:>5} {pf:>8} {pn:>10} {pr:>9} {ps:>8}")
        trace.append({"query": lbl, "gold": gold, "full_kv": pf, "naive_drop": pn, "retrofit": pr, "scratch": ps})

    print(f"\nPersistent KV entries @ T=64: Full-KV={r_full.persistent_kv_entries} vs LastKV={r_scratch.persistent_kv_entries} (-{(1 - r_scratch.persistent_kv_entries/r_full.persistent_kv_entries)*100:.1f}%)")
    with open(os.path.join(out_dir, "demo_trace.json"), "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)


if __name__ == "__main__":
    main()

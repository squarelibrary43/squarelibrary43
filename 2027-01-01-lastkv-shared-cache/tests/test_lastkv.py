"""Unit tests for Mini-LastKV:
1. Exact analytical gradient verification via central finite differences (including boundary gate_logits
   and deep-to-shallow cross-chunk recurrent gradients).
2. Numerical equivalence between chunked forward() and true incremental streaming_forward().
3. Exact persistent KV-cache entry count and memory formula verification: T + (L - 1) * C vs L * T.
"""

from __future__ import annotations

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mini_lastkv.data import VOCAB, build_dataset
from mini_lastkv.model import LastKVConfig, MiniLastKV
from mini_lastkv.train import compute_loss_and_dlogits
from mini_lastkv.cache_sim import streaming_forward


class TestMiniLastKV(unittest.TestCase):
    def test_gradient_check_all_modes(self):
        cfg = LastKVConfig(
            vocab_size=len(VOCAB),
            d_model=8,
            n_heads=2,
            n_layers=3,
            d_ff=12,
            chunk_size=4,
            max_seq_len=64,
            seed=11,
        )
        rng = np.random.default_rng(7)
        tokens = rng.integers(0, cfg.vocab_size, size=(2, 16), dtype=np.int64)
        # Note: use uniform loss on 16-token mini sequence for finite-diff check
        eps = 1e-6

        for mode in ("full_kv", "lastkv", "lastkv_no_blend"):
            model = MiniLastKV(cfg)
            # Perturb gate_logits away from 0 so alpha != 0.5
            model.params["gate_logits"] = rng.normal(0.0, 0.7, size=(cfg.n_layers, cfg.n_heads))

            logits, cache = model.forward(tokens, mode=mode, return_cache=True)
            # Simple smooth scalar loss over all logits
            target_w = rng.normal(0.0, 0.2, size=logits.shape)
            dlogits = target_w
            grads = model.backward(dlogits, cache)

            keys_to_check = ["tok_emb", "l0_wq", "l0_wk", "l0_wv", "l2_wk", "l2_wv", "l1_w1", "l1_ln1", "gate_logits"]
            for key in keys_to_check:
                param = model.params[key]
                grad = grads[key]
                # Sample up to 6 coordinates per tensor
                flat_indices = rng.choice(param.size, size=min(6, param.size), replace=False)
                for flat_idx in flat_indices:
                    idx = np.unravel_index(flat_idx, param.shape)
                    orig = param[idx]
                    param[idx] = orig + eps
                    l_plus = float(np.sum(model.forward(tokens, mode=mode) * target_w))
                    param[idx] = orig - eps
                    l_minus = float(np.sum(model.forward(tokens, mode=mode) * target_w))
                    param[idx] = orig
                    num_grad = (l_plus - l_minus) / (2.0 * eps)
                    ana_grad = float(grad[idx])
                    err = abs(num_grad - ana_grad) / max(1.0, abs(num_grad), abs(ana_grad))
                    self.assertLess(
                        err,
                        1e-6,
                        f"Grad mismatch in mode={mode} param={key}{idx}: num={num_grad:.8e}, ana={ana_grad:.8e}",
                    )

    def test_streaming_equivalence_and_memory(self):
        cfg = LastKVConfig(
            vocab_size=len(VOCAB),
            d_model=16,
            n_heads=4,
            n_layers=10,
            d_ff=32,
            chunk_size=8,
            max_seq_len=256,
            seed=3,
        )
        model = MiniLastKV(cfg)
        model.params["gate_logits"] = np.linspace(-1.0, 1.0, cfg.n_layers * cfg.n_heads).reshape(cfg.n_layers, cfg.n_heads)
        ds = build_dataset(n_train=4, n_test=2, seed=9)
        batch = ds["test_tokens"]  # (2, 64)

        for mode in ("full_kv", "lastkv", "lastkv_no_blend"):
            logits_chunked = model.forward(batch, mode=mode, return_cache=False)
            stream_res = streaming_forward(model, batch, mode=mode)
            max_diff = float(np.max(np.abs(logits_chunked - stream_res.logits)))
            self.assertLess(max_diff, 1e-11, f"Streaming mismatch for {mode}: {max_diff}")

        # Verify exact KV cache entries at T=64, L=10, C=8
        s_full = streaming_forward(model, batch[:1], mode="full_kv")
        s_last = streaming_forward(model, batch[:1], mode="lastkv")
        self.assertEqual(s_full.persistent_kv_entries, 10 * 64)
        self.assertEqual(s_last.persistent_kv_entries, 64 + 9 * 8)
        self.assertLess(s_last.bf16_bytes, s_full.bf16_bytes)

    def test_dataset_no_overlap(self):
        ds = build_dataset(n_train=50, n_test=20, seed=42)
        train_set = {tuple(row.tolist()) for row in ds["train_tokens"]}
        test_set = {tuple(row.tolist()) for row in ds["test_tokens"]}
        self.assertEqual(len(train_set.intersection(test_set)), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

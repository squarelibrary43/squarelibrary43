"""Unit tests for Mini-Puli-1.5 (zero PyTorch, pure Python + NumPy)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import numpy as np

from mini_puli.data import build_datasets
from mini_puli.model import MiniPuliLM, ModelConfig
from mini_puli.ternary import (
    absmean_ternary_quant,
    pack_2bit,
    pack_5trit,
    q8_kv_quant_dequant,
    ternary_linear_addsub,
    unpack_2bit,
    unpack_5trit,
)
from mini_puli.train import ce_and_kl_loss_grad, collate_batch, evaluate_model, train_model


class TestMiniPuli(unittest.TestCase):
    def test_zero_pytorch_dependency(self) -> None:
        self.assertNotIn("torch", sys.modules)

    def test_dataset_disjoint_and_balanced(self) -> None:
        train, test = build_datasets(seed=20261225)
        train_prompts = {tuple(e.prompt_tokens) for e in train}
        test_prompts = {tuple(e.prompt_tokens) for e in test}
        self.assertEqual(len(train_prompts & test_prompts), 0)
        self.assertEqual(len(test), 210)

    def test_2bit_and_5trit_lossless_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        for shape in [(13, 17), (64, 64), (192, 64), (7, 5)]:
            q = rng.integers(-1, 2, size=shape, dtype=np.int8)
            b2 = pack_2bit(q)
            u2 = unpack_2bit(b2, shape)
            np.testing.assert_array_equal(q, u2)

            b5 = pack_5trit(q)
            u5 = unpack_5trit(b5, shape)
            np.testing.assert_array_equal(q, u5)

            # 5-trit must be strictly smaller than or equal to 2-bit
            self.assertLessEqual(len(b5), len(b2))

    def test_multiplication_free_addsub_matches_float_matmul(self) -> None:
        rng = np.random.default_rng(99)
        w = rng.standard_normal((32, 48)).astype(np.float32)
        x = rng.standard_normal((4, 9, 48)).astype(np.float32)
        q, scale, w_hat = absmean_ternary_quant(w)
        y_float = x @ w_hat.T
        y_addsub = ternary_linear_addsub(x, q, scale)
        max_err = float(np.max(np.abs(y_float - y_addsub)))
        self.assertLess(max_err, 1e-5)

    def test_q8_kv_cache_accuracy_bound(self) -> None:
        rng = np.random.default_rng(11)
        t = rng.standard_normal((2, 16, 64)).astype(np.float32)
        t_hat = q8_kv_quant_dequant(t)
        rel_err = float(np.linalg.norm(t - t_hat) / np.linalg.norm(t))
        self.assertLess(rel_err, 0.015)

    def test_analytic_gradients_match_finite_difference(self) -> None:
        cfg = ModelConfig(d_model=16, n_heads=2, n_layers=1, d_ff=24, max_seq_len=16)
        model = MiniPuliLM(cfg, seed=5)
        train, _ = build_datasets(seed=1)
        inp, tgt, mask = collate_batch(train[:2])
        inp, tgt, mask = inp[:, :12], tgt[:, :12], mask[:, :12]
        mask[:, 4:10] = 1.0

        logits, cache = model.forward(inp, quant_mode="fp32", need_cache=True)
        _, dlogits = ce_and_kl_loss_grad(logits, tgt, mask)
        grads = model.backward(dlogits, cache)

        eps = 1e-3
        rng = np.random.default_rng(123)
        for name in ["tok_emb", "l0.ln1", "l0.wq", "l0.w_gate", "l0.w_down", "lm_head"]:
            arr = model.params[name]
            idx = tuple(int(rng.integers(0, s)) for s in arr.shape)
            orig = float(arr[idx])
            arr[idx] = orig + eps
            l_pos, _ = model.forward(inp, quant_mode="fp32", need_cache=False)
            loss_pos, _ = ce_and_kl_loss_grad(l_pos, tgt, mask)
            arr[idx] = orig - eps
            l_neg, _ = model.forward(inp, quant_mode="fp32", need_cache=False)
            loss_neg, _ = ce_and_kl_loss_grad(l_neg, tgt, mask)
            arr[idx] = orig
            num_g = (loss_pos - loss_neg) / (2.0 * eps)
            ana_g = float(grads[name][idx])
            self.assertAlmostEqual(num_g, ana_g, delta=2e-3, msg=f"Grad mismatch on {name}{idx}")

    def test_checkpoint_export_load_and_compression_ratio(self) -> None:
        cfg = ModelConfig(d_model=64, n_heads=4, n_layers=4, d_ff=192, max_seq_len=40)
        model = MiniPuliLM(cfg, seed=7)
        with tempfile.TemporaryDirectory() as td:
            p_fp16 = os.path.join(td, "m.fp16")
            p_2b = os.path.join(td, "m.puli2b")
            p_5t = os.path.join(td, "m.puli5t")
            sz16 = model.export_fp16(p_fp16)
            sz2 = model.export_ternary(p_2b, packing="2bit")
            sz5 = model.export_ternary(p_5t, packing="5trit")
            self.assertGreater(sz16 / sz2, 5.0)
            self.assertGreater(sz16 / sz5, 6.0)

            m2 = MiniPuliLM.load_ternary(p_2b)
            m5 = MiniPuliLM.load_ternary(p_5t)
            inp = np.array([[1, 10, 11, 12, 13]], dtype=np.int64)
            l2, _ = m2.forward(inp, quant_mode="ternary", use_addsub=True)
            l5, _ = m5.forward(inp, quant_mode="ternary", use_addsub=True)
            self.assertEqual(float(np.max(np.abs(l2 - l5))), 0.0)


if __name__ == "__main__":
    unittest.main()

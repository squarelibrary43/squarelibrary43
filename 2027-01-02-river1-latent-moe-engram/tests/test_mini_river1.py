"""Comprehensive unit tests for Mini-River-1 (finite-diff gradients, invariants, math)."""

import unittest
import numpy as np

from mini_river1.config import (
    MiniRiver1Config,
    river1_kv_cache_bytes_per_token,
    latent_moe_dispatch_savings,
)
from mini_river1.dsmhc import DSMHC, sinkhorn_knopp
from mini_river1.engram import EngramMemory
from mini_river1.latent_moe import LatentMoE
from mini_river1.attention import HybridAttention, clipped_ssmax_scale, apply_xsa
from mini_river1.model import MiniRiver1LM
from mini_river1.dataset import generate_batch


class TestMiniRiver1(unittest.TestCase):
    def test_sinkhorn_doubly_stochastic_and_gradient(self):
        rng = np.random.default_rng(7)
        mhc = DSMHC(n_streams=4, sinkhorn_steps=20, rng=rng)
        streams = rng.normal(0.0, 0.5, (2, 5, 4, 8))
        sub = rng.normal(0.0, 0.5, (2, 5, 8))
        w_loss = rng.normal(0.0, 1.0, (2, 5, 4, 8))

        P, _ = sinkhorn_knopp(mhc.log_H, steps=20)
        np.testing.assert_allclose(P.sum(axis=1), np.ones(4), atol=1e-7)
        np.testing.assert_allclose(P.sum(axis=0), np.ones(4), atol=1e-7)
        # Spectral norm of any doubly-stochastic matrix is <= 1
        svals = np.linalg.svd(P, compute_uv=False)
        self.assertLessEqual(svals[0], 1.0 + 1e-7)

        mhc.zero_grad()
        _ = mhc.read_stream(streams)
        out = mhc.mix_and_write(streams, sub)
        mhc.backward_mix_and_write(w_loss)
        ana = mhc.grads["log_H"].copy()

        eps = 1e-6
        num = np.zeros_like(ana)
        for i in range(4):
            for j in range(4):
                mhc.log_H[i, j] += eps
                _ = mhc.read_stream(streams)
                lp = float(np.sum(mhc.mix_and_write(streams, sub) * w_loss))
                mhc.log_H[i, j] -= 2 * eps
                _ = mhc.read_stream(streams)
                lm = float(np.sum(mhc.mix_and_write(streams, sub) * w_loss))
                mhc.log_H[i, j] += eps
                num[i, j] = (lp - lm) / (2 * eps)
        np.testing.assert_allclose(ana, num, atol=1e-5, rtol=1e-4)

    def test_engram_gradient_check(self):
        rng = np.random.default_rng(11)
        eng = EngramMemory(d_model=8, primes=(17, 29, 41), engram_dim=4, rng=rng)
        h = rng.normal(0.0, 0.5, (2, 6, 8))
        tokens = rng.integers(1, 30, size=(2, 6))
        w_loss = rng.normal(0.0, 1.0, (2, 6, 8))

        eng.zero_grad()
        _ = eng.forward(h, tokens)
        d_h = eng.backward(w_loss)
        ana_wkv = eng.grads["W_kv"].copy()
        ana_e3 = eng.grads["E3"].copy()

        eps = 1e-6
        # Check d_h
        num_h = np.zeros_like(h)
        for idx in [(0, 2, 3), (1, 5, 7)]:
            h[idx] += eps
            lp = float(np.sum(eng.forward(h, tokens) * w_loss))
            h[idx] -= 2 * eps
            lm = float(np.sum(eng.forward(h, tokens) * w_loss))
            h[idx] += eps
            num_h[idx] = (lp - lm) / (2 * eps)
            self.assertAlmostEqual(d_h[idx], num_h[idx], places=5)

        # Check W_kv
        for idx in [(0, 0), (5, 3)]:
            eng.W_kv[idx] += eps
            lp = float(np.sum(eng.forward(h, tokens) * w_loss))
            eng.W_kv[idx] -= 2 * eps
            lm = float(np.sum(eng.forward(h, tokens) * w_loss))
            eng.W_kv[idx] += eps
            self.assertAlmostEqual(ana_wkv[idx], (lp - lm) / (2 * eps), places=5)

        # Check sparse E3 table
        nonzero_rows = np.where(np.abs(ana_e3).sum(axis=1) > 1e-6)[0]
        self.assertGreater(len(nonzero_rows), 0)
        r = int(nonzero_rows[0])
        eng.E3[r, 1] += eps
        lp = float(np.sum(eng.forward(h, tokens) * w_loss))
        eng.E3[r, 1] -= 2 * eps
        lm = float(np.sum(eng.forward(h, tokens) * w_loss))
        eng.E3[r, 1] += eps
        self.assertAlmostEqual(ana_e3[r, 1], (lp - lm) / (2 * eps), places=5)

    def test_latent_moe_gradient_and_dispatch_halving(self):
        rng = np.random.default_rng(19)
        moe_lat = LatentMoE(d_model=16, d_latent=8, n_experts=6, top_k=2, d_expert_hidden=12, use_latent_moe=True, rng=rng)
        moe_full = LatentMoE(d_model=16, d_latent=8, n_experts=6, top_k=2, d_expert_hidden=12, use_latent_moe=False, rng=rng)
        self.assertEqual(moe_full.dispatch_bytes_per_token(), 2 * moe_lat.dispatch_bytes_per_token())

        x = rng.normal(0.0, 0.5, (2, 4, 16))
        w_loss = rng.normal(0.0, 1.0, (2, 4, 16))
        moe_lat.zero_grad()
        _ = moe_lat.forward(x)
        d_x = moe_lat.backward(w_loss)
        ana_down = moe_lat.grads["W_lat_down"].copy()

        eps = 1e-6
        for idx in [(0, 1, 3), (1, 2, 11)]:
            x[idx] += eps
            lp = float(np.sum(moe_lat.forward(x)[0] * w_loss))
            x[idx] -= 2 * eps
            lm = float(np.sum(moe_lat.forward(x)[0] * w_loss))
            x[idx] += eps
            self.assertAlmostEqual(d_x[idx], (lp - lm) / (2 * eps), places=5)

        for idx in [(2, 3), (10, 5)]:
            moe_lat.W_lat_down[idx] += eps
            lp = float(np.sum(moe_lat.forward(x)[0] * w_loss))
            moe_lat.W_lat_down[idx] -= 2 * eps
            lm = float(np.sum(moe_lat.forward(x)[0] * w_loss))
            moe_lat.W_lat_down[idx] += eps
            self.assertAlmostEqual(ana_down[idx], (lp - lm) / (2 * eps), places=5)

    def test_global_mla_ssmax_xsa_invariants_and_gradient(self):
        # 1. Exact River-1-Base Clipped 10th-root SSMax curve
        pos = np.array([0, 2047, 4095, 16383, 262143, 1048575])
        s = clipped_ssmax_scale(pos, window_size=2048)
        self.assertAlmostEqual(s[0], 1.0, places=9)
        self.assertAlmostEqual(s[2], 1.0, places=9)  # Flat through 4,096 tokens
        self.assertGreater(s[4], s[3])
        self.assertGreater(s[5], s[4])

        # 2. Exact XSA orthogonality: <o_xsa, v_t> == 0
        rng = np.random.default_rng(23)
        o = rng.normal(0.0, 1.0, (2, 4, 6, 8))
        v = rng.normal(0.0, 1.0, (2, 4, 6, 8))
        o_xsa, _, _ = apply_xsa(o, v)
        dots = np.sum(o_xsa * v, axis=-1)
        np.testing.assert_allclose(dots, np.zeros_like(dots), atol=1e-7)

        # 3. Global MLA backward finite-difference check
        attn = HybridAttention(
            d_model=16, n_heads=4, n_kv_heads=2, d_mla_latent=4, window_size=4,
            is_global=True, use_xsa=True, use_ssmax=True, rng=rng,
        )
        x = rng.normal(0.0, 0.5, (2, 6, 16))
        w_loss = rng.normal(0.0, 1.0, (2, 6, 16))
        attn.zero_grad()
        _ = attn.forward(x)
        d_x = attn.backward(w_loss)
        ana_dkv = attn.grads["W_dkv"].copy()

        eps = 1e-6
        for idx in [(0, 3, 5), (1, 5, 12)]:
            x[idx] += eps
            lp = float(np.sum(attn.forward(x) * w_loss))
            x[idx] -= 2 * eps
            lm = float(np.sum(attn.forward(x) * w_loss))
            x[idx] += eps
            self.assertAlmostEqual(d_x[idx], (lp - lm) / (2 * eps), places=5)

        for idx in [(1, 2), (11, 0)]:
            attn.W_dkv[idx] += eps
            lp = float(np.sum(attn.forward(x) * w_loss))
            attn.W_dkv[idx] -= 2 * eps
            lm = float(np.sum(attn.forward(x) * w_loss))
            attn.W_dkv[idx] += eps
            self.assertAlmostEqual(ana_dkv[idx], (lp - lm) / (2 * eps), places=5)

    def test_river1_scaling_math(self):
        kv = river1_kv_cache_bytes_per_token()
        self.assertAlmostEqual(kv["mla_fp8_bytes_per_token"], 576.0)
        self.assertAlmostEqual(kv["compression_ratio"], 8192.0 / 576.0, places=4)
        disp = latent_moe_dispatch_savings()
        self.assertAlmostEqual(disp["traffic_reduction_ratio"], 2.0)

    def test_loss_free_routing_balances_experts_and_trains(self):
        cfg = MiniRiver1Config(
            d_model=32, d_latent=16, n_layers=4, n_heads=4, n_kv_heads=2,
            d_mla_latent=8, n_experts=8, top_k=2, d_expert_hidden=24,
            routing_mode="loss_free", bias_lr=0.1, seed=123,
        )
        model = MiniRiver1LM(cfg)
        rng = np.random.default_rng(123)
        x, y, mask, _, _ = generate_batch(16, seq_len=28, rng=rng)
        m0 = model.loss_and_backward(x, y, mask)
        for _ in range(15):
            model.step_optimizer(lr=8e-3)
            m1 = model.loss_and_backward(x, y, mask)
        self.assertLess(m1["ce_loss"], m0["ce_loss"])
        stats = model.expert_load_stats()
        self.assertGreaterEqual(stats["active_experts_avg"], 6.0)


if __name__ == "__main__":
    unittest.main()

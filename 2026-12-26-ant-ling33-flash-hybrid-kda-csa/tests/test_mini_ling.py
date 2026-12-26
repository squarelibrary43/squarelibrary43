"""Unit tests for Mini-Ling-3.3-Flash (pure NumPy, zero PyTorch, zero API key)."""

import sys
import unittest
import numpy as np

from mini_ling import (
    KimiDeltaAttention,
    CompressedSparseAttention,
    FullCausalAttention,
    SigmoidSparseMoE,
    VisualTokenCompressor,
    MiniLingConfig,
    MiniLingModel,
)


class TestMiniLing33Flash(unittest.TestCase):
    def test_zero_pytorch_dependency(self):
        self.assertNotIn("torch", sys.modules)

    def test_kda_sequence_matches_step_by_step(self):
        rng = np.random.default_rng(1)
        kda = KimiDeltaAttention(d_model=32, n_heads=4, rng=rng)
        x = rng.standard_normal((24, 32)).astype(np.float32)

        y_seq, st_seq = kda.forward_sequence(x)
        st = kda.init_state()
        ys = []
        for t in range(x.shape[0]):
            yt, st = kda.step(x[t], st)
            ys.append(yt)
        y_step = np.stack(ys, axis=0)

        self.assertLess(float(np.max(np.abs(y_seq - y_step))), 1e-5)
        self.assertLess(float(np.max(np.abs(st_seq.S - st.S))), 1e-5)

    def test_kda_constant_state_size_independent_of_length(self):
        rng = np.random.default_rng(2)
        kda = KimiDeltaAttention(d_model=64, n_heads=4, rng=rng)
        _, s1 = kda.forward_sequence(rng.standard_normal((32, 64)).astype(np.float32))
        _, s2 = kda.forward_sequence(rng.standard_normal((512, 64)).astype(np.float32))
        self.assertEqual(s1.nbytes, s2.nbytes)

    def test_kda_delta_rule_overwrites_old_value_for_same_key(self):
        rng = np.random.default_rng(3)
        kda = KimiDeltaAttention(d_model=16, n_heads=2, rng=rng, use_qk_norm=True)
        # Identity key/value mapping, high retention, beta ~ 1
        kda.W_q[:] = np.eye(16, dtype=np.float32)
        kda.W_k[:] = np.eye(16, dtype=np.float32)
        kda.W_v[:] = np.eye(16, dtype=np.float32)
        kda.W_o[:] = np.eye(16, dtype=np.float32)
        kda.W_alpha[:] = 0.0
        kda.b_alpha[:] = 10.0  # alpha ~ 1.0
        kda.W_beta[:] = 0.0
        kda.b_beta[:] = 10.0   # beta ~ 1.0

        st = kda.init_state()
        x1 = np.zeros(16, dtype=np.float32)
        x1[0] = 1.0
        x1[8] = 1.0
        _, st = kda.step(x1, st)
        # Write opposite sign for same unit key direction
        x2 = -x1
        y2, st = kda.step(x2, st)
        # Delta rule should overwrite cleanly instead of summing to zero
        self.assertGreater(float(np.dot(y2, x2)), 1.5)

    def test_csa_causal_masking_no_future_leak(self):
        rng = np.random.default_rng(4)
        csa = CompressedSparseAttention(
            d_model=32, n_heads=4, rng=rng, compression_ratio=4, top_k_tokens=16, local_window=8
        )
        x1 = rng.standard_normal((40, 32)).astype(np.float32)
        x2 = x1.copy()
        x2[25:] = rng.standard_normal((15, 32)).astype(np.float32) * 5.0
        y1, _ = csa.prefill(x1)
        y2, _ = csa.prefill(x2)
        # Prefix tokens before position 25 must be strictly identical
        self.assertLess(float(np.max(np.abs(y1[:24] - y2[:24]))), 1e-5)

    def test_hybrid_7_1_cache_reduction_over_87_percent(self):
        L = 1024
        rng = np.random.default_rng(5)
        x = rng.standard_normal((L, 64)).astype(np.float32)
        full_m = MiniLingModel(MiniLingConfig(layer_group_size=(0, 0, 0, 0, 0, 0, 0, 0), use_csa_indexer=False))
        hyb_m = MiniLingModel(MiniLingConfig(layer_group_size=(1, 1, 1, 1, 1, 1, 1, 0), use_csa_indexer=True, kv_lora_rank=16))
        _, c_full = full_m.prefill(x)
        _, c_hyb = hyb_m.prefill(x)
        reduction = 1.0 - (c_hyb.total_nbytes / c_full.total_nbytes)
        self.assertGreater(reduction, 0.875)

    def test_visual_token_compressor_4x_and_8x(self):
        rng = np.random.default_rng(6)
        imgs = rng.standard_normal((8, 8, 8, 32)).astype(np.float32)
        comp = VisualTokenCompressor(d_vision=32, d_model=64, spatial_merge_size=2, rng=rng)
        r4 = comp.compress_spatial_2x2(imgs)
        r8 = comp.compress_spatial_plus_salience(imgs, keep_ratio=0.5)
        self.assertEqual(r4.compression_ratio, 4.0)
        self.assertEqual(r8.compression_ratio, 8.0)

    def test_sigmoid_moe_bias_reduces_imbalance(self):
        rng = np.random.default_rng(7)
        moe = SigmoidSparseMoE(d_model=32, d_expert=24, n_experts=8, top_k=2, rng=rng, bias_update_rate=0.05)
        moe.expert_bias[0] = 0.45
        moe.expert_bias[1] = 0.30
        x = rng.standard_normal((256, 32)).astype(np.float32)
        _, c0 = moe.forward(x, update_bias=False)
        for _ in range(30):
            moe.forward(rng.standard_normal((128, 32)).astype(np.float32), update_bias=True)
        _, c1 = moe.forward(x, update_bias=False)
        self.assertLess(float(c1.max()) / float(c1.mean()), float(c0.max()) / float(c0.mean()))


if __name__ == "__main__":
    unittest.main()

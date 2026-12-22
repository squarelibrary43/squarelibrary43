"""Unit tests for Mini-Loch-Ericht zero-training hand-compiled Transformer."""

from __future__ import annotations

import sys
import unittest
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
    C_POS_T2,
    C_WASHOUT_PROTECTED,
    C_WASHOUT_SCRATCH,
)


class TestMiniLochEricht(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = compile_mini_loch_ericht(enable_induction=True)
        cls.prior_only = compile_mini_loch_ericht(enable_induction=False)

    def test_no_pytorch_dependency(self) -> None:
        self.assertNotIn("torch", sys.modules)

    def test_weight_sparsity_above_95_percent(self) -> None:
        summary = self.model.parameter_summary()
        self.assertGreater(summary["sparsity_pct"], 95.0)
        self.assertGreater(summary["nonzero_params"], 1000)

    def test_bos_position_counting_without_positional_embeddings(self) -> None:
        toks = encode_bytes("A" * 250)
        _, hiddens = self.model.forward(toks, return_hidden=True)
        pos_est = hiddens[1][:, C_POS_T]
        pos2_est = hiddens[1][:, C_POS_T2]
        expected = np.arange(len(toks), dtype=np.float32)
        self.assertLess(float(np.max(np.abs(pos_est - expected))), 1e-2)
        self.assertLess(float(np.max(np.abs(pos2_est - expected ** 2))), 2.0)

    def test_float32_washout_erasure(self) -> None:
        toks = encode_bytes("washout test")
        _, hiddens = self.model.forward(toks, return_hidden=True)
        self.assertAlmostEqual(float(hiddens[3][1, C_WASHOUT_SCRATCH]), 12345.678, places=2)
        self.assertEqual(float(hiddens[4][1, C_WASHOUT_SCRATCH]), 0.0)
        self.assertEqual(float(hiddens[4][1, C_WASHOUT_PROTECTED]), 42.0)

    def test_exact_multidigit_arithmetic_with_silent_tokens(self) -> None:
        cases = [
            (0, 0),
            (7, 8),
            (99999999999999999999, 1),
            (123456789012345678901234567890, 987654321098765432109876543210),
            (int("9" * 40), int("8" * 40)),
        ]
        for a, b in cases:
            gen = self.model.generate_greedy(encode_bytes(f"{a}+{b}="), max_new_tokens=160, stop_token=10)
            sil_count = sum(1 for t in gen if is_sil_digit_token(t) or t == SIL_DONE_TOKEN)
            self.assertGreater(sil_count, 0)
            self.assertEqual(decode_visible(gen).strip(), str(a + b))

    def test_zorvantis_second_occurrence_cheaper(self) -> None:
        para = (
            b"In the northern highlands lies Zorvantis, a quiet stone village known for its cedar bridges. "
            b"Travelers who visit Zorvantis in autumn often stay for weeks."
        )
        _, bits = self.model.byte_bpb(para)
        i1 = para.index(b"Zorvantis")
        i2 = para.index(b"Zorvantis", i1 + 1)
        b1 = sum(bits[i1 : i1 + 9])
        b2 = sum(bits[i2 : i2 + 9])
        self.assertLess(b2, b1 * 0.4)

    def test_specialist_bpb_english_vs_random_bytes(self) -> None:
        wiki = (
            b"The northern highland town of Zorvantis sits beside the Zorvantis River, "
            b"where the stone bridges of Zorvantis connect the old market to the river valley. "
            b"Today, travelers who visit the stone bridges of Zorvantis walk beside the Zorvantis River."
        )
        full_bpb, _ = self.model.byte_bpb(wiki)
        prior_bpb, _ = self.prior_only.byte_bpb(wiki)
        self.assertLess(full_bpb, prior_bpb)
        self.assertLess(full_bpb, 3.5)

        rng = np.random.default_rng(42)
        rand_bytes = bytes(rng.integers(0, 256, size=128, dtype=np.uint8).tolist())
        rand_bpb, _ = self.model.byte_bpb(rand_bytes)
        # Specialist prior is confidently wrong on uniform random bytes (> 8.0 bpb), matching Loch Ericht
        self.assertGreater(rand_bpb, 8.0)


if __name__ == "__main__":
    unittest.main()

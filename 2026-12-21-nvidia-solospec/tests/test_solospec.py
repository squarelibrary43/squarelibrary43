"""Unit tests for Mini-SoloSpec verifying lossless equivalence, frozen weights, and speedup."""

from __future__ import annotations

import unittest

from mini_solospec import (
    EVAL_PROMPTS,
    LoRAAdapter,
    SimpleTokenizer,
    build_pretrained_base,
    decode_ar,
    decode_solospec,
    train_solospec_lora,
)
from mini_solospec.model import PrefixKVCache


class TestMiniSoloSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tok = SimpleTokenizer()
        cls.base = build_pretrained_base(cls.tok)
        cls.lora_untrained = LoRAAdapter(d_model=cls.base.d_model, vocab_size=cls.tok.vocab_size, rank=6, seed=42)
        cls.lora_trained = LoRAAdapter(d_model=cls.base.d_model, vocab_size=cls.tok.vocab_size, rank=6, seed=42)
        cls.train_metrics = train_solospec_lora(
            cls.base, cls.tok, cls.lora_trained, block_size=4, epochs=24, lr=0.18, objective="expected_length_ce"
        )

    def test_frozen_base_weights_unchanged(self) -> None:
        self.assertEqual(
            self.train_metrics.base_checksum_before,
            self.train_metrics.base_checksum_after,
            "SoloSpec must never mutate the frozen AR base weights.",
        )

    def test_lora_parameter_efficiency(self) -> None:
        ratio = self.lora_trained.param_count() / self.base.param_count()
        self.assertLess(ratio, 0.10, f"Expected tiny LoRA (<10% of base), got {ratio:.3f}")

    def test_shared_kv_cache_matches_uncached_causal(self) -> None:
        ids = self.tok.encode("def fetch_user ( user_id )", add_bos=True)
        # Uncached single shot
        c_full = PrefixKVCache()
        logits_full, _, _ = self.base.forward_causal_verify(ids, [], c_full, update_cache=True)

        # Split prefix + suffix reusing shared KV cache
        c_split = PrefixKVCache()
        self.base.forward_causal_verify(ids[:4], [], c_split, update_cache=True)
        logits_tail, _, _ = self.base.forward_causal_verify(ids[4:], ids[:4], c_split, update_cache=True)

        for a, b in zip(logits_full[-1], logits_tail[-1]):
            self.assertAlmostEqual(a, b, places=6)

    def test_exact_greedy_equivalence_all_modes(self) -> None:
        modes = [
            {"block_size": 4},
            {"block_size": 4, "use_prediction_carry": True},
            {"block_size": 4, "use_litetree": True},
            {"block_size": 4, "use_prediction_carry": True, "use_litetree": True, "lossy_draft": True},
            {"block_size": 4, "use_prediction_carry": True, "use_litetree": True, "one_pass": True},
        ]
        for prompt, max_new in EVAL_PROMPTS:
            ar_res = decode_ar(self.base, self.tok, prompt, max_new_tokens=max_new, temperature=0.0)
            for cfg in modes:
                ss_res = decode_solospec(
                    self.base, self.tok, self.lora_trained, prompt, max_new_tokens=max_new, temperature=0.0, **cfg
                )
                self.assertEqual(
                    ss_res.generated_ids,
                    ar_res.generated_ids,
                    f"Mismatch on prompt={prompt!r} cfg={cfg}",
                )

    def test_training_improves_acceptance_and_beats_ar_passes(self) -> None:
        self.assertGreater(
            self.train_metrics.final_expected_len,
            self.train_metrics.initial_expected_len,
            "Expected-length training should increase expected accepted prefix length.",
        )
        ar_passes = sum(decode_ar(self.base, self.tok, p, n, temperature=0.0).forward_passes for p, n in EVAL_PROMPTS)
        onepass_passes = sum(
            decode_solospec(
                self.base,
                self.tok,
                self.lora_trained,
                p,
                n,
                block_size=4,
                use_prediction_carry=True,
                use_litetree=True,
                one_pass=True,
                temperature=0.0,
            ).forward_passes
            for p, n in EVAL_PROMPTS
        )
        self.assertLess(onepass_passes, ar_passes, "SoloSpec One-Pass should require fewer forward passes than AR.")

    def test_stochastic_rejection_sampling_preserves_distribution(self) -> None:
        """At temperature=1.0, SoloSpec empirical first-token distribution matches AR target p(x)."""
        prompt = "SELECT id , name FROM users WHERE status ="
        n_trials = 400
        ar_counts = {}
        ss_counts = {}
        for i in range(n_trials):
            r_ar = decode_ar(self.base, self.tok, prompt, max_new_tokens=2, temperature=1.0, seed=1000 + i)
            r_ss = decode_solospec(
                self.base, self.tok, self.lora_trained, prompt, max_new_tokens=2, block_size=2, temperature=1.0, seed=2000 + i
            )
            t_ar = r_ar.generated_ids[-1]
            t_ss = r_ss.generated_ids[-1]
            ar_counts[t_ar] = ar_counts.get(t_ar, 0) + 1
            ss_counts[t_ss] = ss_counts.get(t_ss, 0) + 1

        # Total variation distance between empirical AR and SoloSpec should be small (<0.12)
        all_keys = set(ar_counts) | set(ss_counts)
        tv = 0.5 * sum(abs(ar_counts.get(k, 0) - ss_counts.get(k, 0)) / n_trials for k in all_keys)
        self.assertLess(tv, 0.10, f"Stochastic TV distance too large: {tv:.3f}")


if __name__ == "__main__":
    unittest.main()

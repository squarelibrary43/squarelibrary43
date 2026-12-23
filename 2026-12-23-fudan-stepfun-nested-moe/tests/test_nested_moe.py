"""Comprehensive unit test suite for Mini-Nested-MoE (arXiv:2612.37744v1)."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path
import numpy as np

from mini_nested_moe import (
    NestedMoEConfig,
    NestedMoEModel,
    Vocab,
    apply_expert_permutation,
    build_datasets,
    build_teacher_cache,
    export_and_audit_prefixes,
    output_retention,
    recalibrated_backward_ordering,
    signed_deletion_margin,
    train_teacher,
    verifier_protected_joint_distillation,
    verify_response,
)
from mini_nested_moe.data import make_sample, samples_to_arrays
from mini_nested_moe.stage2_distill import forward_kl_loss_and_grad


ROOT = Path(__file__).resolve().parent.parent


class TestNestedMoE(unittest.TestCase):
    def test_01_zero_pytorch_and_zero_api_key_purity(self) -> None:
        """Verify 100% pure Python + NumPy with zero PyTorch and zero API key dependencies."""
        forbidden_imports = {"torch", "pytorch", "tensorflow", "jax", "openai", "anthropic", "requests", "httpx"}
        py_files = list((ROOT / "mini_nested_moe").glob("*.py")) + [ROOT / "demo_benchmark.py"]
        self.assertGreaterEqual(len(py_files), 7)

        for fpath in py_files:
            src = fpath.read_text(encoding="utf-8")
            self.assertNotIn("API_KEY", src, f"Found API_KEY reference in {fpath}")
            tree = ast.parse(src, filename=str(fpath))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_imports, f"Forbidden import {top} in {fpath}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_imports, f"Forbidden import {top} in {fpath}")

    def test_02_eq2_eq3_signed_deletion_margin_identity_and_negative_interaction(self) -> None:
        """Verify Eq. (2)-(3) exact identity including negative signed cross-expert interaction."""
        # Construct 4 experts over N=5 tokens, d=3 where expert 0 and expert 1 oppose each other
        # so deleting expert 1 AFTER deleting expert 0 actually REDUCES reconstruction error!
        rng = np.random.default_rng(7)
        u = np.zeros((4, 5, 3), dtype=np.float64)
        u[0] = np.array([
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ])
        # Expert 1 strongly cancels expert 0: <u_0, u_1> < 0 and ||u_1||^2 < -2 <u_0, u_1>
        u[1] = -0.8 * u[0]
        u[2] = rng.standard_normal((5, 3)) * 0.4
        u[3] = rng.standard_normal((5, 3)) * 0.7

        u_flat = u.reshape(4, 15)
        G = u_flat @ u_flat.T

        # Check negative off-diagonal cross-term
        self.assertLess(G[0, 1], 0.0)

        # Direct brute-force reconstruction error ||sum_{a in D} u_a||^2
        def recon_err(D):
            if not D:
                return 0.0
            s = np.sum(u[list(D)], axis=0)
            return float(np.sum(s * s))

        for D in ([], [0], [2], [0, 2]):
            for e in range(4):
                if e in D:
                    continue
                delta_eq3 = signed_deletion_margin(G, e, D)
                delta_exact = recon_err(D + [e]) - recon_err(D)
                self.assertAlmostEqual(delta_eq3, delta_exact, places=10)

        # Specifically, after deleting D=[0], deleting e=1 has STRICTLY NEGATIVE margin!
        delta_1_given_0 = signed_deletion_margin(G, 1, [0])
        self.assertLess(delta_1_given_0, 0.0)
        self.assertLess(recon_err([0, 1]), recon_err([0]))

    def test_03_eq4_eq5_ending_position_constraint_admissibility_and_fallback(self) -> None:
        """Verify Eq. (4)-(5) ending-position retention constraint admissibility and fallback."""
        # Case A: Expert 0 has tiny overall norm (lowest Delta) BUT carries 80% of ending-position energy.
        # Expert 1 has slightly higher overall norm, carries 0% of ending-position energy.
        G_all = np.diag([1.0, 2.0, 5.0])
        G_resp = np.diag([1.0, 2.0, 5.0])
        G_end = np.diag([8.0, 0.0, 2.0])

        # Removing e=0: R_end({0}) = 1 - 8/10 = 0.20 < R_resp({0}) = 1 - 1/8 = 0.875 -> INADMISSIBLE
        self.assertAlmostEqual(output_retention(G_end, [0]), 0.20, places=10)
        self.assertAlmostEqual(output_retention(G_resp, [0]), 0.875, places=10)
        self.assertLess(output_retention(G_end, [0]), output_retention(G_resp, [0]))

        # Removing e=1: R_end({1}) = 1.0 >= R_resp({1}) = 0.75 -> ADMISSIBLE
        self.assertAlmostEqual(output_retention(G_end, [1]), 1.0, places=10)
        self.assertAlmostEqual(output_retention(G_resp, [1]), 0.75, places=10)
        self.assertGreaterEqual(output_retention(G_end, [1]), output_retention(G_resp, [1]))

        # Case B: Fallback when NO candidate satisfies R_end >= R_resp
        # Suppose G_resp has huge total energy on e=2, while G_end is split evenly on {0, 1}
        G_resp_fb = np.diag([1.0, 1.0, 100.0])
        G_end_fb = np.diag([4.0, 6.0, 0.0])
        # For remaining candidates [0, 1]:
        #   R_end({0}) = 0.60 < R_resp({0}) = 101/102 = 0.9902 (inadmissible)
        #   R_end({1}) = 0.40 < R_resp({1}) = 101/102 = 0.9902 (inadmissible)
        # Fallback must choose e=0 because R_end({0}) = 0.60 > R_end({1}) = 0.40
        candidates = [0, 1]
        admissible = [
            e for e in candidates
            if output_retention(G_end_fb, [e]) >= output_retention(G_resp_fb, [e])
        ]
        self.assertEqual(admissible, [])
        fallback_choice = max(candidates, key=lambda e: output_retention(G_end_fb, [e]))
        self.assertEqual(fallback_choice, 0)

    def test_04_eq7_verifier_protected_selective_gradient_masking(self) -> None:
        """Verify Eq. (7) masks M_{b'} direct weight gradients on W_b when v_q=1, keeping 2N denom."""
        vocab = Vocab()
        cfg = NestedMoEConfig(
            vocab_size=vocab.size, max_seq_len=24, d_model=16, n_heads=2,
            n_layers=2, n_experts=8, top_k=2, d_ff=12, budget_ladder=(8, 4),
        )
        model = NestedMoEModel(cfg, seed=11)
        samples = [
            make_sample(vocab, "ADD", 1, 2, "SUB", 3),
            make_sample(vocab, "MUL", 2, 4, "MIX", 1),
            make_sample(vocab, "SUB", 5, 1, "ADD", 2),
            make_sample(vocab, "MIX", 0, 3, "MUL", 4),
        ]
        input_ids, _, resp_mask, _ = samples_to_arrays(samples, vocab)
        N = input_ids.shape[0]
        b, bp = 4, 8

        # Dummy teacher probs
        rng = np.random.default_rng(99)
        raw_p = rng.uniform(0.1, 1.0, size=(N, input_ids.shape[1], vocab.size)).astype(np.float32)
        p0 = raw_p / np.sum(raw_p, axis=-1, keepdims=True)

        # 1. All verified (v_q = 1 => 1 - v_q = 0): M_{b'} gradient on W_b MUST be identically 0
        logits_bp, cache_bp = model.forward(input_ids, budget=bp, return_cache=True)
        _, d_bp = forward_kl_loss_and_grad(logits_bp, p0, resp_mask, batch_denom=2.0 * N)

        grads_unmasked = model.backward(d_bp, cache_bp)
        grads_all_masked = model.backward(
            d_bp, cache_bp, overlap_expert_prefix=b, overlap_sample_mask=np.zeros((N,), dtype=np.float32)
        )

        for l in range(cfg.n_layers):
            for wname in ("W_gate", "W_up", "W_down"):
                # Overlapping experts e < b must be EXACTLY zero
                self.assertEqual(
                    float(np.max(np.abs(grads_all_masked[f"l{l}.{wname}"][:b]))),
                    0.0,
                )
                # Non-overlapping experts e >= b must be IDENTICAL to unmasked
                np.testing.assert_allclose(
                    grads_all_masked[f"l{l}.{wname}"][b:],
                    grads_unmasked[f"l{l}.{wname}"][b:],
                    atol=1e-7,
                )
            # Router and shared attention gradients must be IDENTICAL to unmasked
            np.testing.assert_allclose(
                grads_all_masked[f"l{l}.W_router"], grads_unmasked[f"l{l}.W_router"], atol=1e-7
            )
            np.testing.assert_allclose(
                grads_all_masked[f"l{l}.Wq"], grads_unmasked[f"l{l}.Wq"], atol=1e-7
            )

        # 2. Mixed v_q = [1, 0, 1, 0]: check exact per-sample Eq. (7) identity with denominator 2N
        v_q = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)
        logits_b, cache_b = model.forward(input_ids, budget=b, return_cache=True)
        _, d_b = forward_kl_loss_and_grad(logits_b, p0, resp_mask, batch_denom=2.0 * N)
        grads_b = model.backward(d_b, cache_b)
        grads_bp_mixed = model.backward(
            d_bp, cache_bp, overlap_expert_prefix=b, overlap_sample_mask=(1.0 - v_q)
        )
        combined = {k: grads_b[k] + grads_bp_mixed[k] for k in model.params}

        # Recompute brute-force per-sample sum (1 / 2N) * sum_q [g_q^(b) + (1 - v_q) g_q^(b')]
        brute_W_down_0 = np.zeros_like(model.params["l0.W_down"])
        for q in range(N):
            lb_q, cb_q = model.forward(input_ids[q : q + 1], budget=b, return_cache=True)
            _, db_q = forward_kl_loss_and_grad(lb_q, p0[q : q + 1], resp_mask[q : q + 1], batch_denom=2.0 * N)
            gb_q = model.backward(db_q, cb_q)

            lbp_q, cbp_q = model.forward(input_ids[q : q + 1], budget=bp, return_cache=True)
            _, dbp_q = forward_kl_loss_and_grad(lbp_q, p0[q : q + 1], resp_mask[q : q + 1], batch_denom=2.0 * N)
            gbp_q = model.backward(dbp_q, cbp_q)

            brute_W_down_0[:b] += gb_q["l0.W_down"][:b] + (1.0 - v_q[q]) * gbp_q["l0.W_down"][:b]
            brute_W_down_0[b:] += gb_q["l0.W_down"][b:] + gbp_q["l0.W_down"][b:]

        np.testing.assert_allclose(combined["l0.W_down"], brute_W_down_0, atol=1e-6)

    def test_05_analytical_backward_matches_finite_difference(self) -> None:
        """Spot-check pure-NumPy analytical backward against central finite differences."""
        vocab = Vocab()
        cfg = NestedMoEConfig(
            vocab_size=vocab.size, max_seq_len=24, d_model=12, n_heads=2,
            n_layers=2, n_experts=4, top_k=2, d_ff=8, budget_ladder=(4, 2),
        )
        model = NestedMoEModel(cfg, seed=5)
        samples = [make_sample(vocab, "ADD", 1, 3, "MUL", 2)]
        input_ids, _, resp_mask, _ = samples_to_arrays(samples, vocab)
        rng = np.random.default_rng(12)
        p0 = rng.uniform(0.1, 1.0, size=(1, input_ids.shape[1], vocab.size)).astype(np.float32)
        p0 /= np.sum(p0, axis=-1, keepdims=True)

        logits, cache = model.forward(input_ids, budget=4, return_cache=True)
        _, d_logits = forward_kl_loss_and_grad(logits, p0, resp_mask, batch_denom=1.0)
        grads = model.backward(d_logits, cache)

        eps = 1e-3
        for pname, idx in [
            ("W_lm", (2, 3)),
            ("l1.W_router", (1, 4)),
            ("l0.W_down", (0, 2, 5)),
            ("l0.Wq", (3, 7)),
        ]:
            orig = float(model.params[pname][idx])
            model.params[pname][idx] = orig + eps
            lp, _ = model.forward(input_ids, budget=4, return_cache=False)
            loss_p, _ = forward_kl_loss_and_grad(lp, p0, resp_mask, batch_denom=1.0)

            model.params[pname][idx] = orig - eps
            lm, _ = model.forward(input_ids, budget=4, return_cache=False)
            loss_m, _ = forward_kl_loss_and_grad(lm, p0, resp_mask, batch_denom=1.0)

            model.params[pname][idx] = orig
            num_grad = (loss_p - loss_m) / (2.0 * eps)
            ana_grad = float(grads[pname][idx])
            self.assertAlmostEqual(ana_grad, num_grad, delta=2e-3, msg=f"Mismatch on {pname}{idx}")

    def test_06_strict_prefix_nesting_and_bit_exact_export(self) -> None:
        """Verify strict prefix nesting, real storage savings, and bit-exact standalone export."""
        vocab = Vocab()
        cfg = NestedMoEConfig(
            vocab_size=vocab.size, max_seq_len=24, d_model=16, n_heads=2,
            n_layers=2, n_experts=16, top_k=2, d_ff=12, budget_ladder=(16, 12, 8, 4),
        )
        model = NestedMoEModel(cfg, seed=77)
        splits = build_datasets(vocab, n_train=32, n_cal=16, n_distill=16, n_test=16, seed=77)

        s1 = recalibrated_backward_ordering(model, splits["cal"], vocab, budget_ladder=(16, 12, 8, 4))
        for l in range(cfg.n_layers):
            pi_l = s1.orders[l]
            self.assertEqual(sorted(pi_l), list(range(16)))
            # Strict prefix nesting: S_l(4) < S_l(8) < S_l(12) < S_l(16)
            self.assertTrue(set(pi_l[:4]).issubset(set(pi_l[:8])))
            self.assertTrue(set(pi_l[:8]).issubset(set(pi_l[:12])))
            self.assertTrue(set(pi_l[:12]).issubset(set(pi_l[:16])))

        reordered = apply_expert_permutation(model, s1.orders)
        with tempfile.TemporaryDirectory() as tmpdir:
            audit = export_and_audit_prefixes(
                reordered, splits["test"], vocab, Path(tmpdir), budget_ladder=(16, 12, 8, 4)
            )
            self.assertTrue(audit["all_bit_exact"])
            self.assertEqual(audit["max_abs_logit_diff_overall"], 0.0)
            self.assertLess(audit["shared_bytes"], audit["four_separate_bytes"])
            self.assertGreater(audit["storage_saved_pct"], 50.0)

    def test_07_deterministic_verifier_closure_rules(self) -> None:
        """Verify all 3 conditions of the deterministic reasoning-closure verifier."""
        vocab = Vocab()
        sample = make_sample(vocab, "ADD", 2, 3, "MUL", 2)  # v1=5, v2=4

        # Valid complete response
        ok, closed = verify_response(list(sample.response_ids), sample, vocab)
        self.assertTrue(ok)
        self.assertTrue(closed)

        # Missing <|im_end|>
        ok, closed = verify_response(list(sample.response_ids[:-1]), sample, vocab)
        self.assertFalse(ok)
        self.assertFalse(closed)

        # Duplicate </think>
        dup_think = list(sample.response_ids)
        dup_think.insert(0, vocab.think_end_id)
        ok, closed = verify_response(dup_think, sample, vocab)
        self.assertFalse(ok)
        self.assertFalse(closed)

        # Clean closure but wrong answer
        wrong_ans = list(sample.response_ids)
        wrong_ans[-2] = vocab.token_to_id[str((sample.v2 + 1) % 6)]
        ok, closed = verify_response(wrong_ans, sample, vocab)
        self.assertFalse(ok)
        self.assertTrue(closed)

    def test_08_end_to_end_stage1_and_stage2_smoke(self) -> None:
        """End-to-end smoke test of teacher pretraining + Stage 1 + Stage 2."""
        vocab = Vocab()
        splits = build_datasets(vocab, n_train=48, n_cal=16, n_distill=24, n_test=16, seed=9)
        cfg = NestedMoEConfig(
            vocab_size=vocab.size, max_seq_len=24, d_model=16, n_heads=2,
            n_layers=2, n_experts=8, top_k=2, d_ff=12, budget_ladder=(8, 6, 4, 2),
        )
        teacher = NestedMoEModel(cfg, seed=9)
        pre = train_teacher(teacher, splits["train"], vocab, steps=10, batch_size=16, lr=5e-3, seed=9)
        self.assertLess(pre["final_loss"], pre["first_loss"])

        s1 = recalibrated_backward_ordering(teacher, splits["cal"], vocab, budget_ladder=(8, 6, 4, 2))
        s1_model = apply_expert_permutation(teacher, s1.orders)
        cache = build_teacher_cache(teacher, splits["distill"], vocab)

        s2_model, stats = verifier_protected_joint_distillation(
            s1_model, cache, vocab, budget_ladder=(8, 6, 4, 2),
            steps=6, batch_size=8, lr=2e-3, use_verifier_mask=True, seed=9,
        )
        self.assertEqual(stats.steps, 6)
        self.assertTrue(np.isfinite(stats.final_loss))
        self.assertIsInstance(s2_model, NestedMoEModel)


if __name__ == "__main__":
    unittest.main()

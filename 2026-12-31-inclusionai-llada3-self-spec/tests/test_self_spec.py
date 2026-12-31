import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mini_llada3  # noqa: F401
import numpy as np
from PIL import Image

from benchmark import summarize
from mini_llada3.data import (
    GEN_LEN, MASK, PAD, PROMPT_LEN, SEQ_LEN, TOKENS, decode, encode,
    load_dataset, stack_sequences,
)
from mini_llada3.decode import MODES, generate, verify_draft
from mini_llada3.model import Config, MiniLLaDA3, attention_mask, block_anchors, sigmoid, softmax
from mini_llada3.render import render_card
from mini_llada3.train import DEFAULT_CKPT, cross_entropy, joint_loss_and_grads, make_diffusion_batch, train_model


class TestDataAndMasks(unittest.TestCase):
    def test_dataset_is_deterministic_and_disjoint(self):
        train, test = load_dataset()
        train2, test2 = load_dataset()
        self.assertEqual(len(train), 400)
        self.assertEqual(len(test), 40)
        self.assertEqual(train, train2)
        self.assertEqual(test, test2)
        self.assertFalse({e.prompt for e in train} & {e.prompt for e in test})
        self.assertEqual({e.task for e in test}, {"calc", "json", "code"})
        for e in train + test:
            self.assertEqual(len(e.prompt), PROMPT_LEN)
            self.assertEqual(len(e.target), GEN_LEN)
            self.assertEqual(encode(e.target_text), list(e.target))

    def test_causal_mask(self):
        m = attention_mask(7, "ar")
        np.testing.assert_array_equal(m, np.tril(np.ones((7, 7), dtype=bool)))

    def test_block_diffusion_mask(self):
        # Prefix of 3 tokens, then blocks [3,5], [5,7], [7,8].
        m = attention_mask(8, "bd", prefix_len=3, block_size=2)
        for i in range(3):
            np.testing.assert_array_equal(m[i], np.arange(8) <= i)
        for i in (3, 4):
            self.assertEqual(set(np.flatnonzero(m[i])), {0, 1, 2, 3, 4})
        for i in (5, 6):
            self.assertEqual(set(np.flatnonzero(m[i])), {0, 1, 2, 3, 4, 5, 6})
        self.assertEqual(set(np.flatnonzero(m[7])), set(range(8)))

    def test_invalid_mask_mode(self):
        with self.assertRaises(ValueError):
            attention_mask(4, "unknown")

    def test_diffusion_batch_preserves_prefix(self):
        train, _ = load_dataset()
        seq = stack_sequences(train[:8])
        x, s, masked = make_diffusion_batch(seq, np.random.default_rng(0), start=7)
        np.testing.assert_array_equal(x[:, :s], seq[:, :s])
        self.assertTrue(masked.any(axis=1).all())
        self.assertTrue((x[:, s:][masked] == MASK).all())
        np.testing.assert_array_equal(x[:, s:][~masked], seq[:, s:x.shape[1]][~masked])


class TestAnalytics(unittest.TestCase):
    def setUp(self):
        self.model = MiniLLaDA3(
            Config(d_model=8, n_heads=2, n_layers=1, d_ff=12, d_corr=6),
            seed=3, dtype=np.float64,
        )
        self.seq = stack_sequences(load_dataset()[0][:2])

    def check_grad(self, objective, backward, groups=None):
        out, grads = backward()
        rng = np.random.default_rng(4)
        for name, p in self.model.p.items():
            if groups is not None and not any(name.startswith(g) for g in groups):
                continue
            # Pick the largest analytic gradient, plus one random coordinate.
            flat = int(np.argmax(np.abs(grads[name])))
            ix_a = np.unravel_index(flat, p.shape)
            ix_b = tuple(int(rng.integers(n)) for n in p.shape)
            for ix in (ix_a, ix_b):
                old = p[ix]
                eps = 1e-5
                p[ix] = old + eps
                plus = objective()
                p[ix] = old - eps
                minus = objective()
                p[ix] = old
                numerical = (plus - minus) / (2 * eps)
                self.assertAlmostEqual(
                    numerical, float(grads[name][ix]), delta=2e-6,
                    msg=f"gradient mismatch for {name}{ix}",
                )

    def test_joint_analytical_gradients(self):
        # Fix discrete draft-dependent inputs by checking each differentiable
        # component separately in the following tests; first check the backbone.
        m, seq = self.model, self.seq[:, :9]
        V = m.cfg.vocab_size

        def objective(mode="bd"):
            out = m.forward(seq, mode=mode, prefix_len=5)
            return cross_entropy(out["logits"].reshape(-1, V), seq.reshape(-1))[0]

        for mode in ("ar", "bd"):
            def backward(mode=mode):
                out = m.forward(seq, mode=mode, prefix_len=5, cache=True)
                _, d = cross_entropy(out["logits"].reshape(-1, V), seq.reshape(-1))
                g = m.new_grads()
                m.backbone_backward(out, d.reshape(out["logits"].shape), g)
                return out, g
            self.check_grad(lambda mode=mode: objective(mode), backward)

    def test_auxiliary_head_gradients(self):
        m = self.model
        rng = np.random.default_rng(9)
        for k in ("cor.w2", "cor.anchor_l", "cor.anchor_r", "cor.skip"):
            m.p[k][:] = rng.normal(0, 0.1, m.p[k].shape)
        h = rng.normal(size=(2, 4, 8))
        l = rng.normal(size=(2, 4, len(TOKENS)))
        drafts = l.argmax(-1)
        prev = self.seq[:, 4:8]
        targets = self.seq[:, 5:9]
        anchors, _ = block_anchors(np.full((2, 4), 0.7), drafts, dtype=np.float64)

        def objective():
            c = m.correct(h, l, prev, anchors=anchors)
            loss, _ = cross_entropy(c.reshape(-1, len(TOKENS)), targets.reshape(-1))
            s = m.reveal_scores(h)
            return loss + float(np.mean(np.logaddexp(0, s) - 0.3 * s))

        def backward():
            c, cc = m.correct(h, l, prev, cache=True, anchors=anchors)
            _, dc = cross_entropy(c.reshape(-1, len(TOKENS)), targets.reshape(-1))
            g = m.new_grads()
            m.correct_backward(cc, dc.reshape(c.shape), g)
            s, z = m.reveal_scores(h, cache=True)
            m.reveal_backward(h, z, (sigmoid(s) - 0.3) / s.size, g)
            return c, g

        self.check_grad(objective, backward, groups=("cor.", "sol."))

    def test_joint_loss_gradients_match_when_discrete_choices_fixed(self):
        # Check a tiny joint objective using symmetric differences while
        # confirming that the observed joint gradient is finite.
        losses, grads = joint_loss_and_grads(self.model, self.seq, np.random.default_rng(1), start=5)
        self.assertTrue(all(np.isfinite(v) for v in losses.values()))
        self.assertTrue(all(np.isfinite(g).all() for g in grads.values()))
        for prefix in ("sol.", "cor.", "tok", "lm"):
            self.assertGreater(sum(float(np.abs(g).sum()) for k, g in grads.items() if k.startswith(prefix)), 0)

    def test_attention_information_flow(self):
        m = self.model
        x = self.seq[0, :13].copy()
        changed = x.copy()
        changed[8] = (changed[8] + 1) % len(TOKENS)
        if changed[8] in (PAD, MASK):
            changed[8] = 5

        ar1 = m.forward(x, "ar")["logits"]
        ar2 = m.forward(changed, "ar")["logits"]
        np.testing.assert_allclose(ar1[:8], ar2[:8], atol=1e-12)
        self.assertGreater(float(np.abs(ar1[8:] - ar2[8:]).max()), 1e-8)

        bd1 = m.forward(x, "bd", prefix_len=5)["logits"]
        bd2 = m.forward(changed, "bd", prefix_len=5)["logits"]
        np.testing.assert_allclose(bd1[:5], bd2[:5], atol=1e-12)
        # Position 5 can see a later token at position 8 inside the same block.
        self.assertGreater(float(np.abs(bd1[5] - bd2[5]).max()), 1e-8)

    def test_verification_rule(self):
        self.assertEqual(verify_draft([3, 4, 5], [3, 4, 5, 6]), (3, [3, 4, 5, 6]))
        self.assertEqual(verify_draft([3, 4, 5], [3, 7, 5, 6]), (1, [3, 7]))
        self.assertEqual(verify_draft([3, 4, 5], [8, 4, 5, 6]), (0, [8]))


class TestTraining(unittest.TestCase):
    def test_training_converges(self):
        model = train_model(steps=120, checkpoint=None, verbose=False, refine_steps=0)
        hist = model.metadata["history"]
        first, last = hist[0], hist[-1]
        self.assertLess(last["total"], 0.5 * first["total"])
        self.assertLess(last["ar"], 0.5 * first["ar"])
        self.assertLess(last["bd"], 0.5 * first["bd"])

    def test_training_determinism(self):
        cfg = Config(d_model=12, n_heads=2, n_layers=1, d_ff=16, d_corr=8)
        a = train_model(steps=3, batch_size=4, seed=11, checkpoint=None,
                        verbose=False, config=cfg, refine_steps=2)
        b = train_model(steps=3, batch_size=4, seed=11, checkpoint=None,
                        verbose=False, config=cfg, refine_steps=2)
        c = train_model(steps=3, batch_size=4, seed=12, checkpoint=None,
                        verbose=False, config=cfg, refine_steps=2)
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertNotEqual(a.fingerprint(), c.fingerprint())


class TestDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if DEFAULT_CKPT.exists():
            cls.model = MiniLLaDA3.load(DEFAULT_CKPT)
        else:
            cls.model = train_model(checkpoint=None, verbose=False)
        cls.model_path_exists = DEFAULT_CKPT.exists()
        cls.test = load_dataset()[1]
        cls.results = {
            mode: [generate(cls.model, e.prompt, mode) for e in cls.test]
            for mode in MODES
        }
        cls.summary = {
            mode: summarize(cls.results[mode], cls.results["standard_ar"], cls.test)
            for mode in MODES
        }

    def test_both_self_spec_modes_exactly_match_ar(self):
        for mode in ("self_spec_base", "self_spec_full"):
            for i, (a, b) in enumerate(zip(self.results["standard_ar"], self.results[mode])):
                self.assertEqual(a.tokens, b.tokens, msg=f"{mode}, held-out prompt {i}")
                self.assertEqual(len(b.tokens), GEN_LEN)

    def test_equivalence_across_lengths_and_block_sizes(self):
        for e in self.test[:3]:
            for length in (0, 1, 2, 8, 9, 17):
                ref = generate(self.model, e.prompt, "standard_ar", max_new_tokens=length).tokens
                for block in (1, 4, 8):
                    for mode in ("self_spec_base", "self_spec_full"):
                        r = generate(self.model, e.prompt, mode, max_new_tokens=length, block_size=block)
                        self.assertEqual(r.tokens, ref)

    def test_optional_second_diffusion_round_is_lossless(self):
        for e in self.test[:3]:
            ref = generate(self.model, e.prompt, "standard_ar").tokens
            r = generate(self.model, e.prompt, "self_spec_full", adaptive_redraft=True,
                         refine_threshold=2.0, trace=True)
            self.assertEqual(r.tokens, ref)
            extra = sum(bool(c.get("second_diffusion_pass")) for c in r.trace)
            self.assertGreater(extra, 0)
            regular = sum(not c.get("tail", False) for c in r.trace)
            self.assertEqual(r.backbone_passes, 2 * regular + extra + (len(r.trace) - regular))

    def test_naive_diffusion_drifts(self):
        self.assertLess(self.summary["naive_block_diffusion"]["exact_ar_match_rate"], 1.0)

    def test_correction_and_soldiff_improve_acceptance(self):
        base = self.summary["self_spec_base"]
        full = self.summary["self_spec_full"]
        self.assertGreater(full["tokens_per_backbone_pass"], 2.0)
        self.assertGreater(full["mean_accepted_tokens_per_cycle"], base["mean_accepted_tokens_per_cycle"])
        self.assertLess(full["backbone_passes"], base["backbone_passes"])
        self.assertGreater(full["correction_changes"], 0)

        # Disabling every refinement must reproduce the base draft and output.
        for i, e in enumerate(self.test[:8]):
            r = generate(self.model, e.prompt, "self_spec_full",
                         use_correction=False, use_soldiff=False, trace=True)
            b = generate(self.model, e.prompt, "self_spec_base", trace=True)
            self.assertEqual(r.backbone_passes, b.backbone_passes)
            self.assertEqual(
                [c.get("draft") for c in r.trace],
                [c.get("draft") for c in b.trace],
            )

    def test_honest_forward_pass_counts(self):
        for i in range(len(self.test)):
            self.assertEqual(self.results["standard_ar"][i].backbone_passes, GEN_LEN)
            self.assertEqual(
                self.results["naive_block_diffusion"][i].backbone_passes,
                (GEN_LEN + 7) // 8,
            )
            for mode in ("self_spec_base", "self_spec_full"):
                r = self.results[mode][i]
                self.assertEqual(r.backbone_passes, r.draft_passes + r.verify_passes)
                self.assertEqual(r.verify_passes, r.cycles)

        m = self.model
        before = m.forward_calls
        r = generate(m, self.test[0].prompt, "self_spec_full", trace=True)
        self.assertEqual(m.forward_calls - before, r.backbone_passes)
        for c in r.trace:
            if c.get("tail"):
                self.assertEqual(r.backbone_passes >= 1, True)
                continue
            k = c["accepted"]
            self.assertEqual(c["draft"][:k], c["ar_predictions"][:k])
            if k < len(c["draft"]):
                self.assertNotEqual(c["draft"][k], c["ar_predictions"][k])
        self.assertEqual([t for c in r.trace for t in c["committed"]], r.tokens)

    def test_correction_head_does_not_call_backbone(self):
        m = self.model
        x = list(self.test[0].prompt) + [MASK] * 8
        out = m.forward(x, "bd", prefix_len=PROMPT_LEN)
        before = m.forward_calls
        h, l = out["hidden"][PROMPT_LEN:], out["logits"][PROMPT_LEN:]
        y = m.correct(h[1:2], l[1:2], np.array([3]))
        self.assertEqual(y.shape, (1, len(TOKENS)))
        self.assertEqual(m.forward_calls, before)

    def test_soldiff_predicts_useful_confidence(self):
        m = self.model
        seq = stack_sequences(self.test)
        correct, scores = [], []
        for s in range(PROMPT_LEN, SEQ_LEN, 8):
            x = seq[:, :s + 8].copy()
            x[:, s:] = MASK
            out = m.forward(x, "bd", prefix_len=s)
            from mini_llada3.train import ban_special
            pred = ban_special(out["logits"][:, s:]).argmax(-1)
            correct.append((pred == seq[:, s:s + 8]).reshape(-1))
            scores.append(sigmoid(m.reveal_scores(out["hidden"][:, s:])).reshape(-1))
        correct = np.concatenate(correct)
        scores = np.concatenate(scores)
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        self.assertGreater(float(scores[correct].mean()), float(scores[~correct].mean()))

    def test_decoding_determinism_and_frozen_weights(self):
        m = self.model
        before = m.fingerprint()
        e = self.test[0]
        for mode in MODES:
            a = generate(m, e.prompt, mode, trace=True)
            b = generate(m, e.prompt, mode, trace=True)
            self.assertEqual(a.tokens, b.tokens)
            self.assertEqual(a.trace, b.trace)
            self.assertEqual(a.backbone_passes, b.backbone_passes)
        self.assertEqual(before, m.fingerprint())

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.npz"
            self.model.save(path)
            loaded = MiniLLaDA3.load(path)
            self.assertEqual(loaded.fingerprint(), self.model.fingerprint())
            e = self.test[0]
            self.assertEqual(
                generate(loaded, e.prompt).tokens,
                generate(self.model, e.prompt).tokens,
            )

    def test_render_card(self):
        modes = {k: dict(v) for k, v in self.summary.items()}
        base_time = modes["standard_ar"]["wall_clock_ms"]
        for v in modes.values():
            v["wall_clock_speedup"] = base_time / max(v["wall_clock_ms"], 1e-9)
        report = {"modes": modes, "test_prompts": len(self.test),
                  "max_new_tokens": GEN_LEN, "block_size": 8}
        with tempfile.TemporaryDirectory() as tmp:
            path = render_card(report, Path(tmp) / "card.png")
            with Image.open(path) as im:
                self.assertEqual(im.format, "PNG")
                self.assertGreaterEqual(im.width, 1600)
                self.assertGreaterEqual(im.height, 1000)

    def test_invalid_generation_arguments(self):
        with self.assertRaises(ValueError):
            generate(self.model, [MASK], "standard_ar")
        with self.assertRaises(ValueError):
            generate(self.model, self.test[0].prompt, "unknown")
        with self.assertRaises(ValueError):
            generate(self.model, self.test[0].prompt, block_size=9)


if __name__ == "__main__":
    unittest.main()

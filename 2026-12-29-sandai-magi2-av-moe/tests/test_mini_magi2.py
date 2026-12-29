import ast
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mini_magi2.av_codec import (AudioCodec, VideoCodec, analyze_audio, analyze_image,
                                 av_sync, load_image, parse_prompt, psnr, read_wav)
from mini_magi2.config import AUDIO, TEXT, VIDEO, Magi2Config
from mini_magi2.export import save_generation
from mini_magi2.moe_dit import DenseMultimodalLayer, MiniMagi2DiT, MultiHeadMoE, count_parameters
from mini_magi2.pipeline import MiniMagi2Pipeline, create_demo_assets
from mini_magi2.rope_and_mhc import HyperConnection, MultimodalRoPE, build_coordinates, sinkhorn_knopp
from mini_magi2.sampler import FlowMatchingSampler, timestep_schedule


def forbidden(*args, **kwargs):
    raise AssertionError("Network access is forbidden during local generation")


class ConfigTests(unittest.TestCase):
    def test_presets(self):
        m = Magi2Config.mini()
        self.assertEqual((m.num_layers, m.hidden_size, m.num_heads_q, m.num_heads_kv), (6, 64, 8, 2))
        self.assertEqual(m.mm_layers, (0, 5))
        self.assertEqual(m.moe_layers, (1, 2, 3, 4))
        o = Magi2Config.official_482b()
        self.assertEqual((o.num_layers, o.hidden_size, o.head_dim), (40, 6144, 128))
        self.assertEqual(o.mm_layers, (0, 1, 38, 39))
        self.assertEqual(o.moe_layers, tuple(range(2, 38)))
        self.assertEqual((o.num_experts, o.top_k, o.moe_num_heads, o.route_scale), (256, 8, 16, 5.16))
        self.assertEqual((o.video_in_channels, o.audio_in_channels, o.text_in_channels), (48, 64, 5120))
        stats = o.analytical_accounting()
        self.assertAlmostEqual(stats["total_params"] / 1e9, 482, delta=1)
        self.assertAlmostEqual(stats["active_params_per_token"] / 1e9, 27, delta=1)
        with self.assertRaises(ValueError):
            MiniMagi2DiT(o)

    def test_grid(self):
        c = Magi2Config.mini()
        for fps in (12.5, 25):
            for seconds in (0.01, 0.1, 0.5, 1.0, 1.3, 3):
                g = c.grid(seconds, fps, width=130, height=79)
                self.assertEqual((g.frames - 1) % 4, 0)
                self.assertGreaterEqual(g.duration + 1e-9, seconds)
                if g.frames > 1:
                    self.assertLess((g.frames - 4) / fps, seconds + 1e-9)
                self.assertEqual((g.width % 16, g.height % 16), (0, 0))
                self.assertEqual(g.latent_frames, (g.frames - 1) // 4 + 1)
                self.assertEqual(g.audio_samples, round(g.duration * 44100))
        g = c.grid(1, 25, "720p")
        self.assertEqual((g.width, g.height, g.latent_width, g.latent_height), (1280, 720, 80, 45))
        self.assertEqual((c.grid(1, 25, "540p").width, c.grid(1, 25, "540p").height), (896, 512))
        with self.assertRaises(ValueError):
            c.grid(1, 30)
        with self.assertRaises(ValueError):
            c.grid(-1, 25)
        with self.assertRaises(ValueError):
            Magi2Config.mini(top_k=100)


class PositionalAndResidualTests(unittest.TestCase):
    def test_coordinates(self):
        vt = np.array([0, 0.16, 0.32], np.float32)
        at = np.array([0, 0.1, 0.2, 0.32], np.float32)
        pos, mod = build_coordinates(vt, 2, 3, at, 2)
        np.testing.assert_array_equal(pos[:2], 0)
        np.testing.assert_array_equal(mod, [TEXT] * 2 + [VIDEO] * 18 + [AUDIO] * 4)
        np.testing.assert_allclose(pos[2:20, 0], np.repeat(vt, 6))
        np.testing.assert_allclose(pos[20:, 0], at)
        np.testing.assert_array_equal(pos[20:, 1:], 0)
        self.assertLess(pos[2, 1], 0)
        self.assertGreater(pos[19, 2], 0)
        un, _ = build_coordinates(vt, 2, 3, at, 2, align_time_axis=False)
        self.assertFalse(np.allclose(pos, un))
        np.testing.assert_array_equal(un[:2], 0)

    def test_rotary_properties(self):
        rng = np.random.default_rng(0)
        rope = MultimodalRoPE(16)
        q = rng.standard_normal((4, 2, 16)).astype(np.float32)
        k = rng.standard_normal((4, 2, 16)).astype(np.float32)
        pos = rng.standard_normal((4, 3)).astype(np.float32)
        qr = rope(q, pos)
        np.testing.assert_allclose(np.linalg.norm(qr, axis=-1), np.linalg.norm(q, axis=-1), rtol=1e-5)
        np.testing.assert_allclose(rope(q, np.zeros_like(pos)), q, atol=1e-6)
        shift = np.array([0.7, -0.4, 0.2], np.float32)
        d1 = np.sum(qr * rope(k, pos - 0.3), axis=-1)
        d2 = np.sum(rope(q, pos + shift) * rope(k, pos - 0.3 + shift), axis=-1)
        np.testing.assert_allclose(d1, d2, atol=2e-5)
        spatial = rope(q, np.array([[0, 1, 0]] * 4, np.float32))
        self.assertFalse(np.allclose(spatial, q))

    def test_sinkhorn(self):
        rng = np.random.default_rng(1)
        logits = rng.standard_normal((8, 4, 4)) * 4
        extreme = sinkhorn_knopp(logits[0] * 100, iterations=20)
        self.assertTrue(np.isfinite(extreme).all())
        self.assertTrue(np.all(extreme >= 0))
        m = sinkhorn_knopp(logits, iterations=200)
        self.assertTrue(np.all(m >= 0))
        np.testing.assert_allclose(m.sum(-1), 1, atol=1e-5)
        np.testing.assert_allclose(m.sum(-2), 1, atol=1e-5)
        for matrix in m:
            self.assertLessEqual(np.linalg.norm(matrix, 2), 1 + 1e-5)

    def test_constrained_vs_unconstrained(self):
        def run(flag):
            hc = HyperConnection(np.random.default_rng(2), 4, 16, constrained=flag)
            s = np.random.default_rng(3).standard_normal((5, 4, 16)).astype(np.float32)
            _, _, mix = hc.pre(s)
            return hc, s, mix
        hc, s, m = run(True)
        inp, post, mix = hc.pre(s)
        out = hc.post(s, np.zeros((5, 16), np.float32), post, mix)
        self.assertEqual(inp.shape, (5, 16))
        self.assertLessEqual(np.linalg.norm(out), np.linalg.norm(s) + 1e-4)
        _, _, u = run(False)
        self.assertGreater(float(np.linalg.norm(u[0], ord=2)), 1.0)


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.assets = create_demo_assets(cls.dir / "assets")
        cls.net = [patch("socket.socket", side_effect=forbidden),
                   patch("socket.create_connection", side_effect=forbidden),
                   patch("urllib.request.urlopen", side_effect=forbidden)]
        for p in cls.net:
            p.start()
        try:
            # Default architecture, smaller spatial/temporal grid for test speed.
            cls.pipe = MiniMagi2Pipeline(Magi2Config.mini())
            common = dict(seconds=0.34, fps=12.5, resolution="64x32", steps=16, seed=42)
            cls.prompt = "a blue neon orb bouncing from left to right"
            cls.t2v = cls.pipe.generate(mode="t2v", prompt=cls.prompt, **common)
            cls.i2v = cls.pipe.generate(mode="i2v", prompt=cls.prompt, image=cls.assets["image"], **common)
            cls.r2v = cls.pipe.generate(mode="r2v", prompt=cls.prompt,
                                        ref_image=cls.assets["ref_image"],
                                        ref_audio=cls.assets["ref_audio"], **common)
            cls.paths = {name: save_generation(getattr(cls, name), cls.dir / name)
                         for name in ("t2v", "i2v", "r2v")}
        except BaseException:
            for p in cls.net:
                p.stop()
            cls.tmp.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        for p in cls.net:
            p.stop()
        cls.tmp.cleanup()

    def test_model_structure_and_counts(self):
        m = self.pipe.model
        for i, b in enumerate(m.blocks):
            self.assertIsInstance(b.mlp, MultiHeadMoE if i in m.cfg.moe_layers else DenseMultimodalLayer)
            self.assertEqual(b.attention.wqkv.shape[0], 3 if i in m.cfg.mm_layers else 1)
        self.assertEqual(m._accounting["total_params"], count_parameters(m))
        self.assertLess(m._accounting["active_ratio"], 1)
        a = m.blocks[1].attention
        self.assertEqual(a.kvdim * 4, a.qdim)

    def test_moe_topk(self):
        m = self.pipe.model.blocks[1].mlp
        c = m.cfg
        rng = np.random.default_rng(4)
        x = rng.standard_normal((12, c.hidden_size)).astype(np.float32)
        z = x @ m.split_linear
        probs, ids = m.route(z)
        self.assertEqual(ids.shape, (c.moe_num_heads, 12, c.top_k))
        np.testing.assert_allclose(probs.sum(-1), c.route_scale, rtol=1e-5)
        self.assertTrue(np.all(ids[..., 0] != ids[..., 1]))
        scores = z.reshape(12, c.moe_num_heads, -1).transpose(1, 0, 2)
        logits = np.matmul(scores, m.router)
        for h in range(c.moe_num_heads):
            for t in range(12):
                np.testing.assert_array_equal(ids[h, t], np.argsort(-logits[h, t], kind="stable")[:c.top_k])
        mod = np.repeat([TEXT, VIDEO, AUDIO], 4)
        out, load = m(x, mod)
        self.assertEqual(out.shape, x.shape)
        np.testing.assert_array_equal(load.sum(-1), 12 * c.top_k)

    def test_modality_specific_experts(self):
        m = self.pipe.model.blocks[1].mlp
        rng = np.random.default_rng(5)
        x = rng.standard_normal((6, m.cfg.hidden_size)).astype(np.float32)
        mod = np.repeat([TEXT, VIDEO, AUDIO], 2)
        before, _ = m(x, mod)
        w = m.modality_specific_expert.down[AUDIO]
        saved = w.copy()
        try:
            w[:] *= -1
            after, _ = m(x, mod)
        finally:
            w[:] = saved
        np.testing.assert_allclose(before[:4], after[:4], atol=1e-6)
        self.assertGreater(float(np.max(np.abs(before[4:] - after[4:]))), 1e-5)

    def test_dit_forward(self):
        p = self.r2v.prepared
        out = self.pipe.model(p.video, p.audio, 0.5, p.conditions, return_attention=True)
        vv, va, tel = out
        self.assertEqual(vv.shape, p.video.shape)
        self.assertEqual(va.shape, p.audio.shape)
        self.assertTrue(np.isfinite(vv).all() and np.isfinite(va).all())
        self.assertEqual(tel["reference_tokens"], {"video": 4, "audio": 4})
        self.assertEqual(len(out.attention), 6)
        # Attention includes sinks, so non-sink probabilities sum to at most one.
        np.testing.assert_allclose(
            self.pipe.model(p.video, p.audio, 0.5, p.conditions).v_audio, va)
        changed = replace(p.conditions, ref_video=-p.conditions.ref_video)
        other = self.pipe.model(p.video, p.audio, 0.5, changed)
        self.assertFalse(np.allclose(other.v_video, vv))

    def test_sampling_schedules_and_counts(self):
        p = self.t2v.prepared
        model = self.pipe.model
        sampler = FlowMatchingSampler(model)
        calls = []
        original = MiniMagi2DiT.__call__

        def counted(obj, *args, **kwargs):
            calls.append(1)
            return original(obj, *args, **kwargs)

        with patch.object(MiniMagi2DiT, "__call__", counted):
            free = sampler.sample(p.video, p.audio, p.conditions, seed=42)
        self.assertEqual((len(calls), free.nfe), (16, 16))
        np.testing.assert_allclose(free.video, self.t2v.sample.video, atol=1e-6)
        calls.clear()
        with patch.object(MiniMagi2DiT, "__call__", counted):
            guided = sampler.sample(p.video, p.audio, p.conditions, steps=2, seed=42, cfg_scale=2)
        self.assertEqual((len(calls), guided.nfe), (4, 4))
        for name in ("shifted_cosine", "shifted_logit_normal", "linear"):
            ts = timestep_schedule(16, name)
            self.assertEqual(len(ts), 17)
            self.assertEqual((ts[0], ts[-1]), (1, 0))
            self.assertTrue(np.all(np.diff(ts) < 0))
        self.assertLess(free.trace[-1]["video_rmse"], free.trace[0]["video_rmse"])
        pure = FlowMatchingSampler(model, neural_weight=0).sample(p.video, p.audio, p.conditions, steps=1, seed=42)
        hybrid = sampler.sample(p.video, p.audio, p.conditions, steps=1, seed=42)
        self.assertFalse(np.array_equal(pure.video, hybrid.video))

    def test_prompt_parser(self):
        s = parse_prompt("slow red wave from right to left with bell")
        self.assertEqual(s.kind, "wave")
        self.assertEqual(s.direction, -1)
        self.assertEqual(s.tempo, 1)
        self.assertEqual(s.timbre, "bell")
        self.assertEqual(parse_prompt("快速绿色星爆").kind, "starburst")
        self.assertEqual(parse_prompt("orb 120 bpm").tempo, 2)

    def test_codecs(self):
        p = self.t2v.prepared
        vc = p.video_codec
        enc = vc.encode(self.t2v.frames, p.scene, p.grid.fps)
        self.assertEqual(enc.shape, p.video.shape)
        turbo = vc.decode(enc, p.grid, "turbo")
        standard = vc.decode(enc, p.grid, "standard")
        self.assertEqual(turbo.shape, self.t2v.frames.shape)
        self.assertEqual(standard.shape, turbo.shape)
        self.assertFalse(np.array_equal(turbo, standard))
        ac = p.audio_codec
        raw = ac.denormalize(p.audio)
        np.testing.assert_allclose(ac.normalize(raw), p.audio, atol=1e-5)
        encoded = ac.encode(self.t2v.audio, p.conditions.audio_times)
        self.assertEqual(encoded.shape, p.audio.shape)
        self.assertTrue(np.isfinite(ac.decode(encoded, p.grid)).all())

    def test_all_scenes(self):
        vc, ac = VideoCodec(), AudioCodec()
        g = Magi2Config.mini().grid(0.2, 25, resolution="64x32")
        from mini_magi2.av_codec import latent_times
        _, at = latent_times(g)
        videos = []
        for prompt in ("cyan orb", "green harmonic wave", "golden starburst"):
            s = parse_prompt(prompt)
            videos.append(vc.decode(vc.from_scene(s, g), g))
            audio = ac.decode(ac.from_scene(s, g, at), g)
            self.assertGreater(float(np.abs(audio).max()), 0.01)
            self.assertLessEqual(float(np.abs(audio).max()), 1)
        self.assertFalse(np.array_equal(videos[0], videos[1]))
        self.assertFalse(np.array_equal(videos[1], videos[2]))

    def test_end_to_end_files(self):
        for name, paths in self.paths.items():
            g = getattr(self, name)
            self.assertEqual(g.frames.shape, (g.prepared.grid.frames, 32, 64, 3))
            self.assertEqual(g.sample.nfe, 16)
            for key, path in paths.items():
                if key == "mp4" and not shutil.which("ffmpeg"):
                    continue
                self.assertTrue(path.exists(), str(path))
                self.assertGreater(path.stat().st_size, 0)
            with Image.open(paths["gif"]) as im:
                self.assertGreater(im.n_frames, 1)
            meta = json.loads(paths["json"].read_text())
            for key in ("latency_seconds", "active_param_ratio", "av_sync_pearson", "moe_routing"):
                self.assertIn(key, meta)

    def test_i2v_first_frame(self):
        g = self.i2v
        expected = load_image(self.assets["image"], 64, 32)
        np.testing.assert_array_equal(g.frames[0], expected)
        np.testing.assert_array_equal(g.sample.video[0], g.prepared.video[0])
        std = g.prepared.video_codec.decode(g.sample.video, g.prepared.grid, "standard", g.prepared.residual)
        np.testing.assert_array_equal(std[0], expected)
        self.assertGreater(psnr(g.frames[0], expected), psnr(self.t2v.frames[0], expected))

    def test_r2v_transfer(self):
        p = self.r2v.prepared
        self.assertEqual(p.scene.motif, [0, 1, 0])
        self.assertAlmostEqual(p.scene.tempo, 2.5)
        self.assertAlmostEqual(p.scene.frequency, 330, delta=2)
        self.assertEqual(self.r2v.summary["reference_tokens"], {"video": 4, "audio": 4})
        # Transfer orange/magenta reference instead of the blue prompt palette.
        f = self.r2v.frames.astype(float)
        self.assertGreater(float(f[..., 0].mean()), float(f[..., 2].mean()))
        self.assertNotEqual(self.t2v.prepared.scene.primary, p.scene.primary)

    def test_wav_and_mp4(self):
        for name, paths in self.paths.items():
            g = getattr(self, name)
            with wave.open(str(paths["wav"]), "rb") as w:
                self.assertEqual(w.getframerate(), 44100)
                self.assertEqual(w.getnchannels(), 2)
                self.assertEqual(w.getsampwidth(), 2)
                self.assertEqual(w.getnframes(), g.prepared.grid.audio_samples)
            audio, rate = read_wav(paths["wav"])
            self.assertGreater(float(np.abs(audio).max()), 0.01)
            self.assertFalse(np.array_equal(audio[:, 0], audio[:, 1]))
            if shutil.which("ffprobe"):
                data = subprocess.check_output([
                    "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(paths["mp4"])])
                streams = json.loads(data)["streams"]
                self.assertEqual([s["codec_type"] for s in streams], ["video", "audio"])
                self.assertEqual(streams[0]["r_frame_rate"], "25/2")
                self.assertEqual(int(streams[1]["sample_rate"]), 44100)

    def test_sync_and_invalid_inputs(self):
        g = self.t2v
        sync = av_sync(g.frames, g.audio, g.prepared.grid.fps)
        self.assertGreater(sync, 0.5)
        with self.assertRaises(ValueError):
            self.pipe.prepare("i2v")
        with self.assertRaises(ValueError):
            self.pipe.prepare("r2v")
        with self.assertRaises(ValueError):
            self.pipe.prepare("unknown")

    def test_missing_ffmpeg_fallback(self):
        with patch("mini_magi2.export.shutil.which", return_value=None):
            paths = save_generation(self.t2v, self.dir / "no_ffmpeg")
        self.assertIsNone(self.t2v.summary["files"]["mp4"])
        self.assertTrue(paths["wav"].exists())


class DependencyTests(unittest.TestCase):
    def test_zero_external_api_dependency(self):
        allowed = set(sys.stdlib_module_names) | {"numpy", "PIL", "mini_magi2", "demo", "benchmark"}
        forbidden_modules = {"requests", "urllib", "http", "socket", "torch", "openai",
                             "huggingface_hub", "transformers", "tensorflow", "jax"}
        files = list((ROOT / "mini_magi2").glob("*.py")) + [ROOT / "demo.py", ROOT / "benchmark.py"]
        for f in files:
            tree = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [n.name for n in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    names = [node.module]
                for n in names:
                    top = n.split(".")[0]
                    self.assertIn(top, allowed, f"{f.name}: {n}")
                    self.assertNotIn(top, forbidden_modules, f"{f.name}: {n}")
        code = (
            "import sys; import mini_magi2.pipeline; "
            "assert not any(x in sys.modules for x in ('torch','requests','openai','transformers'))"
        )
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
